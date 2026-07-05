#!/usr/bin/env python3
"""
ROS2 IMU Driver Node for IM948 sensor (Python + pyserial)
Replaces the C++ version entirely - no compilation needed.
"""

import struct
import time
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String

import serial

# ── Protocol constants ──────────────────────────────────────────────
CMD_BEGIN      = 0x49
CMD_END        = 0x4D
MAX_DAT_SIZE_RX = 73   # max data body length from module
MAX_DAT_SIZE_TX = 31   # max data body length to module

# Scale factors
SCALE_ACCEL        = 0.00478515625      # 9.8*16/32768  → m/s²
SCALE_QUAT         = 0.000030517578125  # 1/32768
SCALE_ANGLE        = 0.0054931640625    # 180/32768     → degrees
SCALE_ANGLE_SPEED  = 0.06103515625      # 2000/32768    → degrees/s
SCALE_MAG          = 0.15106201171875   # 4950/32768    → uT
SCALE_TEMPERATURE  = 0.01
SCALE_AIR_PRESSURE = 0.0002384185791    # 2000/8388608
SCALE_HEIGHT       = 0.0010728836       # 9000/8388608

DEG_TO_RAD = math.pi / 180.0


class ImuDriverNode(Node):
    """ROS2 node that reads IM948 IMU via serial port and publishes sensor_msgs/Imu."""

    def __init__(self):
        super().__init__('imu_driver_node')

        # ── parameters ──────────────────────────────────────────
        self.declare_parameter('port', '/dev/ttyimu')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('frame_id', 'imu_link')
        self.declare_parameter('imu_x_offset', 0.10)   # IMU 在旋转中心后方距离(m)

        port     = self.get_parameter('port').value
        baudrate = self.get_parameter('baudrate').value
        frame_id = self.get_parameter('frame_id').value
        self.imu_x_offset = self.get_parameter('imu_x_offset').value

        # ── publisher / subscriber ────────────────────────────
        self.imu_pub = self.create_publisher(Imu, 'imu_data_raw', 20)
        self.cmd_sub = self.create_subscription(
            String, 'imuSendCmd', self.cmd_callback, 10)

        self.frame_id = frame_id

        # ── open serial ───────────────────────────────────────
        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,   # 100 ms
            )
            self.ser.reset_input_buffer()
        except Exception as e:
            self.get_logger().error(f'Failed to open serial port {port}: {e}')
            raise SystemExit(1)

        self.get_logger().info(f'Serial port {port} opened at {baudrate} baud')

        # ── protocol state ────────────────────────────────────
        self.rx_index = 0
        self.cs = 0
        self.i = 0
        self.buf = bytearray(5 + MAX_DAT_SIZE_RX)
        self.cmd_len = 0

        # ── diagnostic counters ───────────────────────────────
        self._first_read = True
        self._total_bytes = 0
        self._total_reads = 0
        self._last_debug = self.get_clock().now()

        # ── initialize sensor ─────────────────────────────────
        self.init_sensor()

        # ── 200 Hz serial read timer ─────────────────────────
        self.timer = self.create_timer(1.0 / 200.0, self.read_serial)

    # ── Protocol: frame parser (identical to C++/Kotlin/Python official) ──
    def cmd_get_pkt(self, byte: int):
        """Feed one byte into the frame parser. Returns True when a complete
        valid frame is received."""
        self.cs += byte
        if self.rx_index == 0:            # waiting for start code
            if byte == CMD_BEGIN:
                self.i = 0
                self.buf[self.i] = byte
                self.i += 1
                self.cs = 0
                self.rx_index = 1
        elif self.rx_index == 1:          # address
            self.buf[self.i] = byte
            self.i += 1
            if byte == 0xFF:              # broadcast address is invalid for slave
                self.rx_index = 0
            else:
                self.rx_index += 1
        elif self.rx_index == 2:          # length
            self.buf[self.i] = byte
            self.i += 1
            if byte > MAX_DAT_SIZE_RX or byte == 0:
                self.rx_index = 0
            else:
                self.rx_index += 1
                self.cmd_len = byte
        elif self.rx_index == 3:          # data body
            self.buf[self.i] = byte
            self.i += 1
            if self.i >= self.cmd_len + 3:
                self.rx_index += 1
        elif self.rx_index == 4:          # checksum
            self.cs -= byte
            if (self.cs & 0xFF) == byte:
                self.buf[self.i] = byte
                self.i += 1
                self.rx_index += 1
            else:
                self.rx_index = 0
        elif self.rx_index == 5:          # end code
            self.rx_index = 0
            if byte == CMD_END:
                self.buf[self.i] = byte
                self.i += 1
                # Debug: print raw frame
                # hex_str = ' '.join(f'{b:02X}' for b in self.buf[:self.i])
                # self.get_logger().debug(f'U-Rx[Len={self.i}]:{hex_str}')
                self.cmd_rx_unpack(self.buf[3:self.i - 2], self.i - 5)
                return True
        else:
            self.rx_index = 0
        return False

    # ── Protocol: build and send a command ────────────────────────
    def cmd_pack_and_tx(self, data: bytes):
        """Build frame with preamble + start/addr/len/data/cs/end and write to serial."""
        dlen = len(data)
        if dlen == 0 or dlen > MAX_DAT_SIZE_TX:
            self.get_logger().error(f'Invalid data length: {dlen}')
            return -1

        # Preamble: 46×0x00 + 00 FF 00 FF = 50 bytes
        preamble = b'\x00' * 46 + b'\x00\xff\x00\xff'
        buf = bytearray(preamble)
        buf.append(CMD_BEGIN)
        buf.append(0xFF)              # broadcast address
        buf.append(dlen)
        buf.extend(data)

        # Checksum: sum(address + length + data) & 0xFF
        cs = (sum(buf[51:51 + dlen + 2]) & 0xFF)
        buf.append(cs)
        buf.append(CMD_END)

        self.ser.write(buf)
        return 0

    # ── Data unpacking ──────────────────────────────────────────
    def _s16(self, buf, idx):
        """Read signed 16-bit little-endian from bytearray."""
        return struct.unpack_from('<h', buf, idx)[0]

    def _s32_24(self, buf, idx):
        """Read signed 24-bit little-endian, return as int."""
        val = buf[idx] | (buf[idx + 1] << 8) | (buf[idx + 2] << 16)
        if val & 0x800000:
            val |= 0xFF000000
        # Convert to signed 32-bit
        return val - 0x100000000 if val >= 0x80000000 else val

    def cmd_rx_unpack(self, buf: bytearray, dlen: int):
        """Unpack received data body and publish ROS message."""
        cmd = buf[0]
        if cmd != 0x11:
            # Non-data reply (acknowledgements, status, etc.)
            self._log_reply(cmd, buf, dlen)
            return

        # ── 0x11: subscription data report ────────────────────
        ctl = (buf[2] << 8) | buf[1]
        # timestamp_ms = buf[3] | (buf[4] << 8) | (buf[5] << 16) | (buf[6] << 24)

        imu = Imu()
        imu.header.stamp = self.get_clock().now().to_msg()
        imu.header.frame_id = self.frame_id

        L = 7   # data starts at byte 7

        # 0x0001: acceleration without gravity (skip)
        if ctl & 0x0001:
            L += 6

        # 0x0002: acceleration with gravity → linear_acceleration
        if ctl & 0x0002:
            ax = self._s16(buf, L)     * SCALE_ACCEL; L += 2
            ay = self._s16(buf, L)     * SCALE_ACCEL; L += 2
            az = self._s16(buf, L)     * SCALE_ACCEL; L += 2
            imu.linear_acceleration.x = ax
            imu.linear_acceleration.y = ay
            imu.linear_acceleration.z = az

        # 0x0004: angular velocity (degrees/s → rad/s)
        if ctl & 0x0004:
            gx = self._s16(buf, L) * SCALE_ANGLE_SPEED * DEG_TO_RAD; L += 2
            gy = self._s16(buf, L) * SCALE_ANGLE_SPEED * DEG_TO_RAD; L += 2
            gz = self._s16(buf, L) * SCALE_ANGLE_SPEED * DEG_TO_RAD; L += 2
            imu.angular_velocity.x = gx
            imu.angular_velocity.y = gy
            imu.angular_velocity.z = gz

        # 0x0008: magnetometer (skip for IMU message)
        if ctl & 0x0008:
            L += 6

        # 0x0010: temperature + pressure + height (skip)
        if ctl & 0x0010:
            L += (2 + 3 + 3)

        # 0x0020: quaternion → orientation
        if ctl & 0x0020:
            qw = self._s16(buf, L) * SCALE_QUAT; L += 2
            qx = self._s16(buf, L) * SCALE_QUAT; L += 2
            qy = self._s16(buf, L) * SCALE_QUAT; L += 2
            qz = self._s16(buf, L) * SCALE_QUAT; L += 2
            imu.orientation.x = qx
            imu.orientation.y = qy
            imu.orientation.z = qz
            imu.orientation.w = qw

        # 0x0040: Euler angles (skip)
        if ctl & 0x0040:
            L += 6

        # 0x0080: position offset (skip)
        if ctl & 0x0080:
            L += 6

        # 0x0100: activity detection (skip)
        if ctl & 0x0100:
            L += 4 + 1

        # 0x0200: acceleration without gravity variant (skip)
        if ctl & 0x0200:
            L += 6

        # 0x0400: ADC (skip)
        if ctl & 0x0400:
            L += 2

        # 0x0800: GPIO (skip)
        if ctl & 0x0800:
            L += 1

        # ── 向心加速度修正：IMU 在 base_link 后方 imu_x_offset 米 ──
        # a_base_x = a_imu_x - ωz² * d  (转弯时 IMU 甩向外侧，ax 读数偏大)
        if self.imu_x_offset > 0.0:
            wz = imu.angular_velocity.z
            imu.linear_acceleration.x -= wz * wz * self.imu_x_offset

        # Publish
        self.imu_pub.publish(imu)

    # ── Reply logging ──────────────────────────────────────────
    def _log_reply(self, cmd, buf, dlen):
        """Log non-data replies for debugging."""
        replies = {
            0x02: 'sensor off success',
            0x03: 'sensor on success',
            0x12: 'set parameters success',
            0x13: 'clear INS position success',
            0x18: 'auto report off',
            0x19: 'auto report on',
            0x10: 'device status received',
        }
        msg = replies.get(cmd)
        if msg:
            self.get_logger().debug(f'Reply 0x{cmd:02X}: {msg}')

    # ── Sensor initialization ────────────────────────────────────
    def init_sensor(self):
        """Send config, wake, and enable auto-report."""
        self.get_logger().info('Configuring IM948 sensor...')

        # Cmd_12: set parameters (60Hz, subscribe 0x0026 = accel+gyro+quat)
        params = bytes([
            0x12,   # command
            5,      # accStill: acceleration threshold
            255,    # stillToZero: immediate zero
            0,      # moveToZero: no zeroing
            0,      # isCompassOn=0 | barometerFilter=0
            60,     # reportHz: 60Hz
            1,      # gyroFilter
            3,      # accFilter
            5,      # compassFilter
            0x26, 0x00  # reportTag: 0x0026 (accel|gyro|quat)
        ])
        self.cmd_pack_and_tx(params)
        time.sleep(0.3)

        # Cmd_03: wake sensor
        self.cmd_pack_and_tx(b'\x03')
        time.sleep(0.3)

        # Cmd_19: enable auto-report
        self.cmd_pack_and_tx(b'\x19')
        time.sleep(0.1)

        self.get_logger().info('IM948 sensor configured and reporting')

    # ── Serial read loop ─────────────────────────────────────────
    def read_serial(self):
        """Called at 200 Hz to read and process serial data."""
        try:
            n_waiting = self.ser.in_waiting
            if n_waiting > 0:
                data = self.ser.read(n_waiting)

                if self._first_read:
                    self._first_read = False
                    dump_len = min(len(data), 128)
                    hex_str = ' '.join(f'{b:02X}' for b in data[:dump_len])
                    self.get_logger().info(
                        f'First read {len(data)} bytes raw hex: {hex_str}')

                self._total_bytes += len(data)
                self._total_reads += 1

                # Per-second diagnostics
                now = self.get_clock().now()
                if (now - self._last_debug).nanoseconds * 1e-9 >= 1.0:
                    avg = self._total_bytes // max(self._total_reads, 1)
                    self.get_logger().info(
                        f'Serial: {avg} bytes/read avg, '
                        f'{self._total_reads} reads, {self._total_bytes} bytes/sec')
                    self._total_bytes = 0
                    self._total_reads = 0
                    self._last_debug = now

                for byte in data:
                    self.cmd_get_pkt(byte)

        except Exception as e:
            self.get_logger().error(f'Serial read error: {e}')

    # ── Command subscriber ────────────────────────────────────────
    def cmd_callback(self, msg: String):
        """Handle incoming commands on imuSendCmd topic."""
        self.get_logger().info(f'Received command: {msg.data}')
        # Simple: pass the command as-is (e.g., "03" for wake)
        try:
            cmd_bytes = bytes.fromhex(msg.data.replace(' ', ''))
            self.cmd_pack_and_tx(cmd_bytes)
        except ValueError:
            self.get_logger().warn(f'Invalid hex command: {msg.data}')

    # ── Cleanup ───────────────────────────────────────────────────
    def destroy_node(self):
        if hasattr(self, 'ser') and self.ser.is_open:
            self.ser.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ImuDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
