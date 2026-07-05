#!/usr/bin/env python3
"""独立测试: 手柄按键 -> RS485 继电器控制 (不碰电机)

用法:
    python3 relay_test.py
    # 或指定串口/参数
    python3 relay_test.py /dev/ttyS3 9600

按键映射 (DragonRise 街机摇杆):
    button[0] 上升沿: 交替 Y1+Y2 开/关
    button[1] 上升沿: Y1开 + Y2关

会打印每一步, 方便定位问题。
"""
import sys
import time
import threading
import serial
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy


# 继电器指令帧 (从站地址 0x02, Modbus-RTU 06 功能码)
RELAY_Y1_ON  = bytes([0x02, 0x06, 0x00, 0x00, 0x00, 0x01, 0x48, 0x39])
RELAY_Y1_OFF = bytes([0x02, 0x06, 0x00, 0x00, 0x00, 0x00, 0x89, 0xF9])
RELAY_Y2_ON  = bytes([0x02, 0x06, 0x00, 0x01, 0x00, 0x01, 0x19, 0xF9])
RELAY_Y2_OFF = bytes([0x02, 0x06, 0x00, 0x01, 0x00, 0x00, 0xD8, 0x39])

# 按键索引
BTN_TOGGLE = 0
BTN_Y1Y2   = 1


class RelayTestNode(Node):
    def __init__(self, port, baud):
        super().__init__('relay_test_node')

        # 打开串口
        try:
            self.ser = serial.Serial(port, baud, timeout=0.1)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            print(f"[OK] 串口打开: {port} @ {baud}")
        except Exception as e:
            print(f"[ERR] 串口打开失败: {e}")
            raise

        self.lock = threading.Lock()

        # 边沿检测状态
        self._toggle_prev = 0
        self._toggle_on = False
        self._y1y2_prev = 0

        # 订阅 /joy
        self.create_subscription(Joy, '/joy', self.cb, 10)
        print("[OK] 已订阅 /joy, 等待手柄输入...")
        print("[INFO] button[0] = 交替 Y1+Y2 开/关")
        print("[INFO] button[1] = Y1开 + Y2关")
        print("-" * 50)

    def _send_frames(self, frames, gap=0.02):
        """批量发送, 帧间间隔 gap 秒, 同一把锁内。"""
        with self.lock:
            for i, frame in enumerate(frames):
                if i > 0:
                    time.sleep(gap)
                try:
                    n = self.ser.write(frame)
                    self.ser.flush()
                    print(f"[TX] {frame.hex(' ').upper()}  ({n} bytes)")
                except Exception as e:
                    print(f"[ERR] 发送失败: {e}")
            # 读响应 (可选, 继电器一般有回显)
            time.sleep(0.05)
            try:
                resp = self.ser.read(64)
                if resp:
                    print(f"[RX] {resp.hex(' ').upper()}  ({len(resp)} bytes)")
                else:
                    print("[RX] (无响应)")
            except Exception:
                pass

    def cb(self, msg):
        if len(msg.buttons) <= max(BTN_TOGGLE, BTN_Y1Y2):
            print(f"[WARN] buttons 长度不足: {len(msg.buttons)}")
            return

        # button[toggle]: 上升沿交替 Y1+Y2 开/关
        cur_t = msg.buttons[BTN_TOGGLE]
        if cur_t == 1 and self._toggle_prev == 0:
            print(f"[EVENT] button[{BTN_TOGGLE}] 上升沿")
            if not self._toggle_on:
                print("       -> 发送 Y1开 + Y2开")
                self._send_frames([RELAY_Y1_ON, RELAY_Y2_ON])
                self._toggle_on = True
            else:
                print("       -> 发送 Y1关 + Y2关")
                self._send_frames([RELAY_Y1_OFF, RELAY_Y2_OFF])
                self._toggle_on = False
        self._toggle_prev = cur_t

        # button[y1y2]: 上升沿发 Y1开+Y2关
        cur_y = msg.buttons[BTN_Y1Y2]
        if cur_y == 1 and self._y1y2_prev == 0:
            print(f"[EVENT] button[{BTN_Y1Y2}] 上升沿")
            print("       -> 发送 Y1开 + Y2关")
            self._send_frames([RELAY_Y1_ON, RELAY_Y2_OFF])
        self._y1y2_prev = cur_y

    def destroy_node(self):
        if hasattr(self, 'ser') and self.ser.is_open:
            self.ser.close()
            print("[OK] 串口已关闭")
        super().destroy_node()


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else '/dev/ttyS3'
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 9600

    rclpy.init()
    node = RelayTestNode(port, baud)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
