#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Joy
import serial
import math
import threading
import time


# ===================== 固定参数 =====================
WHEEL_RADIUS = 0.075      # 车轮半径 (m)
WHEEL_DISTANCE = 0.535     # 轮距 (m)
REDUCTION_RATIO = 16.75   # 减速比 (电机轴到轮子)
ODOM_ANGULAR_SCALE = 1.066  # 里程计角速度矫正系数（手推180°实测：odom报184.34°，矫正1.09×180/184.34=1.066）
WZ_CMD_SCALE = 1.5          # 下发指令角速度放大系数（补偿电机 88 RPM 死区）
X_OFFSET = 0.325           # 旋转中心向后偏移 (m)
SERIAL_PORT = "/dev/ttyS3"
BAUD_RATE = 9600
SLAVE_ADDR = 0x01
# ====================================================

# ===================== 继电器指令 (从站地址 0x02) =====================
# Y1/Y2 双通道继电器板，Modbus-RTU 06 功能码，帧已含 CRC
RELAY_Y1_ON  = bytes([0x02, 0x06, 0x00, 0x00, 0x00, 0x01, 0x48, 0x39])
RELAY_Y1_OFF = bytes([0x02, 0x06, 0x00, 0x00, 0x00, 0x00, 0x89, 0xF9])
RELAY_Y2_ON  = bytes([0x02, 0x06, 0x00, 0x01, 0x00, 0x01, 0x19, 0xF9])
RELAY_Y2_OFF = bytes([0x02, 0x06, 0x00, 0x01, 0x00, 0x00, 0xD8, 0x39])
# 手柄按键索引
JOY_BTN_TOGGLE = 0   # button[0]: 交替 Y1+Y2 开/关
JOY_BTN_Y1Y2   = 1   # button[1]: 每次按发 Y1开+Y2关
JOY_BTN_ON     = 3   # button[3]: Y1开 Y2开
JOY_BTN_OFF    = 4   # button[4]: Y1关 Y2关
# ==================================================================

# ---------- CRC16 Modbus 表 (返回整数) ----------
aucCRCHi = [
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x00, 0xC1, 0x81, 0x40,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40, 0x01, 0xC0, 0x80, 0x41, 0x01, 0xC0, 0x80, 0x41,
    0x00, 0xC1, 0x81, 0x40
]

aucCRCLo = [
    0x00, 0xC0, 0xC1, 0x01, 0xC3, 0x03, 0x02, 0xC2, 0xC6, 0x06, 0x07, 0xC7,
    0x05, 0xC5, 0xC4, 0x04, 0xCC, 0x0C, 0x0D, 0xCD, 0x0F, 0xCF, 0xCE, 0x0E,
    0x0A, 0xCA, 0xCB, 0x0B, 0xC9, 0x09, 0x08, 0xC8, 0xD8, 0x18, 0x19, 0xD9,
    0x1B, 0xDB, 0xDA, 0x1A, 0x1E, 0xDE, 0xDF, 0x1F, 0xDD, 0x1D, 0x1C, 0xDC,
    0x14, 0xD4, 0xD5, 0x15, 0xD7, 0x17, 0x16, 0xD6, 0xD2, 0x12, 0x13, 0xD3,
    0x11, 0xD1, 0xD0, 0x10, 0xF0, 0x30, 0x31, 0xF1, 0x33, 0xF3, 0xF2, 0x32,
    0x36, 0xF6, 0xF7, 0x37, 0xF5, 0x35, 0x34, 0xF4, 0x3C, 0xFC, 0xFD, 0x3D,
    0xFF, 0x3F, 0x3E, 0xFE, 0xFA, 0x3A, 0x3B, 0xFB, 0x39, 0xF9, 0xF8, 0x38,
    0x28, 0xE8, 0xE9, 0x29, 0xEB, 0x2B, 0x2A, 0xEA, 0xEE, 0x2E, 0x2F, 0xEF,
    0x2D, 0xED, 0xEC, 0x2C, 0xE4, 0x24, 0x25, 0xE5, 0x27, 0xE7, 0xE6, 0x26,
    0x22, 0xE2, 0xE3, 0x23, 0xE1, 0x21, 0x20, 0xE0, 0xA0, 0x60, 0x61, 0xA1,
    0x63, 0xA3, 0xA2, 0x62, 0x66, 0xA6, 0xA7, 0x67, 0xA5, 0x65, 0x64, 0xA4,
    0x6C, 0xAC, 0xAD, 0x6D, 0xAF, 0x6F, 0x6E, 0xAE, 0xAA, 0x6A, 0x6B, 0xAB,
    0x69, 0xA9, 0xA8, 0x68, 0x78, 0xB8, 0xB9, 0x79, 0xBB, 0x7B, 0x7A, 0xBA,
    0xBE, 0x7E, 0x7F, 0xBF, 0x7D, 0xBD, 0xBC, 0x7C, 0xB4, 0x74, 0x75, 0xB5,
    0x77, 0xB7, 0xB6, 0x76, 0x72, 0xB2, 0xB3, 0x73, 0xB1, 0x71, 0x70, 0xB0,
    0x50, 0x90, 0x91, 0x51, 0x93, 0x53, 0x52, 0x92, 0x96, 0x56, 0x57, 0x97,
    0x55, 0x95, 0x94, 0x54, 0x9C, 0x5C, 0x5D, 0x9D, 0x5F, 0x9F, 0x9E, 0x5E,
    0x5A, 0x9A, 0x9B, 0x5B, 0x99, 0x59, 0x58, 0x98, 0x88, 0x48, 0x49, 0x89,
    0x4B, 0x8B, 0x8A, 0x4A, 0x4E, 0x8E, 0x8F, 0x4F, 0x8D, 0x4D, 0x4C, 0x8C,
    0x44, 0x84, 0x85, 0x45, 0x87, 0x47, 0x46, 0x86, 0x82, 0x42, 0x43, 0x83,
    0x41, 0x81, 0x80, 0x40
]

def crc16_modbus(data):
    """输入字节列表，返回16位CRC值（整数）"""
    crc_hi = 0xFF
    crc_lo = 0xFF
    for byte in data:
        index = crc_lo ^ byte
        crc_lo = crc_hi ^ aucCRCHi[index]
        crc_hi = aucCRCLo[index]
    return (crc_hi << 8) | crc_lo

def verify_crc(response):
    """验证Modbus响应CRC，返回True/False"""
    if len(response) < 2:
        return False
   # recv_crc = (response[-2] << 8) | response[-1]
    recv_crc = (response[-1] << 8) | response[-2]
    calc_crc = crc16_modbus(response[:-2])
    return recv_crc == calc_crc

class UnifiedDriverNode(Node):
    def __init__(self):
        super().__init__("unified_driver_node")

        # 串口初始化
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            self.get_logger().info("✅ 串口打开成功")
        except Exception as e:
            self.get_logger().error(f"❌ 串口打开失败: {e}")
            raise

        # 互斥锁，保证同一时间只有一个Modbus事务
        self.modbus_lock = threading.Lock()

        # 继电器优先: 有待发继电器帧时, 电机操作让路
        self._relay_pending = threading.Event()
        self._relay_queue = []          # 待发继电器帧列表
        self._relay_queue_lock = threading.Lock()
        self._relay_worker = threading.Thread(target=self._relay_loop, daemon=True)
        self._relay_worker.start()

        # 里程计状态
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.last_time = self.get_clock().now()

        # 速度指令缓存
        self.target_vx = 0.0
        self.target_wz = 0.0

        # 过流保护：任意电机电流超过 4A 后强制锁零
        self.current_overload = False

        # 声明参数：是否发布 TF（EKF 融合时由 odom_ekf_node 发布，默认关）
        self.declare_parameter("publish_tf", False)
        self.publish_tf = self.get_parameter("publish_tf").value
        self.get_logger().info(f"TF 发布: {'开' if self.publish_tf else '关'}")

        # 继电器边沿检测状态
        self._relay_toggle_prev = 0      # button[toggle] 上一帧值 (手柄)
        self._relay_toggle_on = False    # Y1+Y2 当前是否处于"开"状态
        self._relay_y1y2_prev = 0        # button[y1y2] 上一帧值 (手柄)
        # web 端独立边沿状态 (和手柄分开, 互不干扰)
        self._web_toggle_prev = 0
        self._web_y1y2_prev = 0
        # 手柄活跃时间戳: 用于判断手柄是否在控制
        self._last_joy_time = self.get_clock().now()

        # 发布器和订阅器
        self.odom_pub = self.create_publisher(Odometry, "/wheel_odom", 10)
        if self.publish_tf:
            self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)
        self.create_subscription(Joy, "/joy", self.joy_callback, 10)          # 手柄 (高优先级)
        self.create_subscription(Joy, "/joy_web", self.joy_web_callback, 10)  # 网页 (低优先级)
        self.create_service(
            Trigger, "reset_overload_protect", self.reset_overload_callback)

        # 定时器：发送速度（50Hz）
        self.send_timer = self.create_timer(0.02, self.send_motor_speed)

        # 定时器：读取状态并更新里程计（20Hz）
        self.read_timer = self.create_timer(0.05, self.read_and_update_odom)

        self.get_logger().info(
            "节点已启动，等待/cmd_vel指令；"
            "过流后可调用: ros2 service call /reset_overload_protect std_srvs/srv/Trigger"
        )

    def reset_overload_callback(self, request, response):
        was_locked = self.current_overload
        self.current_overload = False
        self.target_vx = 0.0
        self.target_wz = 0.0
        self.write_speed(0x0039, 0)
        self.write_speed(0x003D, 0)
        if was_locked:
            response.success = True
            response.message = "过流保护已解除，可重新发送 /cmd_vel"
            self.get_logger().warn(response.message)
        else:
            response.success = True
            response.message = "当前未处于过流保护状态"
            self.get_logger().info(response.message)
        return response


    # ---------- 工具函数 ----------
    def int32_to_bytes(self, val):
        val = int(val)
        if val < 0:
            val = 0xFFFFFFFF + val + 1
        return [(val >> 24) & 0xFF,
                (val >> 16) & 0xFF,
                (val >> 8) & 0xFF,
                val & 0xFF]

    # ---------- 写速度（Modbus 0x10）----------
    def write_speed(self, reg_addr, rpm):
        # 继电器优先: 有待发继电器帧时让路
        if self._relay_pending.is_set():
            return
        with self.modbus_lock:
            # 拿到锁后再次检查(继电器可能刚排队)
            if self._relay_pending.is_set():
                return
            try:
                data_bytes = self.int32_to_bytes(rpm)
                buf = [SLAVE_ADDR, 0x10,
                       (reg_addr >> 8) & 0xFF, reg_addr & 0xFF,
                       0x00, 0x02, 0x04] + data_bytes
                crc = crc16_modbus(buf)
                buf.append(crc & 0xFF)
                buf.append((crc >> 8) & 0xFF)
                self.ser.write(bytes(buf))
                # 可选：读取响应确认（忽略）
                self.ser.read(8)
            except Exception as e:
                self.get_logger().error(f"写寄存器 0x{reg_addr:04X} 失败: {e}")

    # ---------- 读电机状态（电流+转速）----------
    def read_motor_data(self, current_reg):
        """从电流寄存器起始读取3个寄存器，返回(转速_rpm, 电流_A)"""
        # 继电器优先: 有待发继电器帧时跳过本次读取
        if self._relay_pending.is_set():
            return 0, 0.0

        with self.modbus_lock:
            # 拿锁后再检查
            if self._relay_pending.is_set():
                return 0, 0.0
            req = [SLAVE_ADDR, 0x03,
                   (current_reg >> 8) & 0xFF, current_reg & 0xFF,
                   0x00, 0x03]
            crc = crc16_modbus(req)
            req.append(crc & 0xFF)
            req.append((crc >> 8) & 0xFF)

            for attempt in range(3):  # 最多重试3次
                try:
                    self.ser.reset_input_buffer()
                    self.ser.write(bytes(req))
                    time.sleep(0.01)  # 等待回复
                    resp = self.ser.read(11)  # 地址1+功能1+字节数1+数据6+CRC2
                    if len(resp) != 11:
                        self.get_logger().debug(f"长度错误: {len(resp)}")
                        continue
                    if resp[1] != 0x03 or resp[2] != 0x06:
                        self.get_logger().debug(f"功能码错误: {resp[1]:02X}, {resp[2]:02X}")
                        continue
                    if not verify_crc(resp):
                        self.get_logger().debug("CRC校验失败")
                        continue

                    # 解析数据
                    current_raw = int.from_bytes(resp[3:5], 'big')
                    speed_high = int.from_bytes(resp[5:7], 'big')
                    speed_low = int.from_bytes(resp[7:9], 'big')
                    speed_raw = (speed_high << 16) | speed_low
                    if speed_raw >= 0x80000000:
                        speed_raw -= 0x100000000
                    current = current_raw * 0.01
                    return speed_raw, current
                except Exception as e:
                    self.get_logger().debug(f"读取异常: {e}")
                    continue
            self.get_logger().warn(f"读取寄存器 0x{current_reg:04X} 失败，返回0")
            return 0, 0.0

    # ---------- 继电器控制 ----------
    def _relay_loop(self):
        """后台线程: 从队列取继电器帧, 抢占式发送。

        继电器帧优先级高于电机, 触发后立即占用总线。电机 write/read
        在持锁前会检查 _relay_pending, 让继电器先走。
        """
        while rclpy.ok():
            self._relay_pending.wait(timeout=1.0)
            if not self._relay_pending.is_set():
                continue
            with self._relay_queue_lock:
                frames = self._relay_queue[:]
                self._relay_queue.clear()
            self._relay_pending.clear()
            if not frames:
                continue
            # 抢占总线: 拿锁, 帧间留足间隔
            with self.modbus_lock:
                for i, frame in enumerate(frames):
                    if i > 0:
                        time.sleep(0.01)   # 帧间 20ms, 满足 Modbus-RTU
                    try:
                        self.ser.reset_input_buffer()
                        self.ser.write(frame)
                        self.ser.flush()
                        self.get_logger().info(f"继电器发送: {frame.hex(' ').upper()}")
                        # 读回显
                        time.sleep(0.03)
                        resp = self.ser.read(64)
                        if resp:
                            self.get_logger().info(f"继电器回显: {resp.hex(' ').upper()}")
                    except Exception as e:
                        self.get_logger().error(f"继电器发送失败: {e}")

    def _queue_relay(self, frames):
        """把继电器帧放进队列, 置位标志让工作线程抢占。"""
        with self._relay_queue_lock:
            self._relay_queue.extend(frames)
        self._relay_pending.set()

    def joy_callback(self, msg):
        """手柄回调 (高优先级): 有实际操作时更新活跃时间, 正常边沿检测。"""
        # 只在手柄有实际操作时(按键或摇杆推动)才更新活跃时间
        # 避免 autorepeat 静止帧导致网页指令永远被忽略
        has_activity = any(b != 0 for b in msg.buttons) or \
                       any(abs(a) > 0.3 for a in msg.axes)
        if has_activity:
            self._last_joy_time = self.get_clock().now()
        self._handle_relay_buttons(msg, '_relay_toggle_prev', '_relay_y1y2_prev',
                                    'joy')

    def joy_web_callback(self, msg):
        """网页回调 (低优先级): 手柄近期活跃(1秒内)则跳过, 避免冲突。

        网页端不维护持续基线帧, 所以不要求 0->1 上升沿, 收到 1 直接触发。
        """
        elapsed = (self.get_clock().now() - self._last_joy_time).nanoseconds / 1e9
        if elapsed < 1.0:
            self.get_logger().debug(f"网页按键被忽略: 手柄 {elapsed:.2f}s 前活跃")
            return
        # 网页端: 不做边沿检测, 收到 button=1 直接触发
        if len(msg.buttons) <= max(JOY_BTN_TOGGLE, JOY_BTN_Y1Y2, JOY_BTN_ON, JOY_BTN_OFF):
            return

        if msg.buttons[JOY_BTN_TOGGLE] == 1:
            if not self._relay_toggle_on:
                self._queue_relay([RELAY_Y1_ON, RELAY_Y2_ON])
                self._relay_toggle_on = True
                self.get_logger().info("[web] 继电器 toggle -> Y1开 Y2开 (已排队)")
            else:
                self._queue_relay([RELAY_Y1_OFF, RELAY_Y2_OFF])
                self._relay_toggle_on = False
                self.get_logger().info("[web] 继电器 toggle -> Y1关 Y2关 (已排队)")

        if msg.buttons[JOY_BTN_Y1Y2] == 1:
            self._queue_relay([RELAY_Y1_ON, RELAY_Y2_OFF])
            self.get_logger().info("[web] 继电器 y1y2 -> Y1开 Y2关 (已排队)")

        if msg.buttons[JOY_BTN_ON] == 1:
            self._queue_relay([RELAY_Y1_ON, RELAY_Y2_ON])
            self._relay_toggle_on = True
            self.get_logger().info("[web] 继电器 on -> Y1开 Y2开 (已排队)")

        if msg.buttons[JOY_BTN_OFF] == 1:
            self._queue_relay([RELAY_Y1_OFF, RELAY_Y2_OFF])
            self._relay_toggle_on = False
            self.get_logger().info("[web] 继电器 off -> Y1关 Y2关 (已排队)")

    def _handle_relay_buttons(self, msg, toggle_prev_attr, y1y2_prev_attr,
                               source):
        """共用边沿检测逻辑。source='joy'/'web' 用于日志区分。"""
        if len(msg.buttons) <= max(JOY_BTN_TOGGLE, JOY_BTN_Y1Y2):
            return

        toggle_prev = getattr(self, toggle_prev_attr)
        y1y2_prev = getattr(self, y1y2_prev_attr)

        # ---- button[toggle]: 上升沿交替 Y1+Y2 开/关 ----
        cur_t = msg.buttons[JOY_BTN_TOGGLE]
        if cur_t == 1 and toggle_prev == 0:
            if not self._relay_toggle_on:
                self._queue_relay([RELAY_Y1_ON, RELAY_Y2_ON])
                self._relay_toggle_on = True
                self.get_logger().info(f"[{source}] 继电器 toggle -> Y1开 Y2开 (已排队)")
            else:
                self._queue_relay([RELAY_Y1_OFF, RELAY_Y2_OFF])
                self._relay_toggle_on = False
                self.get_logger().info(f"[{source}] 继电器 toggle -> Y1关 Y2关 (已排队)")
        setattr(self, toggle_prev_attr, cur_t)

        # ---- button[y1y2]: 上升沿发 Y1开+Y2关 ----
        cur_y = msg.buttons[JOY_BTN_Y1Y2]
        if cur_y == 1 and y1y2_prev == 0:
            self._queue_relay([RELAY_Y1_ON, RELAY_Y2_OFF])
            self.get_logger().info(f"[{source}] 继电器 y1y2 -> Y1开 Y2关 (已排队)")
        setattr(self, y1y2_prev_attr, cur_y)

    # ---------- 速度控制回调 ----------
    def cmd_vel_callback(self, msg):
        self.target_vx = msg.linear.x
        self.target_wz = msg.angular.z

    def send_motor_speed(self):

        # 过流保护：强制发零，不休眠不退出
        if self.current_overload:
            self.write_speed(0x0039, 0)  # 右轮 0
            self.write_speed(0x003D, 0)  # 左轮 0
            return

        vx = self.target_vx
        wz = self.target_wz * WZ_CMD_SCALE

        # 差速模型：计算左右轮子线速度
        v_left = vx + (wz * WHEEL_DISTANCE / 2.0)
        v_right = vx - (wz * WHEEL_DISTANCE / 2.0)

        # 轮子角速度 (rad/s)
        w_left = v_left / WHEEL_RADIUS
        w_right = v_right / WHEEL_RADIUS

        # 轮子 RPM
        wheel_rpm_left = w_left * 60.0 / (2 * math.pi)
        wheel_rpm_right = w_right * 60.0 / (2 * math.pi)

        # 电机 RPM = 轮子 RPM × 减速比
        motor_rpm_left = wheel_rpm_left * REDUCTION_RATIO
        motor_rpm_right = wheel_rpm_right * REDUCTION_RATIO

        # 最低角速度补偿：target_wz 在 0.15~0.3 rad/s 之间时，差速部分最低 175 RPM
        MIN_ANGULAR_MOTOR_RPM = 175
        if 0.15 < abs(self.target_wz) < 0.3:
            diff_rpm = abs(motor_rpm_left - motor_rpm_right) / 2.0
            if diff_rpm < MIN_ANGULAR_MOTOR_RPM:
                avg_rpm = (motor_rpm_left + motor_rpm_right) / 2.0
                sign = 1 if self.target_wz > 0 else -1
                motor_rpm_left = avg_rpm + sign * MIN_ANGULAR_MOTOR_RPM
                motor_rpm_right = avg_rpm - sign * MIN_ANGULAR_MOTOR_RPM

        self.get_logger().info(f"目标: L={motor_rpm_left:.1f} RPM, R={motor_rpm_right:.1f} RPM")

        # 发送到驱动器
        self.write_speed(0x0039, int(motor_rpm_right))  # 右轮
        self.write_speed(0x003D, int(motor_rpm_left))   # 左轮

    # ---------- 里程计更新 ----------
    def read_and_update_odom(self):
        # 读取左右电机实际转速和电流
        rpm_r, curr_r = self.read_motor_data(0x0008)   # 右电机电流寄存器0x0008
        rpm_l, curr_l = self.read_motor_data(0x0013)   # 左电机电流寄存器0x0013

        # 电机寄存器单位是 0.1 RPM，转成 RPM
        rpm_r = rpm_r 
        rpm_l = rpm_l 

        self.get_logger().info(f"实际: R={rpm_r:.1f} RPM, {curr_r:.2f}A | L={rpm_l:.1f} RPM, {curr_l:.2f}A")

        # 过流保护：任意电机电流 ≥ 4A，锁死速度
        if not self.current_overload and (curr_r >= 35.0 or curr_l >= 35.0):
            self.current_overload = True
            self.target_vx = 0.0
            self.target_wz = 0.0
            self.get_logger().error(f"⚠️ 过流保护触发！R={curr_r:.2f}A L={curr_l:.2f}A ≥ 4A，强制锁零，程序继续运行")

        # 电机 RPM -> 轮子 RPM (除以减速比)
        wheel_rpm_r = rpm_r / REDUCTION_RATIO
        wheel_rpm_l = rpm_l / REDUCTION_RATIO

        # 轮子线速度 (m/s)
        vr = wheel_rpm_r * 2 * math.pi * WHEEL_RADIUS / 60.0
        vl = wheel_rpm_l * 2 * math.pi * WHEEL_RADIUS / 60.0

        # 车体线速度和角速度（纯轮式，融合交给 odom_ekf_node）
        vx = (vr + vl) / 2.0
        wz = (vl - vr) / WHEEL_DISTANCE * ODOM_ANGULAR_SCALE

        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt > 0.1:
            dt = 0.1

        dth = wz * dt
        dx = vx * math.cos(self.th + dth / 2.0)
        dy = vx * math.sin(self.th + dth / 2.0)

        # 旋转中心偏移（-0.1m 向后）
        rx = self.x + X_OFFSET * math.cos(self.th)
        ry = self.y + X_OFFSET * math.sin(self.th)
        rx_new = rx + dx
        ry_new = ry + dy
        th_new = self.th + dth
        self.x = rx_new - X_OFFSET * math.cos(th_new)
        self.y = ry_new - X_OFFSET * math.sin(th_new)
        self.th = th_new

        # 发布 odom 消息
        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        q = Rotation.from_euler('z', self.th).as_quat()
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        odom.twist.twist.linear.x = vx
        odom.twist.twist.angular.z = wz
        # 协方差：供 EKF 参考（位姿漂移大，速度较准）
        odom.pose.covariance[0] = 0.05   # x
        odom.pose.covariance[7] = 0.05   # y
        odom.pose.covariance[35] = 0.2  # yaw
        odom.twist.covariance[0] = 0.01  # vx
        odom.twist.covariance[35] = 0.1  # wheel wz
        self.odom_pub.publish(odom)

        # 发布 TF（EKF 模式下默认关）
        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp = now.to_msg()
            t.header.frame_id = "odom"
            t.child_frame_id = "base_footprint"
            t.transform.translation.x = self.x
            t.transform.translation.y = self.y
            t.transform.rotation.x = q[0]
            t.transform.rotation.y = q[1]
            t.transform.rotation.z = q[2]
            t.transform.rotation.w = q[3]
            self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = UnifiedDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("用户中断，正在关闭...")
    finally:
        if hasattr(node, 'ser') and node.ser.is_open:
            node.ser.close()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
