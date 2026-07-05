#!/usr/bin/env python3
"""ROS2 joy node based on evdev.

Reads joystick/gamepad events directly from /dev/input/eventX using the
evdev interface, so it does NOT require the kernel joydev module
(CONFIG_INPUT_JOYDEV).  Publishes sensor_msgs/Joy on the /joy topic,
fully compatible with teleop_twist_joy.
"""
import glob
import threading

import evdev
from evdev import ecodes, InputDevice

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy


def _key_name(code):
    """Readable name for a KEY/BTN evdev code.

    Some codes map to a list of aliases (e.g. BTN_SOUTH/BTN_A/BTN_GAMEPAD
    all share 0x130).  Join them for logging and pick the first for checks.
    """
    name = ecodes.bytype.get(ecodes.EV_KEY, {}).get(code, f'KEY_{code}')
    if isinstance(name, list):
        return name[0], '|'.join(name)
    return name, name


def _is_button(code):
    first, _ = _key_name(code)
    return first.startswith('BTN_') or first.startswith('JOY_')


class JoyEvdevNode(Node):
    def __init__(self):
        super().__init__('joy_node')

        # -- parameters --
        self.declare_parameter('device', '')
        self.declare_parameter('deadzone', 0.05)
        self.declare_parameter('autorepeat_rate', 0.0)  # Hz, 0 = off

        device = self.get_parameter('device').get_parameter_value().string_value
        if not device:
            device = self._autodetect()
            if not device:
                self.get_logger().fatal(
                    'No joystick found. Pass device:=/dev/input/eventX')
                raise SystemExit(1)

        self.deadzone = float(self.get_parameter('deadzone').value)
        self.autorepeat_rate = float(self.get_parameter('autorepeat_rate').value)

        self.dev = InputDevice(device)
        self.get_logger().info(f'Opened: {self.dev.name}  ({device})')

        caps = self.dev.capabilities()

        # ---- axes (EV_ABS) ----
        abs_list = sorted(caps.get(ecodes.EV_ABS, []), key=lambda x: x[0])
        self.abs_info = {}    # code -> AbsInfo
        self.abs_index = {}   # code -> array index
        for idx, (code, info) in enumerate(abs_list):
            self.abs_info[code] = info
            self.abs_index[code] = idx
        self.axes = [0.0] * len(self.abs_info)

        # ---- buttons (EV_KEY that look like gamepad buttons) ----
        btn_codes = sorted(
            [c for c in caps.get(ecodes.EV_KEY, []) if _is_button(c)])
        self.btn_index = {c: i for i, c in enumerate(btn_codes)}
        self.buttons = [0] * len(self.btn_index)

        # print mapping so you can configure teleop_twist_joy correctly
        self.get_logger().info(f'--- axes ({len(self.axes)}) ---')
        for code, idx in sorted(self.abs_index.items(), key=lambda x: x[1]):
            self.get_logger().info(
                f'  axis[{idx}] = {ecodes.ABS.get(code, code)}')
        self.get_logger().info(f'--- buttons ({len(self.buttons)}) ---')
        for code, idx in sorted(self.btn_index.items(), key=lambda x: x[1]):
            _, full = _key_name(code)
            self.get_logger().info(f'  button[{idx}] = {full}')

        self.pub = self.create_publisher(Joy, 'joy', 10)

        self._lock = threading.Lock()

        # read current axis values so neutral position = 0
        self._sync_from_device()
        self._publish()

        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        if self.autorepeat_rate > 0.0:
            self.create_timer(1.0 / self.autorepeat_rate, self._publish)

    # ------------------------------------------------------------------
    def _autodetect(self):
        """Auto-find a joystick device node."""
        # 1. by-id links containing 'joystick' (case-insensitive)
        for p in glob.glob('/dev/input/by-id/*'):
            if 'joystick' in p.lower():
                return p
        # 2. scan event devices by name
        for p in sorted(glob.glob('/dev/input/event*')):
            try:
                d = InputDevice(p)
            except Exception:
                continue
            caps = d.capabilities()
            if ecodes.EV_ABS not in caps:
                continue
            name = (d.name or '').lower()
            if any(k in name for k in ('joystick', 'gamepad', 'pad')):
                return p
        return None

    def _sync_from_device(self):
        for code, info in self.abs_info.items():
            idx = self.abs_index[code]
            self.axes[idx] = self._normalize(code, info.value)

    def _normalize(self, code, value):
        info = self.abs_info[code]
        lo, hi = info.min, info.max
        if hi == lo:
            return 0.0
        mid = (lo + hi) / 2.0
        v = (value - mid) / ((hi - lo) / 2.0)
        v = max(-1.0, min(1.0, v))
        if abs(v) < self.deadzone:
            return 0.0
        sign = 1.0 if v >= 0 else -1.0
        v = sign * (abs(v) - self.deadzone) / (1.0 - self.deadzone)
        return max(-1.0, min(1.0, v))

    def _publish(self):
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        with self._lock:
            msg.axes = list(self.axes)
            msg.buttons = list(self.buttons)
        self.pub.publish(msg)

    def _read_loop(self):
        dirty = False
        try:
            for event in self.dev.read_loop():
                if not self._running:
                    break
                if event.type == ecodes.EV_ABS:
                    if event.code in self.abs_index:
                        idx = self.abs_index[event.code]
                        with self._lock:
                            self.axes[idx] = self._normalize(
                                event.code, event.value)
                        dirty = True
                elif event.type == ecodes.EV_KEY:
                    if event.code in self.btn_index:
                        idx = self.btn_index[event.code]
                        with self._lock:
                            self.buttons[idx] = 1 if event.value else 0
                        dirty = True
                elif event.type == ecodes.EV_SYN:
                    if dirty:
                        self._publish()
                        dirty = False
        except Exception as e:
            self.get_logger().error(f'Device read error: {e}')

    def destroy_node(self):
        self._running = False
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = JoyEvdevNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
