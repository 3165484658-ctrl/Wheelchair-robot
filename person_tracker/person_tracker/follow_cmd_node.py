#!/usr/bin/env python3
"""人脸跟踪控制节点。

订阅锁定目标人员，生成 cmd_vel 控制跟随。
同时订阅 /scan 雷达，前方 180° 内有障碍物 < 20cm 时紧急停车。
"""

import math
import time
import signal
import rclpy
from rclpy.node import Node
from person_follow_msgs.msg import PersonDetectionArray
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
import numpy as np


class FollowCmdNode(Node):
    def __init__(self):
        super().__init__('follow_cmd_node')

        self.declare_parameter('tracked_topic', '/tracked_person')
        self.declare_parameter('raw_detections_topic', '/person_detections')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('max_linear_vel', 0.25)
        self.declare_parameter('max_angular_vel', 0.8)
        self.declare_parameter('target_distance', 1.5)
        self.declare_parameter('distance_deadzone', 0.3)
        self.declare_parameter('center_deadzone', 40)
        self.declare_parameter('lost_timeout_sec', 0.5)
        self.declare_parameter('recovery_duration', 3.0)
        self.declare_parameter('recovery_angular_vel', 0.5)
        # 雷达紧急停车
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('stop_distance', 0.2)      # 20cm 内停车
        self.declare_parameter('scan_front_deg', 180)     # 前方检测范围（度）

        trk_topic = self.get_parameter('tracked_topic').value
        raw_topic = self.get_parameter('raw_detections_topic').value
        cmd_topic = self.get_parameter('cmd_vel_topic').value
        self.img_w = self.get_parameter('image_width').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.target_dist = self.get_parameter('target_distance').value
        self.dist_dz = self.get_parameter('distance_deadzone').value
        self.center_dz = self.get_parameter('center_deadzone').value
        self.lost_timeout = self.get_parameter('lost_timeout_sec').value
        self.recovery_dur = self.get_parameter('recovery_duration').value
        self.recovery_w = self.get_parameter('recovery_angular_vel').value
        # 雷达参数
        scan_topic = self.get_parameter('scan_topic').value
        self.stop_dist = self.get_parameter('stop_distance').value
        self.scan_front_deg = self.get_parameter('scan_front_deg').value

        self._target = None
        self._last_target_time = None
        self._last_angular_dir = 0.0
        self._lost_start_time = None
        self._was_tracking = False
        self._raw_has_person = False
        self._raw_last_time = None
        # 雷达
        self._scan_ranges = []
        self._scan_angle_min = 0.0
        self._scan_angle_increment = 0.0
        self._front_indices = []       # 前方 180° 对应的索引（仅首次计算）
        self._scan_received = False    # 是否收到过雷达数据
        self._loop_cnt = 0             # 控制循环计数，用于周期状态输出

        self.create_subscription(
            PersonDetectionArray, trk_topic, self._on_tracked, 10)
        self.create_subscription(
            PersonDetectionArray, raw_topic, self._on_raw_detections, 10)
        self.create_subscription(
            LaserScan, scan_topic, self._on_scan, 10)
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.timer = self.create_timer(0.05, self._control_loop)  # 20 Hz

        self.get_logger().info(
            f'Follow cmd node: target_dist={self.target_dist}m, '
            f'max_v={self.max_v}, max_w={self.max_w}, '
            f'recovery={self.recovery_dur}s, '
            f'lidar_stop={self.stop_dist*100:.0f}cm / +-{self.scan_front_deg/2:.0f}deg')

    # ========== 雷达紧急停车 ==========
    def _on_scan(self, msg: LaserScan):
        self._scan_ranges = list(msg.ranges)
        self._scan_received = True
        if not self._front_indices:
            self._scan_angle_min = msg.angle_min
            self._scan_angle_increment = msg.angle_increment
            half = math.radians(self.scan_front_deg / 2.0)
            for i in range(len(msg.ranges)):
                angle = msg.angle_min + i * msg.angle_increment
                if -half <= angle <= half:
                    self._front_indices.append(i)

    def _check_lidar_stop(self) -> bool:
        """前方 180° 内有障碍物 < stop_dist → 紧急停车"""
        if not self._front_indices or not self._scan_ranges:
            return False
        for i in self._front_indices:
            if i >= len(self._scan_ranges):
                break
            d = self._scan_ranges[i]
            if math.isfinite(d) and d < self.stop_dist:
                self.get_logger().warn(
                    f'[雷达急停] 前方 {d*100:.0f}cm < {self.stop_dist*100:.0f}cm',
                    throttle_duration_sec=1.0)
                return True
        return False

    # ========== 目标跟踪 ==========
    def _on_tracked(self, msg: PersonDetectionArray):
        if msg.detections:
            self._target = msg.detections[0]
            self._last_target_time = self.get_clock().now()
        else:
            self._target = None

    def _on_raw_detections(self, msg: PersonDetectionArray):
        self._raw_has_person = len(msg.detections) > 0
        if self._raw_has_person:
            self._raw_last_time = self.get_clock().now()

    def _control_loop(self):
        self._loop_cnt += 1

        # 先检查雷达障碍物 → 紧急停车
        if self._check_lidar_stop():
            self.cmd_pub.publish(Twist())
            return

        cmd = Twist()
        now = self.get_clock().now()

        has_target = (self._target is not None
                      and self._last_target_time is not None
                      and (now - self._last_target_time).nanoseconds * 1e-9
                      < self.lost_timeout)

        raw_person_visible = (self._raw_has_person
                              and self._raw_last_time is not None
                              and (now - self._raw_last_time).nanoseconds * 1e-9
                              < 0.5)

        # 周期输出状态（每秒一次）
        if self._loop_cnt % 20 == 0:
            parts = []
            if has_target:
                t = self._target
                parts.append(f'跟踪中 cx={t.center_x:.0f} dist={t.estimated_distance:.2f}m')
            elif self._was_tracking:
                parts.append('丢失恢复中')
            else:
                parts.append('空闲等待')
            parts.append(f'雷达={"有" if self._scan_received else "无"}')
            self.get_logger().info(' | '.join(parts), throttle_duration_sec=1.0)

        if has_target:
            # ---- normal tracking ----
            self._was_tracking = True
            self._lost_start_time = None

            t = self._target
            img_cx = self.img_w / 2.0

            offset = t.center_x - img_cx
            if abs(offset) > self.center_dz:
                norm = offset / (self.img_w / 2.0)
                cmd.angular.z = float(-np.clip(norm, -1.0, 1.0) * self.max_w)
                self._last_angular_dir = cmd.angular.z

            dist_err = t.estimated_distance - self.target_dist
            if dist_err > self.dist_dz:
                cmd.linear.x = float(min(self.max_v, dist_err * 0.35))
            elif dist_err < -self.dist_dz:
                cmd.linear.x = float(max(-self.max_v * 0.3, dist_err * 0.2))

        elif self._was_tracking and self._last_angular_dir != 0.0:
            # ---- recovery rotation ----
            if self._lost_start_time is None:
                self._lost_start_time = now
                self.get_logger().info(
                    f'Target lost, rotating '
                    f'{"left" if self._last_angular_dir > 0 else "right"} '
                    f'for up to {self.recovery_dur}s')

            lost_elapsed = (now - self._lost_start_time).nanoseconds * 1e-9

            if raw_person_visible:
                pass
            elif lost_elapsed < self.recovery_dur:
                sign = 1.0 if self._last_angular_dir > 0 else -1.0
                cmd.angular.z = float(sign * self.recovery_w)
            else:
                self._was_tracking = False
                self._last_angular_dir = 0.0
                self.get_logger().info('Recovery rotation finished, stopping')
        else:
            # ---- idle ----
            self._was_tracking = False
            self._lost_start_time = None

        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = FollowCmdNode()

    # 提前注册信号处理：在 ROS 关掉 context 之前先发零速度
    def _sigint_handler(sig, frame):
        node.get_logger().info('Ctrl+C 收到，发送零速度停车...')
        for _ in range(15):
            node.cmd_pub.publish(Twist())
            time.sleep(0.02)
        # 恢复默认信号，让 rclpy 正常处理
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _sigint_handler)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
