#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YawAlign (步进式角度校准)
========================
导航到点结束后用于角度校准。

工作流:
  1. 服务 /align_yaw_step 收到目标 yaw（弧度）
  2. 从 /amcl_pose 读取当前 yaw
  3. 计算误差 -> 旋转调整一次角度
  4. 停车等待 settle_time 秒（让 AMCL 收敛）
  5. 重新读取 yaw，重新计算误差，重复 3~4
  6. 误差在 yaw_tolerance 内即完成

服务接口 (yaw_align/srv/AlignYawStep):
  float64 target_yaw
  ---
  bool   success
  string message

命令行调用:
  ros2 service call /align_yaw_step yaw_align/srv/AlignYawStep "{target_yaw: 0.5}"

Python 调用:
  from yaw_align.srv import AlignYawStep
  req = AlignYawStep.Request()
  req.target_yaw = 0.5
  res = client.call(req)
"""

import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped

from yaw_align.srv import AlignYawStep


def yaw_from_quaternion(qx, qy, qz, qw) -> float:
    """四元数 -> 偏航角（标准 ROS REP-103 坐标系，逆时针为正）"""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    """归一化到 [-pi, pi]，最短路径"""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class YawAlignNode(Node):
    def __init__(self):
        super().__init__('yaw_align_node')

        # ── 参数 ──
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('amcl_pose_topic', '/amcl_pose')
        self.declare_parameter('yaw_tolerance', 0.05)      # rad
        self.declare_parameter('angular_speed', 0.4)       # rad/s
        self.declare_parameter('settle_time', 2.0)         # s AMCL 收敛等待
        self.declare_parameter('max_iterations', 30)
        self.declare_parameter('timeout', 60.0)            # s

        self.cmd_topic = self.get_parameter('cmd_vel_topic').value
        self.amcl_topic = self.get_parameter('amcl_pose_topic').value
        self.yaw_tol = float(self.get_parameter('yaw_tolerance').value)
        self.ang_speed = float(self.get_parameter('angular_speed').value)
        self.settle_time = float(self.get_parameter('settle_time').value)
        self.max_iter = int(self.get_parameter('max_iterations').value)
        self.timeout = float(self.get_parameter('timeout').value)

        # ── 状态 ──
        self._amcl_yaw = None
        self._amcl_stamp = None
        self._lock = threading.Lock()
        self._busy = False

        # ── 接口 ──
        cb = ReentrantCallbackGroup()
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, self.amcl_topic,
            self._amcl_cb, 10, callback_group=cb)
        self.create_service(
            AlignYawStep, '/align_yaw_step', self._service_cb, callback_group=cb)

        self.get_logger().info(
            f'YawAlign 就绪: amcl_topic={self.amcl_topic}, cmd_topic={self.cmd_topic}, '
            f'tol=±{math.degrees(self.yaw_tol):.2f}°, speed={self.ang_speed}rad/s, '
            f'settle={self.settle_time}s, max_iter={self.max_iter}'
        )

    # ──── AMCL 回调：记录最新 yaw 与时间戳 ────
    def _amcl_cb(self, msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation
        self._amcl_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        self._amcl_stamp = msg.header.stamp

    # ──── 获取当前 AMCL yaw（等待新数据可选）────
    def _get_yaw(self, wait_fresh=False, fresh_after=None):
        """返回 (yaw, stamp)。wait_fresh=True 时阻塞等待一个比 fresh_after 更新的位姿"""
        if not wait_fresh:
            if self._amcl_yaw is None:
                raise RuntimeError('尚未收到 /amcl_pose 数据')
            return self._amcl_yaw, self._amcl_stamp

        # 等待新的 amcl 位姿（停车后 AMCL 会更新）
        t0 = time.monotonic()
        while rclpy.ok():
            if self._amcl_yaw is not None:
                if fresh_after is None or self._amcl_stamp is None or \
                   (self._amcl_stamp.sec + self._amcl_stamp.nanosec * 1e-9) > fresh_after:
                    return self._amcl_yaw, self._amcl_stamp
            if time.monotonic() - t0 > self.settle_time + 1.0:
                # 拿不到更新的就退而用当前最新值
                if self._amcl_yaw is not None:
                    return self._amcl_yaw, self._amcl_stamp
                raise RuntimeError('等待 AMCL 新位姿超时')
            time.sleep(0.05)
        raise RuntimeError('rclpy 关闭')

    # ──── 服务回调 ────
    def _service_cb(self, request, response):
        with self._lock:
            if self._busy:
                response.success = False
                response.message = '已有校准任务执行中'
                return response
            self._busy = True

        try:
            ok, msg = self._do_align(float(request.target_yaw))
            response.success = ok
            response.message = msg
            return response
        finally:
            self._busy = False
            self._publish_stop()

    # ──── 校准主循环：步进式 ────
    def _do_align(self, target_yaw: float):
        # 初始读取
        try:
            current, stamp = self._get_yaw()
        except RuntimeError as e:
            return False, str(e)

        err = normalize_angle(target_yaw - current)
        self.get_logger().info(
            f'开始步进校准: 当前={math.degrees(current):.2f}°, '
            f'目标={math.degrees(target_yaw):.2f}°, '
            f'误差={math.degrees(err):+.2f}°'
        )

        t_start = self.get_clock().now()

        for it in range(1, self.max_iter + 1):
            # 超时
            elapsed = (self.get_clock().now() - t_start).nanoseconds / 1e9
            if elapsed > self.timeout:
                return False, f'超时 {elapsed:.1f}s，已完成 {it - 1} 步'

            # 重新读取 yaw（每步重新计算误差）
            try:
                current, _ = self._get_yaw()
            except RuntimeError as e:
                self.get_logger().warn(f'{e}')
                self._publish_stop()
                time.sleep(0.2)
                continue

            err = normalize_angle(target_yaw - current)

            # 满足容差
            if abs(err) <= self.yaw_tol:
                self.get_logger().info(
                    f'✓ 第{it}步校准完成: yaw={math.degrees(current):.2f}°, '
                    f'误差={math.degrees(err):+.2f}°'
                )
                return True, f'校准成功 yaw={math.degrees(current):.2f}° 误差={math.degrees(err):+.2f}°'

            # 旋转方向：err>0 逆时针(+)，err<0 顺时针(-)
            direction = 1.0 if err > 0 else -1.0
            # 旋转量 = 误差本身（一步到位，但受角速度与停车限制自然变成步进）
            # 为避免过冲，单步旋转量取误差的 90%，剩余靠后续步收敛
            step_angle = abs(err) * 0.9
            duration = step_angle / self.ang_speed

            self.get_logger().info(
                f'[步{it}] err={math.degrees(err):+.2f}°, '
                f'旋转 {math.degrees(step_angle):.2f}° @ {self.ang_speed:.2f}rad/s × {duration:.2f}s, '
                f'随后停车等待 {self.settle_time}s'
            )

            # 发送角速度脉冲
            self._rotate_pulse(duration, direction * self.ang_speed)
            self._publish_stop()

            # 等待 AMCL 收敛
            self._wait(self.settle_time)

        return False, f'达到最大步进次数 {self.max_iter}'

    # ──── 发送指定时长的角速度脉冲 ────
    def _rotate_pulse(self, duration: float, angular_z: float):
        cmd = Twist()
        cmd.angular.z = float(angular_z)
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < duration:
            self.cmd_pub.publish(cmd)
            time.sleep(0.02)

    # ──── 阻塞等待（期间持续发停车指令）────
    def _wait(self, seconds: float):
        t0 = time.monotonic()
        stop = Twist()
        while rclpy.ok() and time.monotonic() - t0 < seconds:
            self.cmd_pub.publish(stop)
            time.sleep(0.05)

    # ──── 多发停车 ────
    def _publish_stop(self):
        stop = Twist()
        for _ in range(3):
            self.cmd_pub.publish(stop)


def main(args=None):
    rclpy.init(args=args)
    node = YawAlignNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
