#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YawAlignServer
==============
角度矫正服务节点。服务 /align_yaw (yaw_align_server/srv/AlignYaw)
请求传入 target_yaw（弧度），读取TF/AMCL当前yaw，原地闭环旋转对准目标角度。
修复点：移除全局yaw取反、修正转向方向、增加180°最短路径逻辑，解决±150°来回震荡。

用法：
  ros2 run yaw_align_server yaw_align_server

调用示例（命令行，传入弧度）：
  ros2 service call /align_yaw yaw_align_server/srv/AlignYaw "{target_yaw: -0.1314}"

调用方（Python）：
  from yaw_align_server.srv import AlignYaw
  req = AlignYaw.Request()
  req.target_yaw = math.radians(-7.5)
  res = client.call(req)
"""

import math
import time
import threading

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from tf2_ros import TransformException, Buffer, TransformListener

from yaw_align_server.srv import AlignYaw


def yaw_from_quaternion(qx, qy, qz, qw) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class YawAlignServerNode(Node):
    def __init__(self):
        super().__init__('yaw_align_server')

        # ── 参数 ──
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('amcl_pose_topic', '/amcl_pose')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_frame', 'rot_center_link')
        self.declare_parameter('align_angular_speed', 0.4)      # rad/s 旋转角速度
        self.declare_parameter('min_angular_speed', 0.3)        # rad/s 角速度下限
        self.declare_parameter('yaw_tolerance', 0.1396)          # rad ≈ 8°
        self.declare_parameter('align_timeout', 60.0)           # s
        self.declare_parameter('tf_timeout', 0.2)               # s
        self.declare_parameter('use_tf', True)                  # 优先用 TF 取 yaw
        self.declare_parameter('cmd_rate', 20.0)                # Hz 发布 cmd_vel
        # 步进参数
        self.declare_parameter('step_max_angle', 25.0)          # deg 单步最大旋转角度
        self.declare_parameter('step_settle_time', 3.0)         # s 每步后停车稳定
        self.declare_parameter('step_max_iterations', 5)       # 最大步进次数
        self.declare_parameter('step_ratio', 0.7)               # 每步旋转误差比例

        self.cmd_topic = self.get_parameter('cmd_vel_topic').value
        self.amcl_topic = self.get_parameter('amcl_pose_topic').value
        self.map_frame = self.get_parameter('map_frame').value
        self.robot_frame = self.get_parameter('robot_frame').value
        self.align_speed = float(self.get_parameter('align_angular_speed').value)
        self.min_speed = float(self.get_parameter('min_angular_speed').value)
        self.yaw_tol = float(self.get_parameter('yaw_tolerance').value)
        self.align_timeout = float(self.get_parameter('align_timeout').value)
        self.tf_timeout = float(self.get_parameter('tf_timeout').value)
        self.use_tf = bool(self.get_parameter('use_tf').value)
        self.cmd_rate = float(self.get_parameter('cmd_rate').value)
        # 步进参数转弧度
        self.step_max_angle = math.radians(float(self.get_parameter('step_max_angle').value))
        self.step_settle_time = float(self.get_parameter('step_settle_time').value)
        self.step_max_iter = int(self.get_parameter('step_max_iterations').value)
        self.step_ratio = float(self.get_parameter('step_ratio').value)

        # ── 状态 ──
        self._amcl_yaw = None
        self._align_lock = threading.Lock()
        self._aligning = False

        # ── TF ──
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # ── 接口 ──
        cb_group = ReentrantCallbackGroup()
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, self.amcl_topic, self._amcl_pose_cb, 10,
            callback_group=cb_group)
        self.create_service(
            AlignYaw, '/align_yaw', self._align_cb, callback_group=cb_group)

        self.get_logger().info(
            f'YawAlignServer(步进式) 就绪: frame={self.map_frame}->{self.robot_frame}, '
            f'speed={self.align_speed}rad/s, min_speed={self.min_speed}rad/s, '
            f'tol={math.degrees(self.yaw_tol):.1f}°, '
            f'step_max={math.degrees(self.step_max_angle):.0f}°, '
            f'settle={self.step_settle_time}s, ratio={self.step_ratio}'
        )

    # ──── AMCL 位姿回调（已移除负号，标准yaw） ────
    def _amcl_pose_cb(self, msg):
        q = msg.pose.pose.orientation
        self._amcl_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

    # ──── 获取当前 yaw（已移除负号，标准坐标系） ────
    def _get_current_yaw(self):
        """返回 (yaw, source)，yaw为标准map系原始偏航角"""
        if self.use_tf:
            try:
                t = self._tf_buffer.lookup_transform(
                    self.map_frame, self.robot_frame, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
                q = t.transform.rotation
                return yaw_from_quaternion(q.x, q.y, q.z, q.w), 'tf'
            except TransformException as e:
                self.get_logger().warn(
                    f'TF 获取失败，改用 amcl_pose: {e}', throttle_duration_sec=1.0)
        if self._amcl_yaw is None:
            raise RuntimeError('无可用 yaw 数据（TF 与 /amcl_pose 均未就绪）')
        return self._amcl_yaw, 'amcl'

    # ──── 服务回调 ────
    def _align_cb(self, request, response):
        with self._align_lock:
            if self._aligning:
                response.success = False
                response.message = '已有对准任务正在执行'
                return response
            self._aligning = True

        try:
            ok, msg = self._do_align(float(request.target_yaw))
            response.success = ok
            response.message = msg
            return response
        finally:
            self._aligning = False
            self._publish_stop()

    # ──── 对准主循环（恒速旋转 + 提前停车 + 二次微调）────
    def _do_align(self, target_yaw: float):
        # 到点后先等定位收敛再读起始 yaw，避免 AMCL/TF 还没稳定导致误差算错
        SETTLE_TIME = 1.5
        self.get_logger().info(f'等待定位稳定 {SETTLE_TIME}s ...')
        self._wait_settle(SETTLE_TIME, 1.0 / self.cmd_rate)

        try:
            start_yaw, src = self._get_current_yaw()
        except RuntimeError as e:
            return False, str(e)

        # 计算需要旋转的相对角度（最短路径）
        err = normalize_angle(target_yaw - start_yaw)
        direction = 1.0 if err >= 0 else -1.0
        target_delta = abs(err)  # 需要转的总角度（正值）

        self.get_logger().info(
            f'开始相对角度旋转 [来源={src}]: 起始={math.degrees(start_yaw):.2f}°, '
            f'目标={math.degrees(target_yaw):.2f}°, '
            f'需转={math.degrees(target_delta):.2f}° 方向={"左" if direction > 0 else "右"}')

        # 第一阶段：恒速主旋转
        ok, final_yaw = self._coarse_rotate(
            target_yaw, start_yaw, direction, target_delta)
        if ok:
            return True, f'对准成功 yaw={math.degrees(final_yaw):.2f}°'

        # 第二阶段：步进微调（0.3rad/s 转一步 0.4s，停，看误差，重复）
        ok, final_yaw = self._step_rotate(target_yaw, final_yaw)
        if ok:
            return True, f'对准成功(步进) yaw={math.degrees(final_yaw):.2f}°'
        final_err = normalize_angle(target_yaw - final_yaw)
        return False, f'步进后误差{math.degrees(final_err):.2f}°超容差'

    def _coarse_rotate(self, target_yaw, start_yaw, direction, target_delta):
        """第一阶段：恒速旋转，提前停车补偿惯性。返回 (是否成功, 当前yaw)。"""
        INERTIA_COMPENSATION = math.radians(15.0)   # 提前停车角度
        STARTUP_SETTLE_TIME = 1.5                    # 起步稳定时间
        speed = self.min_speed                        # 0.3 rad/s
        t_start = self.get_clock().now()
        last_log = 0.0

        while rclpy.ok():
            elapsed = (self.get_clock().now() - t_start).nanoseconds / 1e9
            if elapsed > self.align_timeout:
                self._publish_stop()
                return False, start_yaw

            try:
                current, src = self._get_current_yaw()
            except RuntimeError as e:
                self.get_logger().warn(f'{e}', throttle_duration_sec=1.0)
                self._publish_stop()
                time.sleep(1.0 / self.cmd_rate)
                continue

            rotated = normalize_angle(current - start_yaw)
            rotated_signed = rotated * direction
            remaining = target_delta - rotated_signed

            # 停车条件: 进入 [0, 惯性补偿] 区间(正常接近)或 remaining<0(转过头)
            # 起步阶段不判断, 避免打滑误判
            if elapsed > STARTUP_SETTLE_TIME and remaining <= INERTIA_COMPENSATION:
                self._publish_stop()
                time.sleep(1.0)  # 等惯性消除
                break

            cmd = Twist()
            cmd.angular.z = direction * speed
            self.cmd_pub.publish(cmd)

            now = time.monotonic()
            if now - last_log > 0.3:
                self.get_logger().info(
                    f'  粗调中: 已转={math.degrees(rotated_signed):.2f}°, '
                    f'目标={math.degrees(target_delta):.2f}°, '
                    f'剩余={math.degrees(remaining):.2f}°, '
                    f'停车阈值={math.degrees(INERTIA_COMPENSATION):.1f}°')
                last_log = now

            time.sleep(1.0 / self.cmd_rate)

        # 读停车后最终角度
        try:
            final, _ = self._get_current_yaw()
        except RuntimeError:
            return False, start_yaw

        final_err = normalize_angle(target_yaw - final)
        self.get_logger().info(
            f'粗调停车: 最终={math.degrees(final):.2f}°, '
            f'目标={math.degrees(target_yaw):.2f}°, '
            f'误差={math.degrees(final_err):+.2f}°')
        return abs(final_err) <= self.yaw_tol, final

    def _step_rotate(self, target_yaw, current_yaw):
        """第二阶段：步进式微调。每步 0.3rad/s 转 0.4s(≈7°)，停车等定位稳定后看误差。
        返回 (是否成功, 当前yaw)。"""
        STEP_SPEED = 0.3         # rad/s（底盘最小可用角速度）
        STEP_DURATION = 0.4      # s → 每步约 0.12rad ≈ 6.9°
        STEP_SETTLE = 1.0        # s 每步后等定位收敛
        MAX_STEPS = 10           # 最大步数

        for step in range(MAX_STEPS):
            err = normalize_angle(target_yaw - current_yaw)
            if abs(err) <= self.yaw_tol:
                self.get_logger().info(
                    f'步进 {step}/{MAX_STEPS} 已在容差内: '
                    f'当前={math.degrees(current_yaw):.2f}°, '
                    f'误差={math.degrees(err):+.2f}°')
                return True, current_yaw

            direction = 1.0 if err >= 0 else -1.0
            self.get_logger().info(
                f'步进 {step + 1}/{MAX_STEPS}: 当前={math.degrees(current_yaw):.2f}°, '
                f'目标={math.degrees(target_yaw):.2f}°, '
                f'误差={math.degrees(err):+.2f}°, '
                f'方向={"左" if direction > 0 else "右"} '
                f'({STEP_SPEED}rad/s × {STEP_DURATION}s)')

            # 转一步
            self._pulse(STEP_DURATION, direction * STEP_SPEED)
            # 停车等定位稳定
            self._publish_stop()
            self._wait_settle(STEP_SETTLE, 1.0 / self.cmd_rate)

            try:
                current_yaw, _ = self._get_current_yaw()
            except RuntimeError as e:
                self.get_logger().warn(f'步进后读角度失败: {e}')
                return False, current_yaw

        # 达到最大步数，最终判断
        final_err = normalize_angle(target_yaw - current_yaw)
        self.get_logger().info(
            f'步进结束(达最大步数 {MAX_STEPS}): 最终={math.degrees(current_yaw):.2f}°, '
            f'误差={math.degrees(final_err):+.2f}°')
        return abs(final_err) <= self.yaw_tol, current_yaw

    def _pulse(self, duration: float, angular_z: float):
        """发送指定时长角速度脉冲"""
        cmd = Twist()
        cmd.angular.z = float(angular_z)
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < duration:
            self.cmd_pub.publish(cmd)
            time.sleep(0.01)

    def _wait_settle(self, seconds: float, period: float):
        """持续发布停车指令，等待定位收敛"""
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < seconds:
            self.cmd_pub.publish(Twist())
            time.sleep(period)

    def _publish_stop(self):
        """多发3次停车指令确保底盘收到"""
        stop = Twist()
        for _ in range(3):
            self.cmd_pub.publish(stop)


def main(args=None):
    rclpy.init(args=args)
    node = YawAlignServerNode()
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