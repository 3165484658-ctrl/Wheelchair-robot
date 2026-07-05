#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nav_and_align：导航到点 → 调用角度校准服务。

运行时通过参数传入目标点，不用订阅话题。

用法：
  ros2 run person_tracker nav_and_align --ros-args \
    -p target_x:=0.5 -p target_y:=-0.3 -p target_yaw:=1.5708

流程：
  1. 发起 nav2 NavigateToPose 导航到 (target_x, target_y, target_yaw)
  2. 导航到达后等待定位稳定
  3. 调用 /align_yaw 服务校准到目标 yaw
  4. 完成后发布 /nav_align_done (std_msgs/Bool) 并退出
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, Quaternion
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import Bool
from yaw_align_server.srv import AlignYaw


def euler_to_quat(yaw):
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


class NavAndAlignNode(Node):
    def __init__(self):
        super().__init__('nav_and_align')

        # ── 参数 ──
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw', 0.0)
        self.declare_parameter('done_topic', '/nav_align_done')
        self.declare_parameter('align_service', '/align_yaw')
        self.declare_parameter('wait_after_nav', 2.0)

        self.target_x = float(self.get_parameter('target_x').value)
        self.target_y = float(self.get_parameter('target_y').value)
        self.target_yaw = float(self.get_parameter('target_yaw').value)
        self.done_topic = self.get_parameter('done_topic').value
        self.align_service = self.get_parameter('align_service').value
        self.wait_after_nav = float(self.get_parameter('wait_after_nav').value)

        # ── 状态 ──
        self._nav_done = False
        self._nav_result = False

        # ── 接口 ──
        self._done_pub = self.create_publisher(Bool, self.done_topic, 10)
        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._align_client = self.create_client(AlignYaw, self.align_service)

        self.get_logger().info(
            f'NavAndAlign: target=({self.target_x:.3f}, {self.target_y:.3f}, '
            f'yaw={self.target_yaw:.4f}rad), wait_after_nav={self.wait_after_nav}s')

    # ──── 主流程 ────
    def run(self):
        # 1. 导航
        if not self._do_nav():
            self.get_logger().error('导航失败，任务终止')
            self._finish()
            return False
        self.get_logger().info('导航到达目标点')

        # 2. 等待定位稳定
        self.get_logger().info(f'等待 {self.wait_after_nav}s 定位稳定...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= self.wait_after_nav:
                break
            rclpy.spin_once(self, timeout_sec=0.1)

        # 3. 调用角度校准服务
        if not self._do_align():
            self.get_logger().warn('角度校准未成功')
        else:
            self.get_logger().info('角度校准完成')

        self._finish()
        return True

    # ──── 导航 ────
    def _do_nav(self) -> bool:
        self._nav_done = False
        self._nav_result = False

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        goal.pose.pose.orientation = euler_to_quat(self.target_yaw)

        self._nav_client.wait_for_server()
        self.get_logger().info(
            f'发送导航目标: x={self.target_x:.3f}, y={self.target_y:.3f}')
        future = self._nav_client.send_goal_async(goal)
        future.add_done_callback(self._nav_response_cb)

        while rclpy.ok() and not self._nav_done:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self._nav_result

    def _nav_response_cb(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('导航目标被拒绝')
            self._nav_done = True
            self._nav_result = False
            return
        self.get_logger().info('导航目标已接受，等待到达...')
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._nav_result_cb)

    def _nav_result_cb(self, future):
        result = future.result()
        self._nav_done = True
        self._nav_result = result.status == 4  # SUCCEEDED

    # ──── 角度校准 ────
    def _do_align(self) -> bool:
        if not self._align_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error(f'校准服务 {self.align_service} 不可用')
            return False
        req = AlignYaw.Request()
        req.target_yaw = float(self.target_yaw)
        self.get_logger().info(
            f'调用角度校准服务: target_yaw={self.target_yaw:.4f}rad')
        future = self._align_client.call_async(req)
        while rclpy.ok() and not future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        if not future.done():
            self.get_logger().error('校准服务调用超时')
            return False
        result = future.result()
        if result is None or not result.success:
            self.get_logger().warn(
                f'角度校准未成功: {result.message if result else "无响应"}')
            return False
        self.get_logger().info(f'角度校准完成: {result.message}')
        return True

    def _finish(self):
        self._done_pub.publish(Bool(data=True))
        self.get_logger().info('任务结束')


def main(args=None):
    rclpy.init(args=args)
    node = NavAndAlignNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
