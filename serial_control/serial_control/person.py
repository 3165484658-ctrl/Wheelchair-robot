#!/usr/bin/env python3
"""单点导航：Nav2 到点后原地转 180°，认证人脸→人体左右对齐→后退靠近，发布 achieve_onepoint。

注意：摄像头后置，机器人背后对人脸。
  - 左右对齐方向反转（人脸偏左→机器人左转）
  - 走近人脸 = 后退（linear.x 为负）

流程：
  1. Nav2 导航到目标点 (x, y, yaw)
  2. 等待 5s
  3. 原地旋转 180°
  4. 调用 register_face 认证人脸，等 /tracked_person 出现（复用 tracker 管线）
  5. 用人体检测 /tracked_person 左右对齐到画面正中间（只 angular）
  6. 后退直到距人脸 target_distance (默认 0.3m)
  7. 发布 achieve_onepoint

使用：
  ros2 run person_tracker onepoint -- <x> <y> <角度(度)>
  例: ros2 run person_tracker onepoint -- -0.028 -0.35 -22.7

前置条件：tracker 系统需先启动（含 face_verify）
  ros2 launch person_tracker tracker.launch.py enable_face_verify:=true
"""

import math
import sys

import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist, Quaternion
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from std_srvs.srv import Trigger
from nav2_msgs.action import NavigateToPose
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from person_follow_msgs.msg import PersonDetectionArray


def yaw_from_quaternion(q: Quaternion) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quaternion_from_yaw(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


class OnePointNode(Node):
    STATE_NAV = 'navigate'
    STATE_WAIT = 'wait'
    STATE_ROTATE = 'rotate'
    STATE_FACE_VERIFY = 'face_verify'
    STATE_FACE_ALIGN = 'face_align'
    STATE_BACKUP = 'backup'
    STATE_DONE = 'done'

    def __init__(self, target_x: float, target_y: float, target_yaw_deg: float):
        super().__init__('onepoint')

        self.target_x = target_x
        self.target_y = target_y
        self.target_yaw_deg = target_yaw_deg

        self.state = self.STATE_NAV
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.odom_ready = False

        # Wait state
        self._wait_start_time = None

        # Rotate state
        self.rotate_target_yaw = 0.0

        # Face verify / align / backup state
        self._target = None           # PersonDetection from /tracked_person
        self._target_time = None      # Time of last target update
        self._verify_start_time = None
        self._align_start_time = None
        self._backup_start_time = None

        # Camera display (from tracker pipeline, not our own camera)
        self.bridge = CvBridge()
        self._latest_img_msg = None

        # ---- parameters ----
        self.declare_parameter('angular_speed', 0.4)
        self.declare_parameter('yaw_tolerance', 0.05)

        # Face alignment (same logic as follow_cmd_node)
        self.declare_parameter('image_width', 640)
        self.declare_parameter('center_deadzone', 40)
        self.declare_parameter('align_max_angular_vel', 0.8)
        self.declare_parameter('align_timeout', 40.0)

        # Backup to target distance
        self.declare_parameter('target_distance', 0.3)
        self.declare_parameter('distance_deadzone', 0.05)
        self.declare_parameter('backup_linear_speed', 0.1)
        self.declare_parameter('backup_timeout', 10.0)

        # Wait before rotate
        self.declare_parameter('wait_before_rotate', 5.0)

        # Face verify timeout
        self.declare_parameter('face_verify_timeout', 20.0)

        # Rear camera device (for switch_camera)
        self.declare_parameter('rear_camera_device', '/dev/video1')

        # Topic
        self.declare_parameter('tracked_topic', '/tracked_person')

        self.angular_speed = self.get_parameter('angular_speed').value
        self.yaw_tolerance = self.get_parameter('yaw_tolerance').value
        self.img_w = self.get_parameter('image_width').value
        self.center_dz = self.get_parameter('center_deadzone').value
        self.align_max_w = self.get_parameter('align_max_angular_vel').value
        self.align_timeout = self.get_parameter('align_timeout').value
        self.target_dist = self.get_parameter('target_distance').value
        self.dist_dz = self.get_parameter('distance_deadzone').value
        self.backup_speed = self.get_parameter('backup_linear_speed').value
        self.backup_timeout = self.get_parameter('backup_timeout').value
        self.wait_before_rotate = self.get_parameter('wait_before_rotate').value
        self.face_verify_timeout = self.get_parameter('face_verify_timeout').value
        self.rear_camera_device = self.get_parameter('rear_camera_device').value
        trk_topic = self.get_parameter('tracked_topic').value

        # Publishers & subscribers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, 'robot_status', 10)

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        self.trk_sub = self.create_subscription(
            PersonDetectionArray, trk_topic, self.tracked_callback, 10)
        self.cam_sub = self.create_subscription(
            Image, '/camera/image_raw', self.camera_callback, 10)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.register_face_client = self.create_client(Trigger, 'register_face')
        self.switch_camera_client = self.create_client(Trigger, 'switch_camera')
        self.control_timer = self.create_timer(0.05, self.control_loop)

    # ---- callbacks ----

    def odom_callback(self, msg: Odometry):
        self.odom_x = msg.pose.pose.position.x
        self.odom_y = msg.pose.pose.position.y
        self.odom_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.odom_ready = True

    def tracked_callback(self, msg: PersonDetectionArray):
        if msg.detections:
            self._target = msg.detections[0]
            self._target_time = self.get_clock().now()
        else:
            self._target = None

    def camera_callback(self, msg: Image):
        self._latest_img_msg = msg

    # ---- helpers ----

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def send_nav_goal(self) -> bool:
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        goal.pose.pose.orientation = quaternion_from_yaw(
            math.radians(self.target_yaw_deg))

        self.get_logger().info(
            f'导航目标: x={self.target_x:.3f}, y={self.target_y:.3f}, '
            f'yaw={self.target_yaw_deg:.1f}°')

        if not self.nav_client.wait_for_server(timeout_sec=30.0):
            self.get_logger().error('navigate_to_pose action 服务不可用')
            return False

        send_future = self.nav_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('导航目标被拒绝')
            return False

        self.get_logger().info('导航目标已接受，等待到达...')
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result()
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(f'导航失败, status={result.status}')
            return False

        self.get_logger().info('导航到达目标点')
        return True

    # ---- state transitions ----

    def start_wait(self):
        self.state = self.STATE_WAIT
        self._wait_start_time = self.get_clock().now()
        self.stop_robot()
        self.get_logger().info(f'到达目标点，等待 {self.wait_before_rotate}s 后旋转')

    def start_rotate(self):
        # Hardcoded 180° rotation
        self.rotate_target_yaw = normalize_angle(self.odom_yaw + math.pi)
        self.state = self.STATE_ROTATE
        self.get_logger().info('开始原地旋转 180°')

    def start_face_verify(self):
        self.state = self.STATE_FACE_VERIFY
        self._verify_start_time = self.get_clock().now()
        # 先切换到后置摄像头
        self._switch_camera_future = None
        if self.switch_camera_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().info(f'切换摄像头到后置 {self.rear_camera_device}')
            req = Trigger.Request()
            self._switch_camera_future = self.switch_camera_client.call_async(req)
        else:
            self.get_logger().warn('switch_camera 服务不可用，不切换摄像头')
        # 调用 register_face 服务认证人脸
        self._register_future = None
        # register_face 等摄像头切换完成后再调用（在 control_loop 中处理）

    def start_face_align(self):
        self.state = self.STATE_FACE_ALIGN
        self._align_start_time = self.get_clock().now()
        self.get_logger().info('开始人体左右对齐（只旋转，不前后）')

    def start_backup(self):
        self.state = self.STATE_BACKUP
        self._backup_start_time = self.get_clock().now()
        self.get_logger().info(
            f'开始后退靠近人脸，目标距离 {self.target_dist:.2f} m')

    def finish(self):
        self.stop_robot()
        cv2.destroyAllWindows()
        # 切回前置摄像头（switch_camera 来回切换：第二次调用自动切回原始设备）
        if self.switch_camera_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().info('切回前置摄像头')
            req = Trigger.Request()
            future = self.switch_camera_client.call_async(req)
            try:
                rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
            except Exception:
                pass
        msg = String()
        msg.data = 'achieve_onepoint'
        self.status_pub.publish(msg)
        self.state = self.STATE_DONE
        self.get_logger().info('任务完成，已发布 achieve_onepoint')

    # ---- control loop ----

    def control_loop(self):
        if self.state == self.STATE_NAV or self.state == self.STATE_DONE:
            return
        if not self.odom_ready:
            return

        cmd = Twist()
        now = self.get_clock().now()

        # ---- WAIT: pause before rotating ----
        if self.state == self.STATE_WAIT:
            elapsed = (now - self._wait_start_time).nanoseconds * 1e-9
            if elapsed >= self.wait_before_rotate:
                self.start_rotate()
            return

        # ---- ROTATE: turn 180° ----
        if self.state == self.STATE_ROTATE:
            yaw_err = normalize_angle(self.rotate_target_yaw - self.odom_yaw)
            if abs(yaw_err) <= self.yaw_tolerance:
                self.stop_robot()
                self.start_face_verify()
                return
            # Proportional speed: slow down near target, min to overcome friction
            kp = 2.0
            ang_speed = min(kp * abs(yaw_err), self.angular_speed)
            ang_speed = max(ang_speed, 0.06)
            cmd.angular.z = ang_speed if yaw_err > 0.0 else -ang_speed

        # ---- FACE_VERIFY: switch camera, register face, wait for /tracked_person ----
        elif self.state == self.STATE_FACE_VERIFY:
            elapsed = (now - self._verify_start_time).nanoseconds * 1e-9
            if elapsed > self.face_verify_timeout:
                self.get_logger().warn(
                    f'人脸认证超时 ({self.face_verify_timeout}s)，跳过认证直接对齐')
                self.start_face_align()
                return

            # 等摄像头切换完成
            if self._switch_camera_future is not None and not self._switch_camera_future.done():
                return  # 还在切换中，等下一次

            # 摄像头切换完成后，调用 register_face
            if self._register_future is None:
                if self.register_face_client.wait_for_server(timeout_sec=3.0):
                    req = Trigger.Request()
                    future = self.register_face_client.call_async(req)
                    self._register_future = future
                    self.get_logger().info('已调用 register_face，等待人脸认证...')
                else:
                    self.get_logger().warn('register_face 服务不可用，跳过认证直接对齐')
                    self.start_face_align()
                    return

            # 检查 register_face 结果
            if self._register_future is not None and self._register_future.done():
                result = self._register_future.result()
                if result.success:
                    self.get_logger().info(f'人脸注册成功: {result.message}')
                else:
                    self.get_logger().warn(f'人脸注册失败: {result.message}，跳过认证直接对齐')
                    self.start_face_align()
                    return
                self._register_future = None

            # 等 /tracked_person 出现（face_verify 认证后 person_lock 锁定）
            if self._target is not None:
                self.get_logger().info('已检测到人体目标，开始对齐')
                self.start_face_align()
                return

        # ---- FACE_ALIGN: center body horizontally (only angular) ----
        elif self.state == self.STATE_FACE_ALIGN:
            # Timeout check
            elapsed = (now - self._align_start_time).nanoseconds * 1e-9
            if elapsed > self.align_timeout:
                self.get_logger().warn(
                    f'人体对齐超时 ({self.align_timeout}s)，跳过')
                self.stop_robot()
                self.finish()
                return

            if self._target is not None:
                img_cx = self.img_w / 2.0
                offset = self._target.center_x - img_cx

                if abs(offset) <= self.center_dz:
                    self.stop_robot()
                    self.get_logger().info(f'人体已对齐 (offset={offset:.1f}px)')
                    self.start_backup()
                    return

                # 摄像头后置：方向反转（人体偏左→机器人左转，偏右→右转）
                norm = offset / (self.img_w / 2.0)
                cmd.angular.z = float(
                    max(-1.0, min(1.0, norm)) * self.align_max_w)

        # ---- BACKUP: back up until target_distance from face (rear camera) ----
        elif self.state == self.STATE_BACKUP:
            # Timeout check
            elapsed = (now - self._backup_start_time).nanoseconds * 1e-9
            if elapsed > self.backup_timeout:
                self.get_logger().warn(
                    f'后退超时 ({self.backup_timeout}s)')
                self.finish()
                return

            if self._target is not None:
                dist = self._target.estimated_distance
                # 后置摄像头：dist 是机器人背面到人脸的距离
                # dist > target → 太远，需要后退靠近人脸
                # dist ≤ target → 已到位

                if dist <= self.target_dist + self.dist_dz:
                    # Already close enough → done
                    self.get_logger().info(
                        f'已到达目标距离 {dist:.2f}m (目标 {self.target_dist:.2f}m)')
                    self.finish()
                    return

                # Too far from face → back up (negative linear.x = rear camera approaching face)
                cmd.linear.x = -abs(self.backup_speed)

                # Keep face centered while backing up (gentle correction, rear cam reversed)
                img_cx = self.img_w / 2.0
                offset = self._target.center_x - img_cx
                if abs(offset) > self.center_dz:
                    norm = offset / (self.img_w / 2.0)
                    cmd.angular.z = float(
                        max(-1.0, min(1.0, norm)) * self.align_max_w * 0.3)
            else:
                # Target lost during backup → wait briefly, then give up
                if self._target_time is not None:
                    lost_dt = (now - self._target_time).nanoseconds * 1e-9
                    if lost_dt > 1.0:
                        self.get_logger().warn('后退时目标丢失超时')
                        self.finish()
                        return

        self.cmd_pub.publish(cmd)

        # ---- 小窗口显示摄像头画面（用 tracker 管线的 /camera/image_raw） ----
        if self._latest_img_msg is not None and self.state in (
                self.STATE_FACE_VERIFY, self.STATE_FACE_ALIGN, self.STATE_BACKUP):
            try:
                frame = self.bridge.imgmsg_to_cv2(self._latest_img_msg, 'bgr8')
                # 画画面中心线
                img_cx = int(self.img_w / 2)
                cv2.line(frame, (img_cx, 0), (img_cx, frame.shape[0]), (0,255,255), 1)
                # 画追踪目标
                if self._target is not None:
                    cx = int(self._target.center_x)
                    cy = int(self._target.center_y)
                    bw2 = int(self._target.bbox_width / 2)
                    bh2 = int(self._target.bbox_height / 2)
                    cv2.rectangle(frame, (cx-bw2, cy-bh2), (cx+bw2, cy+bh2), (0,255,0), 2)
                    cv2.circle(frame, (cx, cy), 4, (0,0,255), -1)
                small = cv2.resize(frame, (320, 240))
                cv2.imshow('onepoint', small)
                cv2.waitKey(1)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    argv = sys.argv[1:]

    if len(argv) < 3:
        print('用法: ros2 run person_tracker onepoint -- <x> <y> <角度(度)>')
        print('例:   ros2 run person_tracker onepoint -- -0.028 -0.35 -22.7')
        rclpy.shutdown()
        return 1

    try:
        target_x = float(argv[0])
        target_y = float(argv[1])
        target_yaw_deg = float(argv[2])
    except ValueError:
        print('错误: x, y, 角度必须是数字')
        rclpy.shutdown()
        return 1

    node = OnePointNode(target_x, target_y, target_yaw_deg)

    if not node.send_nav_goal():
        node.destroy_node()
        rclpy.shutdown()
        return 1

    node.start_wait()

    try:
        while rclpy.ok() and node.state != node.STATE_DONE:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.get_logger().info('用户中断')
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()

    return 0 if node.state == node.STATE_DONE else 1


if __name__ == '__main__':
    sys.exit(main())
