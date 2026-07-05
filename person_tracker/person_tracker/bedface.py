#!/usr/bin/env python3
"""
bedface：导航 → 旋转额外角度(默认80°) → 人体步进对齐 → 后退。

到点后行为树内置 AlignYawService 已自动校准到导航目标朝向，
之后原地旋转 extra_rotate_deg（默认 80°），再开相机对齐人体并后退。
"""

import math
import os
import time
import subprocess
import signal
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import Twist, PoseStamped, Quaternion
from nav_msgs.msg import Odometry as OdometryMsg
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetectionArray
from std_msgs.msg import Bool
from cv_bridge import CvBridge


def euler_to_quat(yaw):
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


class BedfaceNode(Node):

    def __init__(self):
        super().__init__('bedface')

        # ── 导航目标（从 ROS 参数读取）──
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw_deg', 0.0)
        self.target_x = self.get_parameter('target_x').value
        self.target_y = self.get_parameter('target_y').value
        self.target_yaw_deg = self.get_parameter('target_yaw_deg').value
        self.target_yaw = math.radians(self.target_yaw_deg)

        # ── 旋转 ──
        self.declare_parameter('angular_speed', 0.4)
        self.declare_parameter('yaw_tolerance', 0.05)
        self.declare_parameter('wait_before_rotate', 0.1)
        # 到点后先校准到导航目标朝向，再额外旋转的角度（度，有符号：正=左转，负=右转）
        self.declare_parameter('extra_rotate_deg', 180.0)
        self.angular_speed = self.get_parameter('angular_speed').value
        self.yaw_tol = self.get_parameter('yaw_tolerance').value
        self.wait_time = self.get_parameter('wait_before_rotate').value
        self.extra_rotate_deg = self.get_parameter('extra_rotate_deg').value

        # ── 步进式对齐参数（同 align_debug）──
        self.declare_parameter('align_angular_speed', 0.3)
        self.declare_parameter('align_center_deadzone', 60)
        self.declare_parameter('align_rotate_coeff', 0.15)
        self.declare_parameter('align_max_rotate_angle', 25.0)
        self.declare_parameter('align_stable_wait_first', 2.5)
        self.declare_parameter('align_stable_wait_cycle', 2.0)
        self.declare_parameter('align_timeout', 300.0)
        self.align_ang_speed = self.get_parameter('align_angular_speed').value
        self.center_dz = self.get_parameter('align_center_deadzone').value
        self.rotate_coeff = self.get_parameter('align_rotate_coeff').value
        self.rotate_max_angle = math.radians(self.get_parameter('align_max_rotate_angle').value)
        self.stable_first_wait = self.get_parameter('align_stable_wait_first').value
        self.stable_cycle_wait = self.get_parameter('align_stable_wait_cycle').value
        self.align_timeout = self.get_parameter('align_timeout').value

        # ── 后退（纯直线，无微调）──
        self.declare_parameter('backup_linear_speed', 0.14)
        self.declare_parameter('target_distance', 2.0)
        self.declare_parameter('backup_timeout', 20.0)
        self.backup_v = abs(self.get_parameter('backup_linear_speed').value)
        self.target_dist = self.get_parameter('target_distance').value
        self.backup_to = self.get_parameter('backup_timeout').value

        # ── 相机 & 模型 ──
        self.declare_parameter('video_device', '/dev/tracker_cam2')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('rknn_model_path',
            '/home/ztl/ros2_ws/src/person_follow/model/yolov8.rknn')
        self.video_dev = self.get_parameter('video_device').value
        self.img_w = self.get_parameter('image_width').value
        self.img_h = self.get_parameter('image_height').value
        self.rknn_model = self.get_parameter('rknn_model_path').value

        # 可视化开关：无 DISPLAY 环境自动关闭
        self.declare_parameter('show_window', True)
        self.show_window = (
            bool(self.get_parameter('show_window').value)
            and bool(os.environ.get('DISPLAY'))
        )

        # ── 状态 ──
        self._nav_done = False
        self._nav_result = False
        self._nav_sent = False
        self.odom_yaw = 0.0
        self._rotate_target_yaw = 0.0

        # ── 里程计 ──
        self.create_subscription(OdometryMsg, '/odom', self._cb_odom, 10)

        # ── Nav2 action ──
        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # ── 人员检测（纯 confidence 选人，同 align_debug）──
        self._latest_det = None
        self.create_subscription(
            PersonDetectionArray, '/person_detections', self._cb_detections, 10)

        # ── 相机 ──
        self._cap = None
        self._bridge = CvBridge()
        self._image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self._latest_frame = None

        # ── RKNN 子进程 ──
        self._rknn_proc = None
        # ── joy_button 子进程（旋转时发 btn:=3 打开 Y1 Y2）──
        self._joy_proc = None

        # ── 发布 ──
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done_pub = self.create_publisher(Bool, '/achieve_onepoint', 10)

        self.get_logger().info(
            f'Bedface: target=({self.target_x:.3f},{self.target_y:.3f},{self.target_yaw_deg:.1f}°) '
            f'deadzone={self.center_dz}px coeff={self.rotate_coeff} '
            f'backup_v={self.backup_v} target_dist={self.target_dist}')

    # ──── 里程计回调 ────
    def _cb_odom(self, msg: OdometryMsg):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny, cosy)

    # ──── 检测回调（纯 confidence 选人，同 align_debug）────
    def _cb_detections(self, msg: PersonDetectionArray):
        dets = list(msg.detections)
        if dets:
            self._latest_det = max(dets, key=lambda d: d.confidence)
        else:
            self._latest_det = None

    # ──── Nav2 Action ────
    def _send_nav_goal(self):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        q = euler_to_quat(self.target_yaw)
        goal.pose.pose.orientation = q

        self._nav_client.wait_for_server()
        self.get_logger().info(f'发送导航目标: x={self.target_x:.3f}, y={self.target_y:.3f}')
        future = self._nav_client.send_goal_async(goal)
        future.add_done_callback(self._nav_response_cb)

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

    # ──── 工具 ────
    def _angle_diff(self, a, b):
        d = a - b
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        return d

    def _stop(self):
        self.cmd_pub.publish(Twist())

    def _get_person(self):
        """同 align_debug：返回 (center_x, distance) 或 (None, None)。"""
        det = self._latest_det
        if det is None:
            return None, None
        return det.center_x, det.estimated_distance

    # ──── RKNN 子进程 ────
    def _start_rknn(self):
        try:
            self._rknn_proc = subprocess.Popen(
                ['ros2', 'run', 'person_tracker', 'rknn_detector_node'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.get_logger().info(f'RKNN detector started (PID={self._rknn_proc.pid})')
        except Exception as e:
            self.get_logger().error(f'Failed to start RKNN: {e}')

    def _stop_rknn(self):
        if self._rknn_proc is None:
            return
        try:
            self._rknn_proc.send_signal(signal.SIGINT)
            self._rknn_proc.wait(timeout=3)
        except Exception:
            self._rknn_proc.kill()
        self._rknn_proc = None

    # ──── joy_button 子进程（旋转时打开继电器）────
    def _start_joy_open(self):
        """启动 joy_button btn:=3，旋转同时打开 Y1 Y2。"""
        try:
            self._joy_proc = subprocess.Popen(
                ['ros2', 'run', 'joy_evdev', 'joy_button', '--ros-args', '-p', 'btn:=3'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.get_logger().info(f'joy_button btn:=3 启动 (PID={self._joy_proc.pid})')
        except Exception as e:
            self.get_logger().error(f'启动 joy_button 失败: {e}')

    def _stop_joy(self):
        if self._joy_proc is None:
            return
        try:
            self._joy_proc.send_signal(signal.SIGINT)
            self._joy_proc.wait(timeout=3)
        except Exception:
            self._joy_proc.kill()
        self._joy_proc = None

    # ──── 相机 ────
    def _open_camera(self):
        self._cap = cv2.VideoCapture(self.video_dev)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_h)
        if not self._cap.isOpened():
            self.get_logger().error(f'无法打开相机 {self.video_dev}')
            return False
        self.get_logger().info(f'相机已打开: {self.video_dev}')
        for _ in range(5):
            self._cap.read()
        return True

    def _close_camera(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()

    def _read_camera(self):
        if not self._cap or not self._cap.isOpened():
            return
        ret, frame = self._cap.read()
        if not ret:
            return
        self._latest_frame = frame
        try:
            img_msg = self._bridge.cv2_to_imgmsg(frame, 'bgr8')
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = 'camera_link'
            self._image_pub.publish(img_msg)
        except Exception:
            pass

    def _show_frame(self):
        if not self.show_window:
            return
        frame = self._latest_frame
        if frame is None:
            return
        det = self._latest_det
        if det is not None:
            cx, cy = int(det.center_x), int(det.center_y)
            bw, bh = int(det.bbox_width), int(det.bbox_height)
            cv2.rectangle(frame, (cx - bw // 2, cy - bh // 2),
                          (cx + bw // 2, cy + bh // 2), (0, 255, 0), 2)
            cv2.putText(frame, f'dist={det.estimated_distance:.1f}m',
                        (cx - 40, cy - bh // 2 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)
        cv2.line(frame, (self.img_w // 2, 0), (self.img_w // 2, self.img_h),
                 (255, 255, 0), 1)
        cv2.imshow('Bedface', frame)
        cv2.waitKey(1)

    # ──── 阶段1：导航 ────
    def _do_nav(self) -> bool:
        self.get_logger().info('阶段1：导航到目标点')
        self._send_nav_goal()
        while rclpy.ok():
            if self._nav_done:
                break
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self._nav_result:
            self.get_logger().error('导航失败')
            return False
        self.get_logger().info('导航到达目标点')
        return True

    # ──── 阶段2：等待 ────
    def _do_wait(self):
        self.get_logger().info(f'阶段2：等待 {self.wait_time}s')
        t0 = self.get_clock().now()
        while rclpy.ok():
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= self.wait_time:
                break

    # ──── 阶段3b：原地旋转指定角度（相对当前 odom yaw）────
    def _do_rotate_angle(self, angle_deg: float) -> bool:
        angle_rad = math.radians(angle_deg)
        self.get_logger().info(f'阶段3b：原地旋转 {angle_deg:.1f}°')
        self._rotate_target_yaw = self._angle_diff(self.odom_yaw + angle_rad, self.odom_yaw) + self.odom_yaw
        self.get_logger().info(
            f'  起始 yaw={math.degrees(self.odom_yaw):.1f}°, '
            f'目标 yaw={math.degrees(self._rotate_target_yaw):.1f}°')

        # 主旋转：减速阈值大（60°即降到 0.3），减少惯性超调
        if not self._spin_to_target(self._rotate_target_yaw, math.radians(60.0)):
            return False

        # 超调回调：停车稳定后若误差仍超容差，反向短转修正（最多 3 次防振荡）
        for attempt in range(3):
            self._settle()
            diff = self._angle_diff(self._rotate_target_yaw, self.odom_yaw)
            if abs(diff) < self.yaw_tol:
                break
            # 脉冲修正：按 0.6 倍角度发短脉冲（留余量给惯性），最低 0.3 rad/s
            corr_angle = abs(diff) * 0.6
            corr_speed = max(0.3, min(self.angular_speed, abs(diff) * 2.0))
            duration = corr_angle / corr_speed
            direction = 1.0 if diff > 0 else -1.0
            self.get_logger().info(
                f'  脉冲修正 {attempt + 1}/3: 误差={math.degrees(diff):+.2f}°, '
                f'脉冲 {math.degrees(corr_angle):.1f}° @ {corr_speed:.2f}rad/s '
                f'× {duration:.2f}s')
            self._pulse_rotate(duration, direction * corr_speed)
            self._stop()

        self._settle()
        final_diff = math.degrees(self._angle_diff(self._rotate_target_yaw, self.odom_yaw))
        self.get_logger().info(
            f'旋转完成 (目标={math.degrees(self._rotate_target_yaw):.1f}°, '
            f'实际={math.degrees(self.odom_yaw):.1f}°, 误差={final_diff:.2f}°)')
        return True

    def _pulse_rotate(self, duration: float, angular_z: float):
        """发持续 duration 秒的角速度脉冲（不闭环，靠定时停车）。"""
        cmd = Twist()
        cmd.angular.z = float(angular_z)
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < duration:
            self.cmd_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.01)

    def _spin_to_target(self, target_yaw: float, slow_thresh: float) -> bool:
        """闭环旋转到 target_yaw，接近目标按 slow_thresh 减速（最低 0.3）。
        纯里程计闭环，不做卡死检测。"""
        last_log = 0.0
        while rclpy.ok():
            diff = self._angle_diff(target_yaw, self.odom_yaw)
            if abs(diff) < self.yaw_tol:
                break
            if abs(diff) < slow_thresh:
                speed = max(0.3, self.angular_speed * abs(diff) / slow_thresh)
            else:
                speed = self.angular_speed
            cmd = Twist()
            cmd.angular.z = speed if diff > 0 else -speed
            self.cmd_pub.publish(cmd)
            now = time.monotonic()
            if now - last_log > 0.5:
                self.get_logger().info(
                    f'  旋转中: yaw={math.degrees(self.odom_yaw):.1f}°, '
                    f'目标={math.degrees(target_yaw):.1f}°, '
                    f'剩余={math.degrees(diff):.1f}°, speed={speed:.3f}rad/s')
                last_log = now
            rclpy.spin_once(self, timeout_sec=0.02)
        self._stop()
        return True

    def _settle(self):
        """停车并等待惯性消除、角度稳定。"""
        t0 = self.get_clock().now()
        last_yaw = self.odom_yaw
        stable_cnt = 0
        while rclpy.ok():
            self._stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            if (self.get_clock().now() - t0).nanoseconds / 1e9 > 2.0:
                break
            if abs(self.odom_yaw - last_yaw) < 0.005:
                stable_cnt += 1
                if stable_cnt >= 5:
                    break
            else:
                stable_cnt = 0
            last_yaw = self.odom_yaw

    # ──── 阶段4：人体步进对齐（完全同 align_debug）────
    def _align_step_by_step(self) -> bool:
        """步进对齐：等识别稳定 → 看偏差 → 按系数旋转 → 再等稳定 → 重复，直到人在中心"""
        hfov = math.radians(60.0)
        px_per_rad = self.img_w / hfov

        self.get_logger().info(
            f'阶段4：步进对齐 first_wait={self.stable_first_wait}s '
            f'cycle_wait={self.stable_cycle_wait}s '
            f'coeff={self.rotate_coeff} max_angle={math.degrees(self.rotate_max_angle):.1f}° '
            f'deadzone=±{self.center_dz}px')

        t_start = self.get_clock().now()

        # ── 初次等待，让识别稳定 ──
        self.get_logger().info(f'初始等待识别稳定 ({self.stable_first_wait}s)...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= self.stable_first_wait:
                break

        iteration = 0
        while rclpy.ok():
            iteration += 1
            elapsed = (self.get_clock().now() - t_start).nanoseconds / 1e9

            if elapsed > self.align_timeout:
                self._stop()
                self.get_logger().warn(f'对齐超时 ({elapsed:.0f}s, 共 {iteration} 次迭代)')
                return False

            # ── 获取当前偏差 ──
            cx, _ = self._get_person()
            if cx is None:
                self.get_logger().warn(
                    f'[迭代{iteration}] 没检测到人，等 {self.stable_cycle_wait}s 重试...')
                t_wait = self.get_clock().now()
                while rclpy.ok():
                    self._show_frame()
                    rclpy.spin_once(self, timeout_sec=0.1)
                    if (self.get_clock().now() - t_wait).nanoseconds / 1e9 >= self.stable_cycle_wait:
                        break
                continue

            offset = cx - self.img_w / 2.0
            self.get_logger().info(
                f'[迭代{iteration}] 偏移: {offset:.1f}px (容忍 ±{self.center_dz}px)')

            # ── 在容忍范围内 → 对齐完成 ──
            if abs(offset) <= self.center_dz:
                self.get_logger().info(f'已对齐！偏差 {offset:.1f}px 在容忍范围内')
                return True

            # ── 计算旋转角度 ──
            target_angle = self.rotate_coeff * abs(offset) / px_per_rad
            if target_angle > self.rotate_max_angle:
                target_angle = self.rotate_max_angle
            if target_angle < 0.01:
                continue

            direction = -1.0 if offset > 0 else 1.0
            duration = target_angle / self.align_ang_speed

            self.get_logger().info(
                f'旋转 {math.degrees(target_angle):.1f}° '
                f'(速度={self.align_ang_speed}rad/s, 耗时 {duration:.1f}s)')

            # ── 执行旋转 ──
            cmd = Twist()
            cmd.angular.z = self.align_ang_speed * direction
            t_rot = self.get_clock().now()
            while rclpy.ok():
                if (self.get_clock().now() - t_rot).nanoseconds / 1e9 >= duration:
                    break
                self.cmd_pub.publish(cmd)
                self._show_frame()
                rclpy.spin_once(self, timeout_sec=0.02)
            self._stop()

            # ── 等待识别稳定 ──
            t_wait = self.get_clock().now()
            while rclpy.ok():
                self._show_frame()
                rclpy.spin_once(self, timeout_sec=0.1)
                if (self.get_clock().now() - t_wait).nanoseconds / 1e9 >= self.stable_cycle_wait:
                    break

        return False

    # ──── 阶段5：后退（纯直线，无微调）────
    def _backup(self) -> bool:
        self.get_logger().info(f'阶段5：后退到 {self.target_dist:.1f}m（纯直线）')
        t0 = self.get_clock().now()
        while rclpy.ok():
            cx, dist = self._get_person()
            if cx is None:
                self.get_logger().info('人丢失...', throttle_duration_sec=2.0)
                self._stop()
                self._show_frame()
                rclpy.spin_once(self, timeout_sec=0.1)
                continue

            self.get_logger().info(
                f'距离: {dist:.2f}m (目标 {self.target_dist:.1f}m)',
                throttle_duration_sec=1.0)
            if dist <= self.target_dist:
                self._stop()
                self.get_logger().info(f'到达 {dist:.2f}m')
                return True
            if (self.get_clock().now() - t0).nanoseconds / 1e9 > self.backup_to:
                self._stop()
                return False

            # 纯直线后退，无角度微调
            cmd = Twist()
            cmd.linear.x = -self.backup_v
            self.cmd_pub.publish(cmd)
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.02)

    # ──── 主流程 ────
    def run(self):
        # 1. 导航（不开相机，避免与 Nav2 的 /cmd_vel 控制冲突）
        if not self._do_nav():
            self._finish()
            return

        # 2. 等待
        self._do_wait()

        # 3. 旋转额外角度（默认 180°）（到点朝向已由行为树 AlignYawService 校准）
        #    旋转前先启动 joy_button btn:=3 打开 Y1 Y2，等继电器打开后再转
        self._start_joy_open()
        self.get_logger().info('等待继电器打开 (3s)...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= 3.0:
                break
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self._do_rotate_angle(self.extra_rotate_deg):
            self._stop_joy()
            self._finish()
            return
        self._stop_joy()

        # 4. 180° 旋转完成后才打开相机 + 启动 RKNN，
        #    确保相机初始化与对齐速度控制不会影响导航/旋转控制
        if not self._open_camera():
            self._finish()
            return
        self._start_rknn()
        self._cam_timer = self.create_timer(1.0 / 30.0, self._read_camera)
        self.get_logger().info('等待 RKNN 启动 (5s)...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= 5.0:
                break
            rclpy.spin_once(self, timeout_sec=0.1)

        # 5. 人体步进对齐
        ok = self._align_step_by_step()
        if not ok:
            self.get_logger().warn('对齐未稳定，仍然后退')

        # 6. 后退
        self._backup()

        # 7. 收尾
        self._finish()

    def _finish(self):
        self._stop_rknn()
        self._stop_joy()
        self._close_camera()
        self._stop()
        if self.show_window:
            cv2.destroyAllWindows()
        self.done_pub.publish(Bool(data=True))
        self.get_logger().info('任务完成')


def main(args=None):
    rclpy.init(args=args)
    node = BedfaceNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_rknn()
        node._stop_joy()
        node._close_camera()
        node._stop()
        if node.show_window:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
