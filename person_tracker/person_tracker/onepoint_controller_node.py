#!/usr/bin/env python3
"""
onepoint2：Nav2 → 180°旋转 → RKNN 检测人体 → 对齐 → 后退到 0.8m。
用 subprocess 自动启动 rknn_detector_node，准确率高得多。

用法：
  ros2 run person_tracker onepoint2 -- <x> <y> <角度度>
  例: ros2 run person_tracker onepoint2 -- 2.814 1.1 114.6
"""
import math
import sys
import subprocess
import signal
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import Twist, PoseStamped, Quaternion
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetectionArray
from cv_bridge import CvBridge


def euler_to_quat(yaw):
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def angle_diff(a, b):
    d = a - b
    while d > math.pi: d -= 2 * math.pi
    while d < -math.pi: d += 2 * math.pi
    return d


class Onepoint2Node(Node):

    def __init__(self, target_x, target_y, target_yaw_deg):
        super().__init__('onepoint2')
        self.target_x = target_x
        self.target_y = target_y
        self.target_yaw = math.radians(target_yaw_deg)

        # ── 参数 ──
        # 旋转（里程计）PID
        self.declare_parameter('rotate_angular_vel_min', 0.3)
        self.declare_parameter('rotate_angular_vel_max', 0.5)
        self.declare_parameter('rotate_kp', 2.0)
        self.declare_parameter('rotate_ki', 0.0)
        self.declare_parameter('rotate_kd', 0.5)
        # 视觉步进对齐
        self.declare_parameter('align_angular_speed', 0.5)       # 旋转角速度 rad/s
        self.declare_parameter('align_center_deadzone', 80)      # 容忍区间 px
        self.declare_parameter('align_rotate_coeff', 1.0)        # 旋转系数（px→角度，越大转得越多）
        self.declare_parameter('align_max_rotate_angle', 45.0)   # 单次最大旋转角度 deg
        self.declare_parameter('align_stable_wait_first', 5.0)   # 首次稳定等待 s
        self.declare_parameter('align_stable_wait_cycle', 3.0)   # 每轮稳定等待 s
        self.declare_parameter('align_timeout', 300.0)           # 总超时 s
        # 通用
        self.declare_parameter('yaw_tolerance', 0.05)
        self.declare_parameter('wait_after_nav', 5.0)
        self.declare_parameter('backup_linear_speed', 0.3)
        self.declare_parameter('target_distance', 2.0)
        self.declare_parameter('backup_timeout', 20.0)
        self.declare_parameter('video_device', '/dev/tracker_cam2')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('rknn_model_path',
            '/home/ztl/ros2_ws/src/person_follow/model/yolov8.rknn')

        # 旋转参数
        self.rot_min_w = self.get_parameter('rotate_angular_vel_min').value
        self.rot_max_w = self.get_parameter('rotate_angular_vel_max').value
        self.rot_kp = self.get_parameter('rotate_kp').value
        self.rot_ki = self.get_parameter('rotate_ki').value
        self.rot_kd = self.get_parameter('rotate_kd').value
        # 对齐参数
        self.align_ang_speed = self.get_parameter('align_angular_speed').value
        self.center_dz = self.get_parameter('align_center_deadzone').value
        self.rotate_coeff = self.get_parameter('align_rotate_coeff').value
        self.rotate_max_angle = math.radians(self.get_parameter('align_max_rotate_angle').value)
        self.stable_first_wait = self.get_parameter('align_stable_wait_first').value
        self.stable_cycle_wait = self.get_parameter('align_stable_wait_cycle').value
        self.align_timeout = self.get_parameter('align_timeout').value
        # 通用
        self.yaw_tol = abs(self.get_parameter('yaw_tolerance').value)
        self.wait_after = self.get_parameter('wait_after_nav').value
        self.backup_v = abs(self.get_parameter('backup_linear_speed').value)
        self.target_dist = self.get_parameter('target_distance').value
        self.backup_to = self.get_parameter('backup_timeout').value
        self.video_dev = self.get_parameter('video_device').value
        self.img_w = self.get_parameter('image_width').value
        self.img_h = self.get_parameter('image_height').value
        self.rknn_model = self.get_parameter('rknn_model_path').value

        # ── 里程计 ──
        self.odom_yaw = 0.0
        self.create_subscription(Odometry, '/odom', self._cb_odom, 10)

        # ── 人体检测（RKNN） ──
        self._latest_det = None  # 最新检测到的人（取最大置信度的人）
        self.create_subscription(
            PersonDetectionArray, '/person_detections', self._cb_detections, 10)

        # ── 相机 ──
        self._cap = None
        self._bridge = CvBridge()
        self._image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self._latest_frame = None

        # ── 发布 ──
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done_pub = self.create_publisher(Bool, '/achieve_onepoint', 10)

        # ── 导航 ──
        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # ── RKNN 子进程 ──
        self._rknn_proc = None

        self.get_logger().info(
            f'Onepoint2: target=({target_x},{target_y},{target_yaw_deg}°) '
            f'rot_w=[{self.rot_min_w},{self.rot_max_w}] rot_PID=({self.rot_kp},{self.rot_ki},{self.rot_kd}) '
            f'align(步进): deadzone={self.center_dz}px coeff={self.rotate_coeff} '
            f'max_angle={math.degrees(self.rotate_max_angle):.0f}° ang_speed={self.align_ang_speed}rad/s '
            f'backup_v={self.backup_v}')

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
        except:
            self._rknn_proc.kill()
        self._rknn_proc = None

    # ──── 回调 ────
    def _cb_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny, cosy)

    def _cb_detections(self, msg: PersonDetectionArray):
        dets = list(msg.detections)
        if dets:
            self._latest_det = max(dets, key=lambda d: d.confidence)
        else:
            self._latest_det = None

    # ──── 相机 ────
    def _open_camera(self):
        self._cap = cv2.VideoCapture(self.video_dev)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_h)
        if not self._cap.isOpened():
            self.get_logger().error(f'无法打开相机 {self.video_dev}')
            return False
        self.get_logger().info(f'相机已打开: {self.video_dev}')
        # 跳几帧让相机稳定
        for _ in range(5):
            self._cap.read()
        return True

    def _close_camera(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()

    def _read_camera(self):
        """读一帧，发布到 /camera/image_raw，保存供显示。"""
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
        except:
            pass

    # ──── 人体检测结果获取 ────
    def _get_person(self):
        """返回检测到的人 (center_x, estimated_distance) 或 (None, None)"""
        det = self._latest_det
        if det is None:
            return None, None
        return det.center_x, det.estimated_distance

    def _show_frame(self):
        """显示画面（如果有）"""
        frame = self._latest_frame
        if frame is None:
            return
        det = self._latest_det
        if det is not None:
            cx, cy = int(det.center_x), int(det.center_y)
            bw, bh = int(det.bbox_width), int(det.bbox_height)
            cv2.rectangle(frame, (cx - bw//2, cy - bh//2),
                          (cx + bw//2, cy + bh//2), (0, 255, 0), 2)
            cv2.putText(frame, f'dist={det.estimated_distance:.1f}m',
                        (cx - 40, cy - bh//2 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)
        # 画面中线
        cv2.line(frame, (self.img_w//2, 0), (self.img_w//2, self.img_h),
                 (255, 255, 0), 1)
        cv2.imshow('Onepoint2', frame)
        cv2.waitKey(1)

    # ──── 导航 ────
    def _do_nav(self):
        self.get_logger().info(f'导航: ({self.target_x:.3f}, {self.target_y:.3f})')
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        goal.pose.pose.orientation = euler_to_quat(self.target_yaw)

        if not self._nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Nav2 不可用')
            return False
        future = self._nav_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        gh = future.result()
        if not gh or not gh.accepted:
            self.get_logger().error('导航被拒')
            return False
        self.get_logger().info('导航中...')
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf)
        ok = rf.result().status == 4
        self.get_logger().info(f'导航{"成功" if ok else "失败"}')
        return ok

    # ──── 旋转（PID, 角速度 [rot_min_w, rot_max_w]）───
    def _rotate_by(self, delta_rad, timeout=30.0):
        target = self.odom_yaw + delta_rad
        t0 = self.get_clock().now()
        prev_error = 0.0
        integral = 0.0
        last_t = self.get_clock().now()
        self.get_logger().info(f'旋转 {math.degrees(delta_rad):.0f}° (PID)...')
        while rclpy.ok():
            now = self.get_clock().now()
            dt = (now - last_t).nanoseconds / 1e9
            if dt <= 0.001: dt = 0.02
            last_t = now

            error = angle_diff(target, self.odom_yaw)
            if abs(error) < self.yaw_tol:
                self._stop()
                self.get_logger().info(f'旋转完成 (剩余误差 {math.degrees(error):.2f}°)')
                return True
            if (self.get_clock().now() - t0).nanoseconds / 1e9 > timeout:
                self._stop()
                return False

            # PID
            integral += error * dt
            integral = max(-1.0, min(1.0, integral))
            derivative = (error - prev_error) / dt
            pid_out = self.rot_kp * error + self.rot_ki * integral + self.rot_kd * derivative
            prev_error = error

            # 映射到 [rot_min_w, rot_max_w]
            speed = self.rot_min_w + abs(pid_out) * (self.rot_max_w - self.rot_min_w)
            speed = max(self.rot_min_w, min(self.rot_max_w, speed))

            cmd = Twist()
            cmd.angular.z = speed if error > 0 else -speed
            self.cmd_pub.publish(cmd)
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.02)

    # ──── 人体对齐（步进式：稳定→检测→旋转→重复）───
    def _align_step_by_step(self):
        """步进对齐：等识别稳定 → 看偏差 → 按系数旋转 → 再等稳定 → 重复，直到人在中心"""
        hfov = math.radians(60.0)
        px_per_rad = self.img_w / hfov

        self.get_logger().info(
            f'步进对齐: first_wait={self.stable_first_wait}s '
            f'cycle_wait={self.stable_cycle_wait}s '
            f'coeff={self.rotate_coeff} max_angle={math.degrees(self.rotate_max_angle):.1f}° '
            f'deadzone=±{self.center_dz}px')

        t_start = self.get_clock().now()

        # ── 初次等待 5s，让识别稳定 ──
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

            # ── 超时保护 ──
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
                self.get_logger().info(f'✓ 已对齐！偏差 {offset:.1f}px 在容忍范围内')
                return True

            # ── 计算旋转角度：angle = coeff × |offset| / (px/rad) ──
            target_angle = self.rotate_coeff * abs(offset) / px_per_rad

            # 限制单次最大旋转角度
            if target_angle > self.rotate_max_angle:
                self.get_logger().info(
                    f'旋转角度 {math.degrees(target_angle):.1f}° → 限制为 '
                    f'{math.degrees(self.rotate_max_angle):.1f}°')
                target_angle = self.rotate_max_angle

            if target_angle < 0.01:  # 太小不值得转
                self.get_logger().info('偏差极小，跳过旋转')
                continue

            # 方向：偏差 > 0（人在右边）→ 机器人右转（angular.z 为负）
            #        偏差 < 0（人在左边）→ 机器人左转（angular.z 为正）
            direction = -1.0 if offset > 0 else 1.0
            duration = target_angle / self.align_ang_speed

            self.get_logger().info(
                f'旋转 {math.degrees(target_angle):.1f}° '
                f'(系数={self.rotate_coeff}, 速度={self.align_ang_speed}rad/s, '
                f'耗时 {duration:.1f}s)')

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
            self.get_logger().info('旋转完成')

            # ── 等待 3s 识别稳定 ──
            self.get_logger().info(f'等待识别稳定 ({self.stable_cycle_wait}s)...')
            t_wait = self.get_clock().now()
            while rclpy.ok():
                self._show_frame()
                rclpy.spin_once(self, timeout_sec=0.1)
                if (self.get_clock().now() - t_wait).nanoseconds / 1e9 >= self.stable_cycle_wait:
                    break

        return False

    # ──── 后退 ────
    def _backup(self, timeout=None):
        if timeout is None: timeout = self.backup_to
        self.get_logger().info(f'后退到 {self.target_dist:.1f}m')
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
            if (self.get_clock().now() - t0).nanoseconds / 1e9 > timeout:
                self._stop()
                return False

            cmd = Twist()
            cmd.linear.x = -self.backup_v
            offset = cx - self.img_w / 2.0
            if abs(offset) > self.center_dz:
                norm = offset / (self.img_w / 2.0)
                # 后置摄像头：反转
                cmd.angular.z = float(
                    max(-1.0, min(1.0, norm)) * self.align_ang_speed * 0.6 * (-1 if offset > 0 else 1))
            self.cmd_pub.publish(cmd)
            self._show_frame()
            rclpy.spin_once(self, timeout_sec=0.02)

    def _stop(self):
        self.cmd_pub.publish(Twist())

    # ──── 主流程 ────
    def run(self):
        # 1. 导航
        if not self._do_nav():
            self.get_logger().error('导航失败'); return

        # 2. 等待
        self.get_logger().info(f'等待 {self.wait_after}s ...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= self.wait_after:
                break
            rclpy.spin_once(self, timeout_sec=0.1)

        # 3. 旋转 180°
        if not self._rotate_by(math.pi):
            self.get_logger().error('旋转失败'); return

        # 4. 开相机 + 启动 RKNN + 人体对齐
        if not self._open_camera():
            return
        self._start_rknn()
        # 以 30Hz 采集并发布相机帧（给 RKNN 用）
        self._cam_timer = self.create_timer(1.0/30.0, self._read_camera)
        self.get_logger().info('等待 RKNN 启动 (5s)...')
        t0 = self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= 5.0:
                break
            rclpy.spin_once(self, timeout_sec=0.1)

        # 5. 步进对齐
        ok = self._align_step_by_step()
        if not ok:
            self.get_logger().warn('对齐未稳定，仍然后退')

        # 6. 后退直到距离人体 0.8m
        self._backup()

        # 7. 收尾
        self._stop_rknn()
        self._close_camera()
        self._stop()
        cv2.destroyAllWindows()
        self.done_pub.publish(Bool(data=True))
        self.get_logger().info('任务完成')


def main(args=None):
    argv = sys.argv
    pos_args = [a for a in argv if not a.startswith('--ros') and a != '--']
    pos_args = pos_args[1:] if len(pos_args) > 1 else pos_args
    if len(pos_args) < 3:
        print('Usage: ros2 run person_tracker onepoint2 -- <x> <y> <角度度>')
        return
    tx, ty, tdeg = float(pos_args[0]), float(pos_args[1]), float(pos_args[2])
    rclpy.init(args=args)
    node = Onepoint2Node(tx, ty, tdeg)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_rknn()
        node._close_camera()
        node._stop()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
