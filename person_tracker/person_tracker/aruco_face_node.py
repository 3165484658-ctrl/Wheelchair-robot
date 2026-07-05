#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导航到点 → 旋转180° → ArUco 步进对准 + 后退。

流程：
  0. NAV     — 导航到目标点（行为树内置 AlignYawService 到点后自动校准朝向）
  1. WAIT    — 等待稳定
  2. ROTATE  — 原地旋转 180°（带超调回调）
  3. SEARCH  — 搜索 ArUco 码
  4. ALIGN   — 步进式像素对齐
  5. BACKUP  — 开环后退
  6. CORRECT — 后退中纠角
  7. 距离 ≤ target_dist → 停车退出

用法：
  ros2 run person_tracker aruco_face --ros-args -p target_x:=1.0 -p target_y:=2.0 -p target_yaw_deg:=90.0
"""

import math
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, Quaternion, Twist
from nav_msgs.msg import Odometry as OdometryMsg
from nav2_msgs.action import NavigateToPose
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool

ARUCO_DICT = cv2.aruco.DICT_6X6_250
MARKER_SIZE = 0.05
MARKER_ID = 0
R_CAM2ROBOT = np.array([
    [0, 0, 1],
    [-1, 0, 0],
    [0, -1, 0],
], dtype=np.float64)
MARKER_FIX_ROLL = 0.0
MARKER_FIX_PITCH = 90.0
MARKER_FIX_YAW = -90.0
CAMERA_MATRIX = np.array([
    [511.123508, 0.0, 352.635027],
    [0.0, 513.018152, 233.036335],
    [0.0, 0.0, 1.0],
], dtype=np.float32)
DIST_COEFFS = np.array(
    [0.132723, -0.174722, 0.003834, 0.002494, 0.0], dtype=np.float32)

STATE_NAV = 'NAV'
STATE_WAIT = 'WAIT'
STATE_ROTATE = 'ROTATE'
STATE_SEARCH = 'SEARCH'
STATE_ALIGN = 'ALIGN'
STATE_BACKUP = 'BACKUP'
STATE_CORRECT = 'CORRECT'
STATE_DONE = 'DONE'


def euler_to_quat(yaw):
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def transform_cam_to_robot(tvec_cam, r_cam):
    t_robot = R_CAM2ROBOT @ tvec_cam.flatten()
    r_robot = R_CAM2ROBOT @ r_cam
    roll = math.radians(MARKER_FIX_ROLL)
    pitch = math.radians(MARKER_FIX_PITCH)
    yaw = math.radians(MARKER_FIX_YAW)
    rx = np.array([
        [1, 0, 0],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll), math.cos(roll)],
    ])
    ry = np.array([
        [math.cos(pitch), 0, math.sin(pitch)],
        [0, 1, 0],
        [-math.sin(pitch), 0, math.cos(pitch)],
    ])
    rz = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1],
    ])
    return t_robot, rz @ ry @ rx @ r_robot


def create_detector():
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 23
    p.adaptiveThreshConstant = 7
    p.minMarkerPerimeterRate = 0.03
    p.polygonalApproxAccuracyRate = 0.03
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


class ArucoFaceNode(Node):
    def __init__(self):
        super().__init__('aruco_face')

        # ── 导航目标 ──
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw_deg', 0.0)
        # ── 180° 旋转 ──
        self.declare_parameter('angular_speed', 0.4)
        self.declare_parameter('yaw_tolerance', 0.05)
        self.declare_parameter('wait_before_rotate', 0.01)
        # 到点后先校准到导航目标朝向，再额外旋转的角度（度，有符号）
        self.declare_parameter('extra_rotate_deg', 180.0)
        self.declare_parameter('enable_rotate', False)  # 旋转开关

        self.declare_parameter('video_device', '/dev/tracker_cam2')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('marker_id', MARKER_ID)
        self.declare_parameter('marker_size', MARKER_SIZE)
        self.declare_parameter('target_distance', 0.3)
        # 步进式像素对齐参数（同 align_debug）
        self.declare_parameter('align_angular_speed', 0.3)       # 旋转角速度 rad/s
        self.declare_parameter('align_center_deadzone', 60)      # 像素死区
        self.declare_parameter('align_rotate_coeff', 0.7)         # px→角度系数（越大转得越多）
        self.declare_parameter('align_max_rotate_angle', 25.0)   # 单次最大旋转角度 deg
        # 距离 < close_dist 时用 close_coeff（更低，防近距离超调）
        self.declare_parameter('align_close_dist', 0.8)          # 近距离阈值 m
        self.declare_parameter('align_close_rotate_coeff', 0.4) # 近距离旋转系数
        self.declare_parameter('align_stable_wait_first', 1.0)   # 首次稳定等待 s
        self.declare_parameter('align_stable_wait_cycle', 1.0)   # 每轮稳定等待 s
        self.declare_parameter('align_stable_count', 2)          # 连续在死区内多少帧算对齐
        self.declare_parameter('align_timeout', 60.0)
        # 后退
        self.declare_parameter('backup_linear_speed', 0.14)
        # CORRECT 纠角（后退中偏出死区时用步进式纠角）
        self.declare_parameter('correct_stable_count', 2)
        self.declare_parameter('correct_timeout', 5.0)
        # 通用
        self.declare_parameter('timeout', 400.0)
        self.declare_parameter('lost_timeout', 3.0)
        # 后退中丢失码的超时（s），超过即停止
        self.declare_parameter('backup_lost_timeout', 5.0)
        # 搜索 ArUco 码：等 search_wait 秒找不到 → 左转 → 再等 → 右转 → 循环
        self.declare_parameter('search_wait', 10.0)              # 每次等待识别时长 s
        self.declare_parameter('search_rotate_speed', 0.3)       # 搜索旋转角速度 rad/s
        self.declare_parameter('search_left_duration', 0.5)      # 向左转时长 s
        self.declare_parameter('search_right_duration', 1.5)     # 向右转时长 s
        self.declare_parameter('cmd_rate', 20.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('publish_pose', True)

        # 导航/旋转参数
        self.target_x = self.get_parameter('target_x').value
        self.target_y = self.get_parameter('target_y').value
        self.target_yaw_deg = self.get_parameter('target_yaw_deg').value
        self.target_yaw = math.radians(self.target_yaw_deg)
        self.angular_speed = self.get_parameter('angular_speed').value
        self.yaw_tol = self.get_parameter('yaw_tolerance').value
        self.wait_time = self.get_parameter('wait_before_rotate').value
        self.extra_rotate_deg = self.get_parameter('extra_rotate_deg').value
        self.enable_rotate = self.get_parameter('enable_rotate').value

        self.video_dev = self.get_parameter('video_device').value
        self.img_w = int(self.get_parameter('image_width').value)
        self.img_h = int(self.get_parameter('image_height').value)
        self.marker_id = int(self.get_parameter('marker_id').value)
        self.marker_size = float(self.get_parameter('marker_size').value)
        self.target_dist = float(self.get_parameter('target_distance').value)
        # 对齐
        self.align_ang_speed = self.get_parameter('align_angular_speed').value
        self.center_dz = self.get_parameter('align_center_deadzone').value
        self.rotate_coeff = self.get_parameter('align_rotate_coeff').value
        self.rotate_max_angle = math.radians(self.get_parameter('align_max_rotate_angle').value)
        self.close_dist = float(self.get_parameter('align_close_dist').value)
        self.close_rotate_coeff = float(self.get_parameter('align_close_rotate_coeff').value)
        self.stable_first_wait = self.get_parameter('align_stable_wait_first').value
        self.stable_cycle_wait = self.get_parameter('align_stable_wait_cycle').value
        self.align_stable = int(self.get_parameter('align_stable_count').value)
        self.align_timeout = float(self.get_parameter('align_timeout').value)
        # 后退
        self.backup_v = abs(float(self.get_parameter('backup_linear_speed').value))
        # 纠角
        self.correct_stable = int(self.get_parameter('correct_stable_count').value)
        self.correct_timeout = float(self.get_parameter('correct_timeout').value)
        # 通用
        self.timeout = float(self.get_parameter('timeout').value)
        self.lost_timeout = float(self.get_parameter('lost_timeout').value)
        self.backup_lost_to = float(self.get_parameter('backup_lost_timeout').value)
        self.search_wait = float(self.get_parameter('search_wait').value)
        self.search_rot_speed = float(self.get_parameter('search_rotate_speed').value)
        self.search_left_dur = float(self.get_parameter('search_left_duration').value)
        self.search_right_dur = float(self.get_parameter('search_right_duration').value)
        cmd_rate = float(self.get_parameter('cmd_rate').value)
        self.show_window = (
            bool(self.get_parameter('show_window').value)
            and bool(os.environ.get('DISPLAY'))
        )
        self.publish_pose = bool(self.get_parameter('publish_pose').value)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done_pub = self.create_publisher(Bool, '/achieve_onepoint', 10)
        if self.publish_pose:
            self.pose_pub = self.create_publisher(PoseStamped, '/aruco_marker_pose', 10)

        # 里程计（180° 旋转用）
        self.odom_yaw = 0.0
        self.create_subscription(OdometryMsg, '/odom', self._cb_odom, 10)

        # Nav2 action
        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._nav_done = False
        self._nav_result = False

        half = self.marker_size / 2.0
        self.obj_pts = np.array([
            [-half, half, 0], [half, half, 0],
            [half, -half, 0], [-half, -half, 0],
        ], dtype=np.float32)
        self.detector = create_detector()
        self.cap = None

        # 状态
        self.state = STATE_NAV
        self._rotate_target_yaw = 0.0
        self.marker_center_x = None    # 检测框中心 x 像素（对齐用）
        self.dist = None               # PnP 距离（后退用）
        self.marker_seen = False
        self.align_stable_cnt = 0
        self.lost_since = None
        self.last_cmd = Twist()
        self.running = False
        self.t_start = time.monotonic()
        self.last_log = 0.0
        # 步进对齐子状态
        self._align_iter = 0

        period = 1.0 / cmd_rate if cmd_rate > 0 else 0.05
        self.cmd_timer = self.create_timer(period, self._cmd_timer_cb)

        self.get_logger().info(
            f'ArUco 步进对准后退: cam={self.video_dev}, id={self.marker_id}, '
            f'目标距={self.target_dist}m, 像素死区=±{self.center_dz}px, '
            f'coeff={self.rotate_coeff} max_angle={math.degrees(self.rotate_max_angle):.0f}°, '
            f'ang_speed={self.align_ang_speed}rad/s, '
            f'first_wait={self.stable_first_wait}s cycle_wait={self.stable_cycle_wait}s, '
            f'backup={self.backup_v}m/s'
        )

    # ──── 里程计回调 ────
    def _cb_odom(self, msg: OdometryMsg):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny, cosy)

    # ──── Nav2 Action ────
    def _send_nav_goal(self):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        goal.pose.pose.orientation = euler_to_quat(self.target_yaw)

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

    # ──── 导航阶段 ────
    def _do_nav(self) -> bool:
        self.state = STATE_NAV
        self.get_logger().info('阶段0：导航到目标点')
        self._send_nav_goal()
        while rclpy.ok():
            if self._nav_done:
                break
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self._nav_result:
            self.get_logger().error('导航失败')
            return False
        self.get_logger().info('导航到达目标点')
        return True

    # ──── 等待阶段 ────
    def _do_wait(self):
        self.state = STATE_WAIT
        self.get_logger().info(f'阶段1：等待 {self.wait_time}s')
        t0 = self.get_clock().now()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.get_clock().now() - t0).nanoseconds / 1e9 >= self.wait_time:
                break

    # ──── 阶段3b：原地旋转指定角度（相对当前 odom yaw）────
    def _do_rotate_angle(self, angle_deg: float) -> bool:
        self.state = STATE_ROTATE
        angle_rad = math.radians(angle_deg)
        self.get_logger().info(f'阶段2b：原地旋转 {angle_deg:.1f}°')
        self._rotate_target_yaw = self._angle_diff(self.odom_yaw + angle_rad, self.odom_yaw) + self.odom_yaw
        self.get_logger().info(
            f'  起始 yaw={math.degrees(self.odom_yaw):.1f}°, '
            f'目标 yaw={math.degrees(self._rotate_target_yaw):.1f}°')

        # 主旋转：减速阈值大（60°即降到 0.3），减少惯性超调
        if not self._spin_to_target(self._rotate_target_yaw, math.radians(60.0)):
            return False

        # 超调回调：小角度误差用脉冲式修正（算时间发短脉冲），避免连续闭环过冲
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
            self.cmd_pub.publish(Twist())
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

    def _open_camera(self):
        self.cap = cv2.VideoCapture(self.video_dev)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_h)
        if not self.cap.isOpened():
            self.get_logger().error(f'无法打开相机 {self.video_dev}')
            return False
        for _ in range(10):
            self.cap.read()
        return True

    def _close_camera(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()

    def _stop(self):
        for _ in range(15):
            self.cmd_pub.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.02)

    # ──── ArUco 检测：返回 (det_info, corners, ids) ────
    # det_info = {'center_x': px, 'dist': m, 'tvec':, 'rmat':} 或 None
    def _detect(self, frame):
        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is None:
            return None, corners, ids
        for corner, mid_raw in zip(corners, ids):
            if int(mid_raw[0]) != self.marker_id:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                self.obj_pts, corner, CAMERA_MATRIX, DIST_COEFFS,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            tvec_cam = tvec.flatten()
            r_cam, _ = cv2.Rodrigues(rvec)
            t_robot, r_mat = transform_cam_to_robot(tvec_cam, r_cam)
            # 检测框中心像素（对齐用）
            c = corner.reshape(-1, 2)
            cx_px = float((c[:, 0].min() + c[:, 0].max()) / 2.0)
            dist_m = float(math.sqrt(t_robot[0] ** 2 + t_robot[1] ** 2))
            return {'center_x': cx_px, 'dist': dist_m,
                    'tvec': t_robot, 'rmat': r_mat}, corners, ids
        return None, corners, ids

    def _update_obs(self, det):
        if det is None:
            self.marker_seen = False
            return
        self.marker_center_x = det['center_x']
        self.dist = det['dist']
        self.marker_seen = True
        self.lost_since = None

        if self.publish_pose:
            q = Rotation.from_matrix(det['rmat']).as_quat()
            ps = PoseStamped()
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.header.frame_id = 'camera_link'
            ps.pose.position.x = float(det['tvec'][0])
            ps.pose.position.y = float(det['tvec'][1])
            ps.pose.position.z = float(det['tvec'][2])
            ps.pose.orientation.x, ps.pose.orientation.y = q[0], q[1]
            ps.pose.orientation.z, ps.pose.orientation.w = q[2], q[3]
            self.pose_pub.publish(ps)

    def _in_deadzone(self) -> bool:
        """框中心在像素死区内。"""
        if self.marker_center_x is None or not self.marker_seen:
            return False
        return abs(self.marker_center_x - self.img_w / 2.0) <= self.center_dz

    def _pixel_offset(self) -> float:
        if self.marker_center_x is None:
            return 0.0
        return self.marker_center_x - self.img_w / 2.0

    # ──── 步进式对齐（阻塞循环，同 align_debug）────

    def _wait_stable(self, seconds: float):
        """阻塞等待识别稳定，期间 spin + 显示。"""
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < seconds:
            ret, frame = self.cap.read()
            if ret:
                det, corners, ids = self._detect(frame)
                self._update_obs(det)
                self._show(frame, corners, ids)
            rclpy.spin_once(self, timeout_sec=0.02)

    def _rotate_for(self, duration: float, angular_z: float):
        """阻塞旋转 duration 秒，高频发 cmd，保证转到位。"""
        t0 = time.monotonic()
        cmd = Twist()
        cmd.angular.z = angular_z
        while rclpy.ok() and time.monotonic() - t0 < duration:
            self.cmd_pub.publish(cmd)
            ret, frame = self.cap.read()
            if ret:
                det, corners, ids = self._detect(frame)
                self._update_obs(det)
                self._show(frame, corners, ids)
            rclpy.spin_once(self, timeout_sec=0.02)
        self.cmd_pub.publish(Twist())  # 旋转结束立刻停车

    def _do_search(self) -> bool:
        """SEARCH 阻塞循环：等 search_wait 秒找码 → 找不到向左转 → 再等 → 找不到向右转 → 循环。

        识别到码返回 True，总超时返回 False。
        """
        # 搜索动作序列：左转0.5s, 右转1.5s, 循环
        search_actions = [(1.0, self.search_left_dur), (-1.0, self.search_right_dur)]
        action_idx = 0
        t_start = time.monotonic()

        while rclpy.ok():
            # 总超时
            if time.monotonic() - t_start > self.timeout:
                self.get_logger().warn('搜索总超时，未找到码')
                return False

            # 等待 search_wait 秒看能否识别到码
            self.get_logger().info(f'搜索：等待 {self.search_wait}s 识别码...')
            t0 = time.monotonic()
            while rclpy.ok() and time.monotonic() - t0 < self.search_wait:
                if self.marker_seen:
                    self.get_logger().info('搜索中识别到码')
                    return True
                ret, frame = self.cap.read()
                if ret:
                    det, corners, ids = self._detect(frame)
                    self._update_obs(det)
                    self._show(frame, corners, ids)
                rclpy.spin_once(self, timeout_sec=0.02)

            # 识别不到，执行旋转搜索
            direction, duration = search_actions[action_idx % len(search_actions)]
            action_idx += 1
            dir_name = '左' if direction > 0 else '右'
            self.get_logger().info(
                f'搜索：{self.search_wait}s 未找到码，向{dir_name}转 '
                f'{self.search_rot_speed}rad/s × {duration}s')
            self._rotate_for(duration, direction * self.search_rot_speed)

            # 旋转后检查是否看到码
            if self.marker_seen:
                self.get_logger().info('旋转搜索后识别到码')
                return True

        return False

    def _do_align(self) -> bool:
        """ALIGN 阻塞循环：测量→旋转→等稳定→测量→... 直到进死区。

        返回 True 表示对齐完成，False 表示超时/中断。
        """
        hfov = math.radians(60.0)
        px_per_rad = self.img_w / hfov
        t_start = time.monotonic()
        iteration = 0

        # 首次等待识别稳定
        self.get_logger().info(f'对齐：首次等待 {self.stable_first_wait}s')
        self._wait_stable(self.stable_first_wait)

        while rclpy.ok():
            if time.monotonic() - t_start > self.align_timeout:
                self.get_logger().warn('对齐超时')
                return False

            # 测量
            if not self.marker_seen:
                self.align_stable_cnt = 0   # 丢码清零，避免误判对齐
                self.get_logger().info('没识别到码，等稳定重试', throttle_duration_sec=2.0)
                self._wait_stable(self.stable_cycle_wait)
                continue

            offset = self._pixel_offset()
            iteration += 1
            self.get_logger().info(
                f'[对齐迭代{iteration}] offset={offset:.1f}px (死区±{self.center_dz}px)')

            if abs(offset) <= self.center_dz:
                self.align_stable_cnt += 1
                if self.align_stable_cnt >= self.align_stable:
                    self.get_logger().info(
                        f'对齐完成 offset={offset:.1f}px (连续{self.align_stable}帧)')
                    return True
                continue

            # 计算旋转（近距离用更低系数，防超调）
            self.align_stable_cnt = 0
            coeff = (self.close_rotate_coeff
                     if self.dist is not None and self.dist < self.close_dist
                     else self.rotate_coeff)
            target_angle = coeff * abs(offset) / px_per_rad
            if target_angle > self.rotate_max_angle:
                target_angle = self.rotate_max_angle
            if target_angle < 0.01:
                continue

            direction = -1.0 if offset > 0 else 1.0
            duration = target_angle / self.align_ang_speed
            self.get_logger().info(
                f'  旋转 {math.degrees(target_angle):.1f}° '
                f'(系数={coeff}, 速度={self.align_ang_speed}rad/s, 耗时{duration:.2f}s)')

            # 执行旋转（阻塞，高频发 cmd，结束自动停车）
            self._rotate_for(duration, self.align_ang_speed * direction)

            # 等待识别稳定
            self._wait_stable(self.stable_cycle_wait)

        return False

    def _do_correct(self) -> bool:
        """CORRECT 阻塞循环：后退中偏出死区，步进纠角回死区。

        返回 True 表示纠角完成（可继续后退），False 表示超时/中断。
        """
        hfov = math.radians(60.0)
        px_per_rad = self.img_w / hfov
        t_start = time.monotonic()
        iteration = 0
        stable_cnt = 0

        self.get_logger().info(f'纠角：首次等待 {self.stable_cycle_wait}s')
        self._wait_stable(self.stable_cycle_wait)

        while rclpy.ok():
            if time.monotonic() - t_start > self.correct_timeout:
                self.get_logger().warn('纠角超时，继续后退')
                return True

            if not self.marker_seen:
                stable_cnt = 0   # 丢码清零
                self.get_logger().info('纠角中没识别到码，等稳定', throttle_duration_sec=2.0)
                self._wait_stable(self.stable_cycle_wait)
                continue

            offset = self._pixel_offset()
            iteration += 1
            self.get_logger().info(
                f'[纠角迭代{iteration}] offset={offset:.1f}px')

            if abs(offset) <= self.center_dz:
                stable_cnt += 1
                if stable_cnt >= self.correct_stable:
                    self.get_logger().info('纠角完成 → 继续后退')
                    return True
                continue

            stable_cnt = 0
            # 近距离用更低系数，防超调
            coeff = (self.close_rotate_coeff
                     if self.dist is not None and self.dist < self.close_dist
                     else self.rotate_coeff)
            target_angle = coeff * abs(offset) / px_per_rad
            if target_angle > self.rotate_max_angle:
                target_angle = self.rotate_max_angle
            if target_angle < 0.01:
                continue

            direction = -1.0 if offset > 0 else 1.0
            duration = target_angle / self.align_ang_speed
            self.get_logger().info(
                f'  纠角旋转 {math.degrees(target_angle):.1f}° '
                f'(系数={coeff}, 耗时{duration:.2f}s)')
            self._rotate_for(duration, self.align_ang_speed * direction)
            self._wait_stable(self.stable_cycle_wait)

        return False

    def _start_align(self):
        """进入 ALIGN 前的初始化。"""
        self.align_stable_cnt = 0
        self.get_logger().info(
            f'步进对齐: coeff={self.rotate_coeff} '
            f'max_angle={math.degrees(self.rotate_max_angle):.0f}° '
            f'deadzone=±{self.center_dz}px '
            f'first_wait={self.stable_first_wait}s cycle_wait={self.stable_cycle_wait}s')

    def _start_correct(self):
        """进入 CORRECT 前的初始化。"""
        self.get_logger().info(
            f'后退中偏出死区 → 纠角 (死区±{self.center_dz}px, '
            f'需连续{self.correct_stable}帧)')

    def _cmd_timer_cb(self):
        """仅 BACKUP 阶段 20Hz 续发线速度。

        NAV/WAIT/ROTATE/SEARCH/ALIGN/CORRECT/DONE 阶段不发布任何 /cmd_vel，
        避免与 Nav2 导航控制冲突。停车由 _stop() 显式调用。
        """
        if self.running and self.state == STATE_BACKUP:
            self.cmd_pub.publish(self.last_cmd)

    def _show(self, frame, corners, ids):
        if not self.show_window:
            return
        vis = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        offset = self._pixel_offset()
        d = self.dist if self.dist is not None else 0.0
        txt = (
            f'{self.state}  offset={offset:+.1f}px  d={d:.2f}m  '
            f'vx={self.last_cmd.linear.x:+.2f} wz={self.last_cmd.angular.z:+.2f}'
        )
        cv2.putText(vis, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        # 画中心线 + 死区
        cv2.line(vis, (self.img_w // 2, 0), (self.img_w // 2, self.img_h),
                 (255, 255, 0), 1)
        cv2.line(vis, (self.img_w // 2 - self.center_dz, 0),
                 (self.img_w // 2 - self.center_dz, self.img_h), (0, 0, 200), 1)
        cv2.line(vis, (self.img_w // 2 + self.center_dz, 0),
                 (self.img_w // 2 + self.center_dz, self.img_h), (0, 0, 200), 1)
        cv2.imshow('ArucoFace', vis)
        cv2.waitKey(1)

    def run(self):
        self.running = True
        self.t_start = time.monotonic()

        # 0. 导航
        if not self._do_nav():
            self._finish()
            return False

        # 1. 等待
        self._do_wait()

        # 2. 旋转额外角度（默认 180°）（到点朝向已由行为树 AlignYawService 校准）
        if self.enable_rotate:
            if not self._do_rotate_angle(self.extra_rotate_deg):
                self._finish()
                return False
        else:
            self.get_logger().info('旋转关闭，跳过')

        # 导航和旋转完成后才打开相机，避免相机初始化影响导航控制
        if not self._open_camera():
            self._finish()
            return False

        # 3. ArUco 对齐后退
        self.state = STATE_SEARCH
        self.get_logger().info('阶段3：ArUco 对齐后退，请保持码在视野内...')

        while rclpy.ok():
            elapsed = time.monotonic() - self.t_start
            if elapsed > self.timeout:
                self.get_logger().warn('总超时，停止')
                break
            if self.state == STATE_DONE:
                break

            # 取一帧
            ret, frame = self.cap.read()
            if not ret:
                rclpy.spin_once(self, timeout_sec=0.02)
                continue
            det, corners, ids = self._detect(frame)
            self._update_obs(det)
            self._show(frame, corners, ids)
            rclpy.spin_once(self, timeout_sec=0.01)

            # SEARCH：阻塞搜索码 → 找到后进 ALIGN
            if self.state == STATE_SEARCH:
                self.get_logger().info('阶段3：搜索 ArUco 码...')
                found = self._do_search()
                if found:
                    self.state = STATE_ALIGN
                    self._start_align()
                    ok = self._do_align()  # 阻塞，返回时已对齐或超时
                    if ok:
                        self.state = STATE_BACKUP
                    else:
                        self.get_logger().warn('对齐未完成，仍然后退')
                        self.state = STATE_BACKUP
                else:
                    self.get_logger().warn('搜索超时未找到码，任务结束')
                    break
                continue

            # BACKUP：开环后退，timer 续发
            if self.state == STATE_BACKUP:
                cmd = Twist()
                cmd.linear.x = -self.backup_v
                self.last_cmd = cmd
                self.cmd_pub.publish(cmd)
                if self.marker_seen:
                    self.lost_since = None  # 重新看到码，重置丢失计时
                    if self.dist is not None and self.dist <= self.target_dist:
                        self.state = STATE_DONE
                        self.get_logger().info(
                            f'到达目标距离 {self.dist:.2f}m ≤ {self.target_dist}m')
                        self.cmd_pub.publish(Twist())
                        break
                    if not self._in_deadzone():
                        self.state = STATE_CORRECT
                        self._start_correct()
                        self.cmd_pub.publish(Twist())  # 后退转纠角先停车
                        ok = self._do_correct()  # 阻塞纠角
                        if ok:
                            self.state = STATE_BACKUP
                else:
                    # 后退中丢失码超过 backup_lost_timeout → 停车退出
                    if self.lost_since is None:
                        self.lost_since = time.monotonic()
                    elif time.monotonic() - self.lost_since > self.backup_lost_to:
                        self.get_logger().warn(
                            f'后退中丢失码 {self.backup_lost_to:.0f}s，停车退出')
                        self.cmd_pub.publish(Twist())
                        break
                continue

        self._finish()
        ok = self.state == STATE_DONE
        return ok

    def _finish(self):
        self.running = False
        # 取消 timer，防止退出后仍续发后退速度
        if self.cmd_timer is not None:
            self.cmd_timer.cancel()
        self._stop()
        self._close_camera()
        self.done_pub.publish(Bool(data=True))
        if self.state == STATE_DONE:
            self.get_logger().info('✓ 任务完成')
        else:
            self.get_logger().info('任务结束')


def main(args=None):
    rclpy.init(args=args)
    node = ArucoFaceNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        # 中途退出时也必须停车：置 running=False 并取消 timer，
        # 否则 _cmd_timer_cb 会在 BACKUP 状态持续续发后退速度
        node.running = False
        if node.cmd_timer is not None:
            node.cmd_timer.cancel()
        try:
            node._stop()
        except Exception:
            pass
        try:
            node._close_camera()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
