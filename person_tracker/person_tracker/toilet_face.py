#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
toilet_face：导航到点 → 180°旋转 → ArUco 对准 + 后退。

对齐后退逻辑完全照搬 aruco_face_node.py，只在前面加导航和 180° 旋转。

流程：
  0. NAV     — 导航到目标点
  1. WAIT    — 等待稳定
  2. ROTATE  — 原地旋转 180°
  3. SEARCH  — 搜索 ArUco 码
  4. ALIGN   — 只对角度，|heading| 进入死区
  5. BACKUP  — 开环后退：丢码不停，识别到且 dist≤目标 才停
  6. CORRECT — 后退中偏角超死区 → 纠角 → 再继续后退
  7. 距离 ≤ target_dist → 停车退出

用法：
  ros2 run person_tracker toilet_face --ros-args -p target_x:=1.0 -p target_y:=2.0 -p target_yaw_deg:=90.0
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

# 导航/旋转阶段
STATE_NAV = 'NAV'
STATE_WAIT = 'WAIT'
STATE_ROTATE = 'ROTATE'
# ArUco 对齐后退阶段（同 aruco_face_node）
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


class ToiletFaceNode(Node):
    def __init__(self):
        super().__init__('toilet_face')

        # ── 导航目标 ──
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw_deg', 0.0)
        self.target_x = self.get_parameter('target_x').value
        self.target_y = self.get_parameter('target_y').value
        self.target_yaw_deg = self.get_parameter('target_yaw_deg').value
        self.target_yaw = math.radians(self.target_yaw_deg)

        # ── 180° 旋转 ──
        self.declare_parameter('angular_speed', 0.4)
        self.declare_parameter('yaw_tolerance', 0.05)
        self.declare_parameter('wait_before_rotate', 5.0)
        self.angular_speed = self.get_parameter('angular_speed').value
        self.yaw_tol = self.get_parameter('yaw_tolerance').value
        self.wait_time = self.get_parameter('wait_before_rotate').value

        # ── ArUco 对齐后退参数（完全同 aruco_face_node）──
        self.declare_parameter('video_device', '/dev/tracker_cam2')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('marker_id', MARKER_ID)
        self.declare_parameter('marker_size', MARKER_SIZE)
        self.declare_parameter('target_distance', 0.65)
        self.declare_parameter('angle_deadzone_deg', 6.0)
        self.declare_parameter('align_stable_count', 5)
        self.declare_parameter('ema_alpha', 0.6)
        self.declare_parameter('kp', 0.8)
        self.declare_parameter('min_angular', 0.3)
        self.declare_parameter('max_angular', 0.6)
        self.declare_parameter('near_dist_threshold', 0.3)
        self.declare_parameter('near_kp', 0.1)
        self.declare_parameter('near_min_angular', 0.3)
        self.declare_parameter('near_max_angular', 0.35)
        self.declare_parameter('near_pulse_on_sec', 1.0)
        self.declare_parameter('near_pulse_off_sec', 0.5)
        self.declare_parameter('backup_linear_speed', 0.14)
        self.declare_parameter('timeout', 60.0)
        self.declare_parameter('lost_timeout', 3.0)
        self.declare_parameter('cmd_rate', 20.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('publish_pose', True)

        self.video_dev = self.get_parameter('video_device').value
        self.img_w = int(self.get_parameter('image_width').value)
        self.img_h = int(self.get_parameter('image_height').value)
        self.marker_id = int(self.get_parameter('marker_id').value)
        self.marker_size = float(self.get_parameter('marker_size').value)
        self.target_dist = float(self.get_parameter('target_distance').value)
        self.deadzone = float(self.get_parameter('angle_deadzone_deg').value)
        self.align_stable = int(self.get_parameter('align_stable_count').value)
        self.ema_alpha = float(self.get_parameter('ema_alpha').value)
        self.kp = float(self.get_parameter('kp').value)
        self.min_w = float(self.get_parameter('min_angular').value)
        self.max_w = float(self.get_parameter('max_angular').value)
        self.near_dist = float(self.get_parameter('near_dist_threshold').value)
        self.near_kp = float(self.get_parameter('near_kp').value)
        self.near_min_w = float(self.get_parameter('near_min_angular').value)
        self.near_max_w = float(self.get_parameter('near_max_angular').value)
        self.near_pulse_on = float(self.get_parameter('near_pulse_on_sec').value)
        self.near_pulse_off = float(self.get_parameter('near_pulse_off_sec').value)
        self.backup_v = abs(float(self.get_parameter('backup_linear_speed').value))
        self.timeout = float(self.get_parameter('timeout').value)
        self.lost_timeout = float(self.get_parameter('lost_timeout').value)
        cmd_rate = float(self.get_parameter('cmd_rate').value)
        self.show_window = (
            bool(self.get_parameter('show_window').value)
            and bool(os.environ.get('DISPLAY'))
        )
        self.publish_pose = bool(self.get_parameter('publish_pose').value)

        # ── 发布 ──
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done_pub = self.create_publisher(Bool, '/achieve_onepoint', 10)
        if self.publish_pose:
            self.pose_pub = self.create_publisher(PoseStamped, '/aruco_marker_pose', 10)

        # ── 里程计（180° 旋转用）──
        self.odom_yaw = 0.0
        self.create_subscription(OdometryMsg, '/odom', self._cb_odom, 10)

        # ── Nav2 action ──
        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._nav_done = False
        self._nav_result = False
        self._nav_sent = False

        # ── ArUco 检测器 ──
        half = self.marker_size / 2.0
        self.obj_pts = np.array([
            [-half, half, 0], [half, half, 0],
            [half, -half, 0], [-half, -half, 0],
        ], dtype=np.float32)
        self.detector = create_detector()
        self.cap = None

        # ── ArUco 状态（同 aruco_face_node）──
        self.state = STATE_NAV   # 先从导航开始
        self.ema_tx = None
        self.ema_ty = None
        self.heading_deg = None
        self.dist = None
        self.marker_seen = False
        self.align_stable_cnt = 0
        self.lost_since = None
        self.near_mode = False
        self.near_pulse_t0 = None
        self.near_pulse_paused = False
        self.last_cmd = Twist()
        self.running = False
        self.t_start = time.monotonic()
        self.last_log = 0.0
        self._rotate_target_yaw = 0.0

        period = 1.0 / cmd_rate if cmd_rate > 0 else 0.05
        self.cmd_timer = self.create_timer(period, self._cmd_timer_cb)

        self.get_logger().info(
            f'ToiletFace: target=({self.target_x:.3f},{self.target_y:.3f},'
            f'{self.target_yaw_deg:.1f}°) '
            f'cam={self.video_dev}, id={self.marker_id}, '
            f'目标距={self.target_dist}m, 角死区=±{self.deadzone}°, '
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

    # ──── ArUco 检测（同 aruco_face_node）────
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
            tvec, r_mat = transform_cam_to_robot(tvec_cam, r_cam)
            return {'tvec': tvec, 'rmat': r_mat}, corners, ids
        return None, corners, ids

    def _update_obs(self, det):
        if det is None:
            self.marker_seen = False
            return
        tx, ty, tz = float(det['tvec'][0]), float(det['tvec'][1]), float(det['tvec'][2])
        if self.ema_tx is None:
            self.ema_tx, self.ema_ty = tx, ty
        else:
            a = self.ema_alpha
            self.ema_tx = a * tx + (1.0 - a) * self.ema_tx
            self.ema_ty = a * ty + (1.0 - a) * self.ema_ty
        self.heading_deg = math.degrees(math.atan2(self.ema_ty, self.ema_tx))
        self.dist = math.sqrt(self.ema_tx ** 2 + self.ema_ty ** 2)
        self.marker_seen = True
        self.lost_since = None
        self._update_near_mode()

        if self.publish_pose:
            q = Rotation.from_matrix(det['rmat']).as_quat()
            ps = PoseStamped()
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.header.frame_id = 'camera_link'
            ps.pose.position.x = tx
            ps.pose.position.y = ty
            ps.pose.position.z = tz
            ps.pose.orientation.x, ps.pose.orientation.y = q[0], q[1]
            ps.pose.orientation.z, ps.pose.orientation.w = q[2], q[3]
            self.pose_pub.publish(ps)

    def _in_deadzone(self) -> bool:
        return self.heading_deg is not None and abs(self.heading_deg) <= self.deadzone

    def _in_near_zone(self) -> bool:
        return self.dist is not None and self.dist <= self.near_dist

    def _reset_near_pulse(self):
        self.near_pulse_t0 = None
        self.near_pulse_paused = False

    def _update_near_mode(self):
        near = self._in_near_zone()
        if near and not self.near_mode:
            self.near_mode = True
            self._reset_near_pulse()
            self.get_logger().info(
                f'进入近距区 dist={self.dist:.2f}m ≤ {self.near_dist}m '
                f'→ 小幅度纠角 wz={self.near_min_w}~{self.near_max_w}rad/s, '
                f'脉冲 {self.near_pulse_on}s转/{self.near_pulse_off}s停'
            )
        elif not near and self.near_mode:
            self.near_mode = False
            self._reset_near_pulse()

    def _near_pulse_active(self) -> bool:
        period = self.near_pulse_on + self.near_pulse_off
        if period <= 0:
            return True
        now = time.monotonic()
        if self.near_pulse_t0 is None:
            self.near_pulse_t0 = now
        elapsed = (now - self.near_pulse_t0) % period
        active = elapsed < self.near_pulse_on
        self.near_pulse_paused = not active
        return active

    def _angular_cmd(self) -> float:
        if self.heading_deg is None or self._in_deadzone():
            self._reset_near_pulse()
            return 0.0
        if self._in_near_zone():
            kp, min_w, max_w = self.near_kp, self.near_min_w, self.near_max_w
        else:
            kp, min_w, max_w = self.kp, self.min_w, self.max_w
        raw = kp * math.radians(self.heading_deg)
        sign = 1.0 if raw > 0 else -1.0
        wz = float(sign * np.clip(abs(raw), min_w, max_w))
        if self._in_near_zone() and not self._near_pulse_active():
            return 0.0
        return wz

    # ──── ArUco 对齐后退控制（同 aruco_face_node）────
    def _tick_control(self) -> Twist:
        cmd = Twist()

        if self.state == STATE_BACKUP:
            cmd.linear.x = -self.backup_v
            if not self.marker_seen:
                return cmd
            if self.dist is not None and self.dist <= self.target_dist:
                self.state = STATE_DONE
                self.get_logger().info(
                    f'到达目标距离 {self.dist:.2f}m ≤ {self.target_dist}m'
                )
                return Twist()
            if not self._in_deadzone():
                self.state = STATE_CORRECT
                self.align_stable_cnt = 0
                self._reset_near_pulse()
                self.get_logger().info(
                    f'后退中偏角 {self.heading_deg:+.1f}° > ±{self.deadzone}° → 纠角'
                )
                return Twist()
            return cmd

        if not self.marker_seen:
            return cmd

        if self.state == STATE_SEARCH:
            self.state = STATE_ALIGN
            self.get_logger().info('检测到码 → 开始对齐')

        if self.state == STATE_ALIGN:
            if self._in_deadzone():
                self.align_stable_cnt += 1
                if self.align_stable_cnt >= self.align_stable:
                    self.state = STATE_BACKUP
                    self.align_stable_cnt = 0
                    self.get_logger().info(
                        f'对齐完成 heading={self.heading_deg:+.1f}° → 开始后退'
                    )
            else:
                self.align_stable_cnt = 0
            cmd.angular.z = self._angular_cmd()

        elif self.state == STATE_CORRECT:
            if self._in_deadzone():
                self.align_stable_cnt += 1
                if self.align_stable_cnt >= 3:
                    self.state = STATE_BACKUP
                    self.align_stable_cnt = 0
                    self.get_logger().info('纠角完成 → 继续后退')
            else:
                self.align_stable_cnt = 0
            cmd.angular.z = self._angular_cmd()

        return cmd

    def _cmd_timer_cb(self):
        """仅 BACKUP 阶段 20Hz 续发线速度；对准/纠角按相机帧发。"""
        if not self.running or self.state == STATE_DONE:
            self.cmd_pub.publish(Twist())
            return
        if self.state == STATE_BACKUP:
            self.cmd_pub.publish(self.last_cmd)

    def _show(self, frame, corners, ids):
        if not self.show_window:
            return
        vis = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        h = self.heading_deg if self.heading_deg is not None else 0.0
        d = self.dist if self.dist is not None else 0.0
        tag = 'O' if (not self.marker_seen and self.state == STATE_BACKUP) else ''
        if self.near_mode:
            tag += 'N'
            if self.near_pulse_paused and self.state in (STATE_ALIGN, STATE_CORRECT):
                tag += 'P'
        txt = (
            f'{self.state}{tag}  h={h:+.1f}  d={d:.2f}m  '
            f'vx={self.last_cmd.linear.x:+.2f} wz={self.last_cmd.angular.z:+.2f}'
        )
        cv2.putText(vis, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow('ToiletFace', vis)
        cv2.waitKey(1)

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

    # ──── 180° 旋转阶段 ────
    def _do_rotate_180(self) -> bool:
        self.state = STATE_ROTATE
        self.get_logger().info('阶段2：原地旋转 180°')
        self._rotate_target_yaw = self._angle_diff(self.odom_yaw + math.pi, self.odom_yaw) + self.odom_yaw
        while rclpy.ok():
            diff = self._angle_diff(self._rotate_target_yaw, self.odom_yaw)
            if abs(diff) < self.yaw_tol:
                self._stop()
                self.get_logger().info('180°旋转完成')
                return True
            cmd = Twist()
            cmd.angular.z = self.angular_speed if diff > 0 else -self.angular_speed
            self.cmd_pub.publish(cmd)
            rclpy.spin_once(self, timeout_sec=0.02)
        return False

    # ──── ArUco 对齐后退阶段（同 aruco_face_node.run，只改状态起始）────
    def _do_aruco_align_backup(self):
        self.state = STATE_SEARCH
        self.running = True
        self.t_start = time.monotonic()
        self.get_logger().info('阶段3：ArUco 对齐后退，请保持码在视野内...')
        while rclpy.ok():
            elapsed = time.monotonic() - self.t_start
            if elapsed > self.timeout:
                self.get_logger().warn('超时，停止')
                break
            if self.state == STATE_DONE:
                break

            ret, frame = self.cap.read()
            if not ret:
                rclpy.spin_once(self, timeout_sec=0.02)
                continue

            det, corners, ids = self._detect(frame)
            self._update_obs(det)

            if not self.marker_seen and self.state != STATE_BACKUP:
                if self.lost_since is None:
                    self.lost_since = time.monotonic()
                elif time.monotonic() - self.lost_since > self.lost_timeout:
                    self.get_logger().warn('丢失码过久，停车等待...')
                    self._stop()
                    self.lost_since = None
                self.last_cmd = Twist()
            else:
                if self.marker_seen:
                    self.lost_since = None
                self.last_cmd = self._tick_control()

            if self.state != STATE_BACKUP:
                self.cmd_pub.publish(self.last_cmd)

            self._show(frame, corners, ids)
            rclpy.spin_once(self, timeout_sec=0.01)

            now = time.monotonic()
            if now - self.last_log > 0.5:
                h = f'{self.heading_deg:+.1f}' if self.heading_deg is not None else '---'
                d = f'{self.dist:.2f}' if self.dist is not None else '---'
                seen = (
                    'ok' if self.marker_seen
                    else 'open' if self.state == STATE_BACKUP
                    else 'lost'
                )
                mode = 'near' if self.near_mode else 'far'
                pulse = ''
                if self.near_mode and self.state in (STATE_ALIGN, STATE_CORRECT):
                    pulse = ',pause' if self.near_pulse_paused else ',pulse'
                self.get_logger().info(
                    f'[{elapsed:.0f}s] {self.state}({seen},{mode}{pulse}) heading={h}° dist={d}m '
                    f'vx={self.last_cmd.linear.x:+.2f} wz={self.last_cmd.angular.z:+.2f}'
                )
                self.last_log = now

        self.running = False
        self._stop()

    # ──── 主流程 ────
    def run(self):
        if not self._open_camera():
            return

        # 0. 导航
        if not self._do_nav():
            self._finish()
            return

        # 1. 等待
        self._do_wait()

        # 2. 180° 旋转
        if not self._do_rotate_180():
            self._finish()
            return

        # 3. ArUco 对齐后退
        self._do_aruco_align_backup()

        # 4. 收尾
        self._finish()

    def _finish(self):
        self.running = False
        self._stop()
        self._close_camera()
        self.done_pub.publish(Bool(data=True))
        self.get_logger().info('任务完成')


def main(args=None):
    rclpy.init(args=args)
    node = ToiletFaceNode()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info('用户中断')
    finally:
        node._stop()
        node._close_camera()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
