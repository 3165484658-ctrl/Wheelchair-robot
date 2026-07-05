#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双 ArUco（同 ID=0，并排）法线测算：原地采集 → 打印需转角度 → 退出。

流程：
  1. 原地采集 10s（分帧记录左右码 3D 位置）
  2. 算中点、法线、target_yaw
  3. 对比 /odom，打印需转动角度（一次计算，不循环、不转电机）

用法：
  ros2 run person_tracker aruco_dual_align
"""

import math
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster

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


def yaw_from_quaternion(q: Quaternion) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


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
    r_fix = rz @ ry @ rx
    return t_robot, r_fix @ r_robot


def create_aruco_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.03
    params.polygonalApproxAccuracyRate = 0.03
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, params)


class ArucoDualAlignNode(Node):
    def __init__(self):
        super().__init__('aruco_dual_align')

        self.declare_parameter('video_device', '/dev/tracker_cam2')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('marker_id', MARKER_ID)
        self.declare_parameter('marker_size', MARKER_SIZE)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('collect_sec', 10.0)
        self.declare_parameter('min_samples_per_side', 8)
        self.declare_parameter('expected_spacing_m', 0.15)
        self.declare_parameter('spacing_tolerance_m', 0.08)
        self.declare_parameter('split_x_ratio', 0.5)
        self.declare_parameter('angular_speed', 0.3)
        self.declare_parameter('rear_camera_yaw_offset_pi', True)
        self.declare_parameter('reverse_cmd_sign', True)
        self.declare_parameter('normal_sign', 1.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('camera_frame_id', 'camera_link')
        self.declare_parameter('midpoint_frame_id', 'aruco_dual_midpoint')
        self.declare_parameter('collect_timeout', 90.0)

        self.video_dev = self.get_parameter('video_device').value
        self.img_w = int(self.get_parameter('image_width').value)
        self.img_h = int(self.get_parameter('image_height').value)
        self.marker_id = int(self.get_parameter('marker_id').value)
        self.marker_size = float(self.get_parameter('marker_size').value)
        self.collect_sec = float(self.get_parameter('collect_sec').value)
        self.min_samples = int(self.get_parameter('min_samples_per_side').value)
        self.expected_spacing = float(self.get_parameter('expected_spacing_m').value)
        self.spacing_tol = float(self.get_parameter('spacing_tolerance_m').value)
        self.split_x = self.img_w * float(self.get_parameter('split_x_ratio').value)
        self.angular_speed = float(self.get_parameter('angular_speed').value)
        self.rear_yaw_pi = bool(self.get_parameter('rear_camera_yaw_offset_pi').value)
        self.reverse_cmd = bool(self.get_parameter('reverse_cmd_sign').value)
        ns = float(self.get_parameter('normal_sign').value)
        self.normal_sign = 1.0 if ns >= 0 else -1.0
        self.collect_timeout = float(self.get_parameter('collect_timeout').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.camera_frame = self.get_parameter('camera_frame_id').value
        self.midpoint_frame = self.get_parameter('midpoint_frame_id').value
        self.show_window = (
            bool(self.get_parameter('show_window').value)
            and bool(os.environ.get('DISPLAY'))
        )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.mid_pub = self.create_publisher(PoseStamped, '/aruco_dual_midpoint', 10)
        self.target_pub = self.create_publisher(
            PoseStamped, '/aruco_dual_target_heading', 10)
        if self.publish_tf:
            self.tf_broadcaster = TransformBroadcaster(self)

        odom_topic = self.get_parameter('odom_topic').value
        self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)

        self.odom_yaw = 0.0
        self.odom_ready = False
        self.target_yaw = None
        self.midpoint = None
        self.p_left = None
        self.p_right = None
        self.collect_left = []
        self.collect_right = []
        self.last_detections = []

        half = self.marker_size / 2.0
        self.obj_pts = np.array([
            [-half, half, 0], [half, half, 0],
            [half, -half, 0], [-half, -half, 0],
        ], dtype=np.float32)
        self.detector = create_aruco_detector()
        self.cap = None

        self.get_logger().info(
            f'双码测算: 原地采集 {self.collect_sec}s, 每侧≥{self.min_samples}样本, '
            f'间距≈{self.expected_spacing}m'
        )

    def _odom_cb(self, msg: Odometry):
        self.odom_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.odom_ready = True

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
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()

    def _stop(self):
        stop = Twist()
        for _ in range(15):
            self.cmd_pub.publish(stop)
            rclpy.spin_once(self, timeout_sec=0.02)

    def _detect_markers(self, frame):
        """返回当前帧所有目标 ID 的 {tvec, cx}。"""
        corners, ids, _ = self.detector.detectMarkers(frame)
        out = []
        if ids is None:
            return out, corners, ids
        for corner, marker_id in zip(corners, ids):
            if int(marker_id[0]) != self.marker_id:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                self.obj_pts, corner, CAMERA_MATRIX, DIST_COEFFS,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            tvec_cam = tvec.flatten()
            r_cam, _ = cv2.Rodrigues(rvec)
            tvec_use, _ = transform_cam_to_robot(tvec_cam, r_cam)
            cx = float(np.mean(corner[0, :, 0]))
            out.append({'tvec': tvec_use.copy(), 'cx': cx})
        return out, corners, ids

    def _assign_to_buckets(self, detections):
        """一帧 1 个码按 cx 分左右；2 个码按 cx 排序后分左右。"""
        if not detections:
            return
        dets = sorted(detections, key=lambda d: d['cx'])
        if len(dets) == 1:
            side = 'left' if dets[0]['cx'] < self.split_x else 'right'
            bucket = self.collect_left if side == 'left' else self.collect_right
            bucket.append(dets[0]['tvec'])
        else:
            self.collect_left.append(dets[0]['tvec'])
            self.collect_right.append(dets[-1]['tvec'])
            if len(dets) > 2:
                for d in dets[1:-1]:
                    side = 'left' if d['cx'] < self.split_x else 'right'
                    (self.collect_left if side == 'left' else self.collect_right).append(d['tvec'])

    def _geometry_from_medians(self, p_left: np.ndarray, p_right: np.ndarray):
        mid = (p_left + p_right) / 2.0
        d = p_right[:2] - p_left[:2]
        norm = np.linalg.norm(d)
        if norm < 1e-4:
            return None
        d = d / norm
        n = self.normal_sign * np.array([-d[1], d[0]])
        yaw_normal = math.atan2(n[1], n[0])
        target = normalize_angle(yaw_normal + math.pi) if self.rear_yaw_pi else yaw_normal
        return mid, target, norm

    def _publish_geometry(self, mid: np.ndarray, target_yaw: float):
        stamp = self.get_clock().now().to_msg()
        q = Rotation.from_euler('z', target_yaw).as_quat()
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.camera_frame
        pose.pose.position.x = float(mid[0])
        pose.pose.position.y = float(mid[1])
        pose.pose.position.z = float(mid[2])
        pose.pose.orientation.x, pose.pose.orientation.y = q[0], q[1]
        pose.pose.orientation.z, pose.pose.orientation.w = q[2], q[3]
        self.mid_pub.publish(pose)

        tip = PoseStamped()
        tip.header = pose.header
        tip.pose.position.x = float(mid[0] + 0.2 * math.cos(target_yaw))
        tip.pose.position.y = float(mid[1] + 0.2 * math.sin(target_yaw))
        tip.pose.position.z = float(mid[2])
        tip.pose.orientation = pose.pose.orientation
        self.target_pub.publish(tip)

        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.camera_frame
            t.child_frame_id = self.midpoint_frame
            t.transform.translation.x = float(mid[0])
            t.transform.translation.y = float(mid[1])
            t.transform.translation.z = float(mid[2])
            t.transform.rotation.x, t.transform.rotation.y = q[0], q[1]
            t.transform.rotation.z, t.transform.rotation.w = q[2], q[3]
            self.tf_broadcaster.sendTransform(t)

    def _read_frame(self, hud: str = ''):
        if self.cap is None or not self.cap.isOpened():
            return []
        ret, frame = self.cap.read()
        if not ret:
            return []
        detections, corners, ids = self._detect_markers(frame)
        self.last_detections = detections

        if self.show_window:
            vis = frame.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            cv2.line(vis, (int(self.split_x), 0), (int(self.split_x), self.img_h),
                     (255, 255, 0), 1)
            cv2.putText(vis, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2)
            cv2.imshow('ArucoDualAlign', vis)
            cv2.waitKey(1)
        return detections

    def _collect_positions(self):
        """采集 collect_sec 秒，左右桶分别攒样本。"""
        self.collect_left.clear()
        self.collect_right.clear()
        self.get_logger().info(
            f'开始采集 {self.collect_sec}s（可只看到一个码，按画面左右分桶）...'
        )

        t0 = time.monotonic()
        last_log = 0.0
        while rclpy.ok():
            elapsed = time.monotonic() - t0
            if elapsed > self.collect_timeout:
                self.get_logger().error('采集超时')
                return None

            hud = (
                f'collect {elapsed:.1f}/{self.collect_sec}s  '
                f'L={len(self.collect_left)} R={len(self.collect_right)}'
            )
            dets = self._read_frame(hud)
            self._assign_to_buckets(dets)
            rclpy.spin_once(self, timeout_sec=0.01)

            if elapsed >= self.collect_sec:
                break

            now = time.monotonic()
            if now - last_log > 1.0:
                self.get_logger().info(
                    f'collect {elapsed:.1f}/{self.collect_sec}s  '
                    f'L={len(self.collect_left)} R={len(self.collect_right)}'
                )
                last_log = now

        if (len(self.collect_left) < self.min_samples
                or len(self.collect_right) < self.min_samples):
            self.get_logger().error(
                f'样本不足 L={len(self.collect_left)} R={len(self.collect_right)} '
                f'(需要各≥{self.min_samples})'
            )
            return None

        p_left = np.median(np.array(self.collect_left), axis=0)
        p_right = np.median(np.array(self.collect_right), axis=0)
        spacing = float(np.linalg.norm(p_right[:2] - p_left[:2]))

        self.get_logger().info(
            f'左码中位: x={p_left[0]:.3f} y={p_left[1]:.3f} z={p_left[2]:.3f} '
            f'({len(self.collect_left)} 样本)'
        )
        self.get_logger().info(
            f'右码中位: x={p_right[0]:.3f} y={p_right[1]:.3f} z={p_right[2]:.3f} '
            f'({len(self.collect_right)} 样本)'
        )
        self.get_logger().info(f'实测间距: {spacing:.3f} m')

        lo = self.expected_spacing - self.spacing_tol
        hi = self.expected_spacing + self.spacing_tol
        if not (lo <= spacing <= hi):
            self.get_logger().warn(
                f'间距 {spacing:.3f}m 不在 [{lo:.2f}, {hi:.2f}]，仍继续（请核对 MARKER_SIZE/摆放）'
            )

        geom = self._geometry_from_medians(p_left, p_right)
        if geom is None:
            return None

        mid, target_yaw, _ = geom
        self.p_left = p_left
        self.p_right = p_right
        self.midpoint = mid
        self.target_yaw = target_yaw
        self._publish_geometry(mid, target_yaw)

        self.get_logger().info(
            f'中点: x={mid[0]:.3f} y={mid[1]:.3f} | '
            f'target_yaw={math.degrees(target_yaw):+.1f}° | '
            f'odom={math.degrees(self.odom_yaw):+.1f}° | '
            f'err={math.degrees(normalize_angle(target_yaw - self.odom_yaw)):+.1f}°'
        )
        return target_yaw

    def _print_rotate_report(self, target_yaw: float):
        err = normalize_angle(target_yaw - self.odom_yaw)
        err_deg = math.degrees(err)
        wz = self._cmd_wz(err)
        duration = abs(err) / self.angular_speed if self.angular_speed > 1e-6 else 0.0
        direction = '逆时针(左转)' if err > 0 else '顺时针(右转)'
        if self.reverse_cmd:
            direction += ' [cmd_vel 取反]'

        self.get_logger().info('=' * 55)
        self.get_logger().info('  双码法线 — 一次测算结果')
        self.get_logger().info('=' * 55)
        self.get_logger().info(
            f'  目标航向 target_yaw : {math.degrees(target_yaw):+.2f}°'
        )
        self.get_logger().info(
            f'  当前 odom yaw      : {math.degrees(self.odom_yaw):+.2f}°'
        )
        self.get_logger().info(
            f'  ★ 需转动角度       : {err_deg:+.2f}°  ({direction})'
        )
        self.get_logger().info(
            f'  参考 cmd_vel.wz    : {wz:+.3f} rad/s  '
            f'开环约 {duration:.2f}s @ {self.angular_speed} rad/s'
        )
        self.get_logger().info('=' * 55)

    def _cmd_wz(self, error: float) -> float:
        sign = 1.0 if error > 0.0 else -1.0
        if self.reverse_cmd:
            sign = -sign
        return sign * self.angular_speed

    def _wait_odom(self, timeout=5.0):
        t0 = time.monotonic()
        while rclpy.ok() and not self.odom_ready:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() - t0 > timeout:
                self.get_logger().error('未收到 /odom')
                return False
        return True

    def run(self):
        if not self._open_camera():
            return False
        if not self._wait_odom():
            self._close_camera()
            return False

        self.get_logger().info(f'请保持原地不动，采集 {self.collect_sec}s ...')
        target_yaw = self._collect_positions()
        self._close_camera()
        if target_yaw is None:
            return False

        self._print_rotate_report(target_yaw)
        return True


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDualAlignNode()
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
