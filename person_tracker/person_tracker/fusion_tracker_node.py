#!/usr/bin/env python3
"""
Camera-LiDAR fusion tracker  (v4 — Kalman Filter + Mahalanobis gating).

Key changes over v3:
  1. _Tracker replaced by _KFTracker: proper Kalman Filter with constant-
     velocity model, state [x, y, vx, vy] and 4×4 covariance P.
  2. Matching uses Mahalanobis distance instead of Euclidean + fixed radius.
     The search gate automatically expands when the tracker is uncertain
     (e.g. after consecutive misses), no manual recovery_match_factor needed.
  3. Width penalty is still applied as a tie-breaker within the Mahalanobis gate.
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray

# ---- states ----------------------------------------------------------------
ST_IDLE = 0
ST_TRACKING = 1
ST_RECOVERING = 2
_SNAME = {ST_IDLE: 'IDLE', ST_TRACKING: 'TRACKING', ST_RECOVERING: 'RECOVERING'}


# ---- cluster segmentation --------------------------------------------------

class Cluster:
    __slots__ = ('cx', 'cy', 'bearing', 'dist', 'width', 'n_pts')
    def __init__(self, cx, cy, bearing, dist, width, n_pts):
        self.cx, self.cy = cx, cy
        self.bearing, self.dist = bearing, dist
        self.width, self.n_pts = width, n_pts


def _segment(ranges, a_min, a_inc, r_min, r_max, gap, min_pts, max_w):
    raw = []
    buf = []
    px = py = None
    for i, r in enumerate(ranges):
        if not (r_min < r < r_max and math.isfinite(r)):
            if len(buf) >= min_pts:
                raw.append(buf)
            buf, px, py = [], None, None
            continue
        a = a_min + i * a_inc
        x, y = r * math.cos(a), r * math.sin(a)
        if px is not None and math.hypot(x - px, y - py) > gap:
            if len(buf) >= min_pts:
                raw.append(buf)
            buf = []
        buf.append((x, y))
        px, py = x, y
    if len(buf) >= min_pts:
        raw.append(buf)

    out = []
    for pts in raw:
        arr = np.asarray(pts, dtype=np.float32)
        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        w = math.hypot(arr[-1, 0] - arr[0, 0], arr[-1, 1] - arr[0, 1])
        if w > max_w:
            continue
        out.append(Cluster(
            cx, cy, math.atan2(cy, cx), math.hypot(cx, cy), w, len(pts)))
    return out


def _adiff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


# ---- Kalman Filter cluster tracker -----------------------------------------

_H = np.array([[1.0, 0, 0, 0],
               [0, 1.0, 0, 0]])           # observation matrix (2×4)
_I4 = np.eye(4)


class _KFTracker:
    """Kalman Filter tracker — constant velocity model, state [x, y, vx, vy]."""

    def __init__(self, cx, cy, width, q, r):
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([r, r, 1.0, 1.0])
        self.q = q                         # process noise intensity (m²/s⁴)
        self.R = np.eye(2) * r             # measurement noise (m²)
        self.width = width
        self.miss = 0
        self.alive = True
        self._t = None

        self.confirmed = False
        self.confirm_hits = 0
        self.confirm_age = 0

    # -- properties ----------------------------------------------------------

    @property
    def cx(self):
        return float(self.x[0])

    @property
    def cy(self):
        return float(self.x[1])

    @property
    def bearing(self):
        return math.atan2(self.x[1], self.x[0])

    @property
    def dist(self):
        return math.hypot(self.x[0], self.x[1])

    # -- KF steps ------------------------------------------------------------

    def predict(self, t_now):
        """Advance state to t_now.  Grows covariance if no update follows."""
        if self._t is None:
            self._t = t_now
            return

        dt = max(0.01, t_now - self._t)

        F = _I4.copy()
        F[0, 2] = dt
        F[1, 3] = dt

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        q = self.q
        Q = q * np.array([
            [dt4 / 4, 0,       dt3 / 2, 0      ],
            [0,       dt4 / 4, 0,       dt3 / 2],
            [dt3 / 2, 0,       dt2,     0      ],
            [0,       dt3 / 2, 0,       dt2    ],
        ])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self._t = t_now

    def innovation(self, z):
        """Innovation vector y (2,) and covariance S (2×2)."""
        y = z - _H @ self.x
        S = _H @ self.P @ _H.T + self.R
        return y, S

    def mahalanobis_sq(self, z):
        """Squared Mahalanobis distance from predicted state to measurement z."""
        y, S = self.innovation(z)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return 1e9
        return float(y @ S_inv @ y)

    def update(self, z, width):
        """KF measurement update."""
        y, S = self.innovation(z)
        try:
            K = self.P @ _H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        self.x = self.x + K @ y
        self.P = (_I4 - K @ _H) @ self.P
        self.width = 0.5 * width + 0.5 * self.width
        self.miss = 0

    def mark_miss(self):
        """No measurement this frame.  P already grew during predict()."""
        self.miss += 1


# ---- ROS 2 node ------------------------------------------------------------

class FusionTrackerNode(Node):

    def __init__(self):
        super().__init__('fusion_tracker_node')

        self.declare_parameter('tracked_topic', '/tracked_person')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('fused_topic', '/fused_target')

        self.declare_parameter('image_width', 640)
        self.declare_parameter('focal_length', 500.0)
        self.declare_parameter('camera_lidar_yaw_offset', 0.0)

        self.declare_parameter('cluster_gap', 0.15)
        self.declare_parameter('cluster_min_pts', 3)
        self.declare_parameter('cluster_max_width', 0.8)
        self.declare_parameter('scan_range_min', 0.2)
        self.declare_parameter('scan_range_max', 5.0)

        self.declare_parameter('assoc_angle_tol', 0.26)
        self.declare_parameter('assoc_dist_tol', 0.8)

        self.declare_parameter('kf_process_noise', 1.0)
        self.declare_parameter('kf_measurement_noise', 0.05)
        self.declare_parameter('kf_mahal_gate', 9.21)

        self.declare_parameter('track_max_miss', 12)
        self.declare_parameter('track_width_penalty', 2.0)

        self.declare_parameter('confirm_min_hits', 6)
        self.declare_parameter('confirm_window', 15)

        self.declare_parameter('recovery_timeout', 5.0)
        self.declare_parameter('target_distance', 1.5)

        # read all
        trk = self.get_parameter('tracked_topic').value
        scan = self.get_parameter('scan_topic').value
        fused = self.get_parameter('fused_topic').value

        self.img_w = self.get_parameter('image_width').value
        self.focal = self.get_parameter('focal_length').value
        self.yaw_off = self.get_parameter('camera_lidar_yaw_offset').value

        self.c_gap = self.get_parameter('cluster_gap').value
        self.c_min = self.get_parameter('cluster_min_pts').value
        self.c_maxw = self.get_parameter('cluster_max_width').value
        self.r_lo = self.get_parameter('scan_range_min').value
        self.r_hi = self.get_parameter('scan_range_max').value

        self.a_tol = self.get_parameter('assoc_angle_tol').value
        self.d_tol = self.get_parameter('assoc_dist_tol').value

        self.kf_q = self.get_parameter('kf_process_noise').value
        self.kf_r = self.get_parameter('kf_measurement_noise').value
        self.mahal_gate = self.get_parameter('kf_mahal_gate').value

        self.max_miss = self.get_parameter('track_max_miss').value
        self.w_penalty = self.get_parameter('track_width_penalty').value

        self.cfm_hits = self.get_parameter('confirm_min_hits').value
        self.cfm_win = self.get_parameter('confirm_window').value

        self.rec_timeout = self.get_parameter('recovery_timeout').value
        self.target_dist = self.get_parameter('target_distance').value

        # state
        self.state = ST_IDLE
        self._cam_det = None
        self._cam_lock = False
        self._last_cam = None
        self._trk: _KFTracker | None = None
        self._rec_t0 = None
        self._rec_bearing = 0.0

        self.create_subscription(PersonDetectionArray, trk, self._cb_cam, 10)
        self.create_subscription(LaserScan, scan, self._cb_scan, 10)
        self.pub = self.create_publisher(PersonDetectionArray, fused, 10)

        self.get_logger().info(
            f'Fusion v4 (KF) ready  scan={scan}  '
            f'q={self.kf_q} r={self.kf_r} gate={self.mahal_gate}  '
            f'confirm={self.cfm_hits}/{self.cfm_win}')

    # ---- callbacks ----------------------------------------------------------

    def _cb_cam(self, msg: PersonDetectionArray):
        if msg.detections:
            self._cam_det = msg.detections[0]
            self._cam_lock = True
            self._last_cam = msg.detections[0]
        else:
            self._cam_det = None
            self._cam_lock = False

    def _cb_scan(self, msg: LaserScan):
        t = self.get_clock().now().nanoseconds * 1e-9
        clusters = _segment(
            msg.ranges, msg.angle_min, msg.angle_increment,
            self.r_lo, self.r_hi, self.c_gap, self.c_min, self.c_maxw)
        hdr = msg.header

        if self.state == ST_IDLE:
            self._s_idle(clusters, hdr, t)
        elif self.state == ST_TRACKING:
            self._s_tracking(clusters, hdr, t)
        elif self.state == ST_RECOVERING:
            self._s_recovering(clusters, hdr, t)

    # ---- state handlers -----------------------------------------------------

    def _s_idle(self, clusters, hdr, t):
        if self._cam_lock and self._cam_det is not None:
            c = self._find_assoc(clusters)
            if c is not None:
                self._trk = _KFTracker(c.cx, c.cy, c.width,
                                       self.kf_q, self.kf_r)
                self._trk._t = t
                self._trk.confirm_hits = 1
                self._trk.confirm_age = 1
            self._go(ST_TRACKING)
            self._pub_cam(hdr)
        else:
            self._pub_empty(hdr)

    def _s_tracking(self, clusters, hdr, t):
        if not self._cam_lock:
            if self._trk is not None and self._trk.alive and self._trk.confirmed:
                self._rec_bearing = self._trk.bearing
                self._trk.x[2] = 0.0
                self._trk.x[3] = 0.0
                self._rec_t0 = self.get_clock().now()
                self._go(ST_RECOVERING)
                self._s_recovering(clusters, hdr, t)
            else:
                if self._trk and not self._trk.confirmed:
                    self.get_logger().info(
                        f'Camera lost before confirmation '
                        f'({self._trk.confirm_hits}/{self.cfm_hits})')
                self._trk = None
                self._go(ST_IDLE)
                self._pub_empty(hdr)
            return

        # ---- camera still locked ----

        # 1) Predict to current time
        if self._trk is not None:
            self._trk.predict(t)

        # 2) Camera association — find cluster at camera bearing+distance
        assoc = self._find_assoc(clusters)

        # 3) Update: assoc-first, positional-fallback, NEVER both
        if assoc is not None:
            if self._trk is None:
                self._trk = _KFTracker(assoc.cx, assoc.cy, assoc.width,
                                       self.kf_q, self.kf_r)
                self._trk._t = t
            else:
                z = np.array([assoc.cx, assoc.cy])
                self._trk.update(z, assoc.width)
        elif self._trk is not None:
            matched = self._try_match(clusters)
            if not matched:
                self._trk.mark_miss()

        # 4) Confirmation logic
        if self._trk is not None:
            self._trk.confirm_age += 1

            if assoc is not None:
                self._trk.confirm_hits += 1
            else:
                self._trk.confirm_hits = max(0, self._trk.confirm_hits - 1)

            if not self._trk.confirmed:
                if self._trk.confirm_hits >= self.cfm_hits:
                    self._trk.confirmed = True
                    self.get_logger().info(
                        f'Cluster CONFIRMED after {self._trk.confirm_age} frames '
                        f'(w={self._trk.width:.2f}m d={self._trk.dist:.1f}m)')
                elif self._trk.confirm_age > self.cfm_win:
                    self.get_logger().info(
                        f'Candidate rejected '
                        f'({self._trk.confirm_hits}/{self.cfm_hits} in '
                        f'{self._trk.confirm_age} frames), retrying')
                    self._trk = None

        self._pub_cam(hdr)

    def _s_recovering(self, clusters, hdr, t):
        elapsed = (self.get_clock().now() - self._rec_t0).nanoseconds * 1e-9
        if elapsed > self.rec_timeout:
            self.get_logger().info('Recovery timeout')
            self._trk = None
            self._go(ST_IDLE)
            self._pub_empty(hdr)
            return

        if self._cam_lock and self._cam_det is not None:
            self.get_logger().info('Camera re-acquired!')
            assoc = self._find_assoc(clusters)
            if assoc is not None and self._trk is not None:
                self._trk.predict(t)
                self._trk.update(np.array([assoc.cx, assoc.cy]), assoc.width)
            self._go(ST_TRACKING)
            self._pub_cam(hdr)
            return

        # Bearing-based cluster search around last known direction
        best, best_da = None, float('inf')
        for c in clusters:
            da = abs(_adiff(c.bearing, self._rec_bearing))
            w_ratio = abs(c.width - self._trk.width) / max(self._trk.width, 0.05)
            if da < self.a_tol * 2.0 and w_ratio < 3.0:
                score = da + 0.2 * w_ratio
                if score < best_da:
                    best_da, best = score, c

        if best is not None:
            self._rec_bearing = best.bearing
            self._trk.predict(t)
            self._trk.update(np.array([best.cx, best.cy]), best.width)
        else:
            self._trk.mark_miss()

        self._pub_recovery(hdr)

    # ---- association & tracking ---------------------------------------------

    def _cam_bearing(self, px):
        return math.atan2(self.img_w / 2.0 - px, self.focal) + self.yaw_off

    def _find_assoc(self, clusters):
        """Find the cluster best matching camera bearing+distance.
        Returns the Cluster or None.  Does NOT modify tracker state."""
        if self._cam_det is None:
            return None
        cam_b = self._cam_bearing(self._cam_det.center_x)
        cam_d = self._cam_det.estimated_distance

        best, best_s = None, float('inf')
        for c in clusters:
            da = abs(_adiff(c.bearing, cam_b))
            dd = abs(c.dist - cam_d)
            if da > self.a_tol or dd > self.d_tol:
                continue
            s = da + 0.3 * dd
            if s < best_s:
                best_s, best = s, c
        return best

    def _try_match(self, clusters):
        """Mahalanobis-gated match.  Assumes predict() already called.
        Returns True if a cluster was matched and KF updated."""
        trk = self._trk
        if trk is None or not trk.alive:
            return False

        candidates = []
        for c in clusters:
            z = np.array([c.cx, c.cy])
            m2 = trk.mahalanobis_sq(z)
            if m2 < self.mahal_gate:
                w_ratio = abs(c.width - trk.width) / max(trk.width, 0.05)
                score = m2 + self.w_penalty * w_ratio
                candidates.append((c, score))

        if candidates:
            best_c, _ = min(candidates, key=lambda p: p[1])
            trk.update(np.array([best_c.cx, best_c.cy]), best_c.width)
            return True
        return False

    # ---- publishing ---------------------------------------------------------

    def _pub_cam(self, hdr):
        out = PersonDetectionArray()
        out.header = hdr
        if self._cam_det is not None:
            self._cam_det.header = hdr
            out.detections = [self._cam_det]
        self.pub.publish(out)

    def _pub_recovery(self, hdr):
        bearing = self._rec_bearing - self.yaw_off
        vx = self.img_w / 2.0 - self.focal * math.tan(
            max(-1.2, min(1.2, bearing)))
        vx = max(0.0, min(float(self.img_w), vx))

        d = PersonDetection()
        d.header = hdr
        d.center_x = float(vx)
        d.center_y = 240.0
        if self._last_cam is not None:
            d.bbox_width = self._last_cam.bbox_width
            d.bbox_height = self._last_cam.bbox_height
        else:
            d.bbox_width, d.bbox_height = 80.0, 200.0
        d.estimated_distance = float(self.target_dist)
        d.confidence = 0.0
        d.class_id = -1

        out = PersonDetectionArray()
        out.header = hdr
        out.detections = [d]
        self.pub.publish(out)

    def _pub_empty(self, hdr):
        out = PersonDetectionArray()
        out.header = hdr
        out.detections = []
        self.pub.publish(out)

    def _go(self, s):
        if s != self.state:
            self.get_logger().info(f'{_SNAME[self.state]} → {_SNAME[s]}')
            self.state = s


def main(args=None):
    rclpy.init(args=args)
    n = FusionTrackerNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
