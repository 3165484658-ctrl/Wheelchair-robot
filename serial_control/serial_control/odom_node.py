#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2D 里程计 EKF 融合节点（纯 NumPy 实现，便于理解卡尔曼滤波）。

订阅:
  /wheel_odom   — 轮式里程计（使用 twist.linear.x 与 twist.angular.z）
  /imu_data_raw — IMU 原始数据（使用 angular_velocity.z）

发布:
  /odom         — 融合后里程计
  TF odom → base_footprint

状态向量 x = [x, y, yaw, vx, wz]  (5 维)
  - x, y, yaw : 位姿（odom 坐标系下）
  - vx        : 车体前进线速度 (m/s)
  - wz        : 车体角速度 (rad/s)

观测量（推荐组合）:
  1. 轮速 vx        — 准确，主驱动线速度
  2. IMU wz         — 准确，主驱动角速度
  3. 轮速 wz (可选) — 打滑时可作 IMU 备份，噪声设大即可

EKF 循环:
  Predict : 用运动模型推进状态  x_k = f(x_{k-1}, dt)
  Update  : 用观测量修正状态    x_k = x_k + K * (z - H * x_k)
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster

N_STATE = 5
IDX_X, IDX_Y, IDX_YAW, IDX_VX, IDX_WZ = range(N_STATE)


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class OdometryEKF:
    """5 状态扩展卡尔曼滤波器：差速小车平面运动。"""

    def __init__(self, q_diag: np.ndarray):
        self.x = np.zeros(N_STATE)
        self.P = np.diag([0.1, 0.1, 0.5, 0.5, 0.5])
        self.Q = np.diag(q_diag)

    def predict(self, dt: float, x_offset: float = 0.0):
        """预测步：差速运动模型 + 旋转中心偏移。"""
        if dt <= 0.0:
            return

        x, y, yaw, vx, wz = self.x
        dth = wz * dt
        mid_yaw = yaw + 0.5 * dth

        dx = vx * math.cos(mid_yaw) * dt
        dy = vx * math.sin(mid_yaw) * dt

        if abs(x_offset) > 1e-6:
            rx = x + x_offset * math.cos(yaw)
            ry = y + x_offset * math.sin(yaw)
            rx_new = rx + dx
            ry_new = ry + dy
            yaw_new = normalize_angle(yaw + dth)
            x_new = rx_new - x_offset * math.cos(yaw_new)
            y_new = ry_new - x_offset * math.sin(yaw_new)
        else:
            x_new = x + dx
            y_new = y + dy
            yaw_new = normalize_angle(yaw + dth)

        self.x[IDX_X] = x_new
        self.x[IDX_Y] = y_new
        self.x[IDX_YAW] = yaw_new

        # 雅可比 F = df/dx（在更新后的 yaw 处线性化）
        c = math.cos(mid_yaw)
        s = math.sin(mid_yaw)
        F = np.eye(N_STATE)
        F[IDX_X, IDX_YAW] = -vx * s * dt
        F[IDX_X, IDX_VX] = c * dt
        F[IDX_X, IDX_WZ] = -vx * s * 0.5 * dt * dt
        F[IDX_Y, IDX_YAW] = vx * c * dt
        F[IDX_Y, IDX_VX] = s * dt
        F[IDX_Y, IDX_WZ] = vx * c * 0.5 * dt * dt
        F[IDX_YAW, IDX_WZ] = dt

        self.P = F @ self.P @ F.T + self.Q

    def update_scalar(self, z: float, obs_index: int, r: float):
        """标量观测更新（vx 或 wz）。"""
        H = np.zeros((1, N_STATE))
        H[0, obs_index] = 1.0
        z_pred = H @ self.x
        y = z - z_pred[0]
        S = H @ self.P @ H.T + r
        K = self.P @ H.T / S[0, 0]
        self.x = self.x + (K * y).ravel()
        self.x[IDX_YAW] = normalize_angle(self.x[IDX_YAW])
        self.P = (np.eye(N_STATE) - K @ H) @ self.P


class OdomEkfNode(Node):
    def __init__(self):
        super().__init__('odom_ekf_node')

        self.declare_parameter('wheel_odom_topic', '/wheel_odom')
        self.declare_parameter('imu_topic', '/imu_data_raw')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('publish_rate', 20.0)
        self.declare_parameter('x_offset', 0.325)
        self.declare_parameter('fuse_wheel_wz', True)
        self.declare_parameter('max_predict_dt', 0.2)
        self.declare_parameter('imu_bias_samples', 200)
        self.declare_parameter('bias_estimate_timeout', 5.0)
        # 观测噪声方差 R（越小越信任该传感器）
        self.declare_parameter('r_vx', 0.01)
        self.declare_parameter('r_wz_imu', 0.005)
        self.declare_parameter('r_wz_wheel', 0.08)
        # 过程噪声 Q 对角线 [x, y, yaw, vx, wz]
        self.declare_parameter('q_x', 0.01)
        self.declare_parameter('q_y', 0.01)
        self.declare_parameter('q_yaw', 0.02)
        self.declare_parameter('q_vx', 0.05)
        self.declare_parameter('q_wz', 0.02)

        wheel_topic = self.get_parameter('wheel_odom_topic').value
        imu_topic = self.get_parameter('imu_topic').value
        odom_topic = self.get_parameter('odom_topic').value
        self.publish_tf = self.get_parameter('publish_tf').value
        publish_rate = self.get_parameter('publish_rate').value
        self.x_offset = self.get_parameter('x_offset').value
        self.fuse_wheel_wz = self.get_parameter('fuse_wheel_wz').value
        self.max_predict_dt = self.get_parameter('max_predict_dt').value
        self.imu_bias_samples = self.get_parameter('imu_bias_samples').value
        self.bias_estimate_timeout = self.get_parameter('bias_estimate_timeout').value
        self.r_vx = self.get_parameter('r_vx').value
        self.r_wz_imu = self.get_parameter('r_wz_imu').value
        self.r_wz_wheel = self.get_parameter('r_wz_wheel').value

        q_diag = np.array([
            self.get_parameter('q_x').value,
            self.get_parameter('q_y').value,
            self.get_parameter('q_yaw').value,
            self.get_parameter('q_vx').value,
            self.get_parameter('q_wz').value,
        ])
        self.ekf = OdometryEKF(q_diag)

        self.last_predict_time = None
        self.initialized = False

        self.imu_bias = 0.0
        self.imu_bias_buffer = []
        self.bias_estimated = False
        self.first_imu_time = None

        self.create_subscription(Odometry, wheel_topic, self.wheel_callback, 10)
        self.create_subscription(Imu, imu_topic, self.imu_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, odom_topic, 10)
        if self.publish_tf:
            self.tf_broadcaster = TransformBroadcaster(self)

        period = 1.0 / publish_rate if publish_rate > 0.0 else 0.05
        self.create_timer(period, self.publish_timer)

        self.get_logger().info(
            f'EKF 融合启动: wheel={wheel_topic}, imu={imu_topic}, '
            f'fuse_wheel_wz={self.fuse_wheel_wz}'
        )

    def _stamp_to_sec(self, stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _predict_to(self, t_sec: float):
        if self.last_predict_time is None:
            self.last_predict_time = t_sec
            self.initialized = True
            return

        dt = t_sec - self.last_predict_time
        if dt <= 0.0:
            return
        if dt > self.max_predict_dt:
            self.get_logger().warn(f'预测步 dt={dt:.3f}s 过大，截断为 {self.max_predict_dt}s')
            dt = self.max_predict_dt

        self.ekf.predict(dt, self.x_offset)
        self.last_predict_time = t_sec

    def imu_callback(self, msg: Imu):
        raw_wz = msg.angular_velocity.z
        now = self.get_clock().now()

        if not self.bias_estimated:
            if self.first_imu_time is None:
                self.first_imu_time = now
                self.get_logger().info('估计 IMU 零偏中，请保持静止...')

            self.imu_bias_buffer.append(raw_wz)
            elapsed = (now - self.first_imu_time).nanoseconds / 1e9
            if (len(self.imu_bias_buffer) >= self.imu_bias_samples
                    or elapsed >= self.bias_estimate_timeout):
                self.imu_bias = sum(self.imu_bias_buffer) / len(self.imu_bias_buffer)
                self.bias_estimated = True
                self.get_logger().info(
                    f'IMU 零偏: {self.imu_bias:.6f} rad/s '
                    f'({len(self.imu_bias_buffer)} samples)'
                )
            return

        t_sec = self._stamp_to_sec(msg.header.stamp)
        self._predict_to(t_sec)
        wz_imu = raw_wz - self.imu_bias
        self.ekf.update_scalar(wz_imu, IDX_WZ, self.r_wz_imu)

    def wheel_callback(self, msg: Odometry):
        t_sec = self._stamp_to_sec(msg.header.stamp)
        self._predict_to(t_sec)

        vx = msg.twist.twist.linear.x
        wheel_wz = msg.twist.twist.angular.z
        self.ekf.update_scalar(vx, IDX_VX, self.r_vx)

        if self.fuse_wheel_wz:
            self.ekf.update_scalar(wheel_wz, IDX_WZ, self.r_wz_wheel)

    def publish_timer(self):
        if not self.initialized:
            return

        now = self.get_clock().now()
        self._predict_to(now.nanoseconds * 1e-9)

        x, y, yaw, vx, wz = self.ekf.x
        stamp = now.to_msg()
        q = Rotation.from_euler('z', yaw).as_quat()

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.position.x = float(x)
        odom.pose.pose.position.y = float(y)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        odom.twist.twist.linear.x = float(vx)
        odom.twist.twist.angular.z = float(wz)

        p = self.ekf.P
        odom.pose.covariance[0] = float(p[IDX_X, IDX_X])
        odom.pose.covariance[7] = float(p[IDX_Y, IDX_Y])
        odom.pose.covariance[35] = float(p[IDX_YAW, IDX_YAW])
        odom.twist.covariance[0] = float(p[IDX_VX, IDX_VX])
        odom.twist.covariance[35] = float(p[IDX_WZ, IDX_WZ])
        self.odom_pub.publish(odom)

        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = 'odom'
            t.child_frame_id = 'base_footprint'
            t.transform.translation.x = float(x)
            t.transform.translation.y = float(y)
            t.transform.rotation.x = q[0]
            t.transform.rotation.y = q[1]
            t.transform.rotation.z = q[2]
            t.transform.rotation.w = q[3]
            self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = OdomEkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
