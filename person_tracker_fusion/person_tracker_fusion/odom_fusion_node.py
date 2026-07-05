#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple wheel + IMU odometry fusion node.

Subscribes:
  - /wheel_odom  (nav_msgs/Odometry): raw wheel odometry, uses vx
  - /imu_data_raw (sensor_msgs/Imu): IMU raw data, uses angular_velocity.z

Publishes:
  - /odom (nav_msgs/Odometry): fused odometry
  - TF: odom -> base_footprint

Fusion strategy:
  - Linear velocity vx comes from wheel odometry.
  - Angular velocity wz comes from IMU gyro z (with startup bias estimate).
  - x, y, theta are integrated directly.
  - Optionally, wheel odometry yaw can slowly correct long-term IMU drift.
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from scipy.spatial.transform import Rotation
import math


class OdomFusionNode(Node):
    def __init__(self):
        super().__init__('odom_fusion_node')

        # ---------- parameters ----------
        self.declare_parameter('wheel_odom_topic', '/wheel_odom')
        self.declare_parameter('imu_topic', '/imu_data_raw')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('imu_bias_samples', 200)          # startup bias samples
        self.declare_parameter('bias_estimate_timeout', 5.0)     # max seconds to wait for bias samples
        self.declare_parameter('use_wheel_theta_correction', False)
        self.declare_parameter('wheel_theta_gain', 0.005)        # slow correction gain
        self.declare_parameter('static_threshold', 0.05)         # m/s, below this is considered static

        wheel_topic = self.get_parameter('wheel_odom_topic').value
        imu_topic = self.get_parameter('imu_topic').value
        self.publish_tf = self.get_parameter('publish_tf').value
        self.imu_bias_samples = self.get_parameter('imu_bias_samples').value
        self.bias_estimate_timeout = self.get_parameter('bias_estimate_timeout').value
        self.use_wheel_theta_correction = self.get_parameter('use_wheel_theta_correction').value
        self.wheel_theta_gain = self.get_parameter('wheel_theta_gain').value
        self.static_threshold = self.get_parameter('static_threshold').value

        # ---------- state ----------
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.last_time = self.get_clock().now()

        self.vx = 0.0
        self.wz_imu = 0.0
        self.wz_wheel = 0.0

        # IMU bias estimation
        self.imu_bias = 0.0
        self.imu_bias_buffer = []
        self.bias_estimated = False
        self.first_imu_time = None

        # ---------- ROS interfaces ----------
        self.create_subscription(Odometry, wheel_topic, self.wheel_callback, 10)
        self.create_subscription(Imu, imu_topic, self.imu_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        if self.publish_tf:
            self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info(
            'odom_fusion_node started: fusing wheel_odom vx + IMU gyro z'
        )

    # ---------- callbacks ----------
    def wheel_callback(self, msg: Odometry):
        """Cache latest wheel linear velocity and optionally use wheel yaw."""
        self.vx = msg.twist.twist.linear.x
        self.wz_wheel = msg.twist.twist.angular.z
        self.get_logger().debug(
            f'[wheel_odom] vx={self.vx:.4f} wz={self.wz_wheel:.4f}'
        )

        if self.use_wheel_theta_correction:
            wheel_th = self.yaw_from_quaternion(msg.pose.pose.orientation)
            err = self.normalize_angle(wheel_th - self.th)
            self.th += self.wheel_theta_gain * err
            self.th = self.normalize_angle(self.th)

    def imu_callback(self, msg: Imu):
        raw_wz = msg.angular_velocity.z
        now = self.get_clock().now()

        # ---------- bias estimation at startup ----------
        if not self.bias_estimated:
            if self.first_imu_time is None:
                self.first_imu_time = now
                self.get_logger().info('Estimating IMU bias, keep robot still...')

            # Collect samples; prefer collecting while robot is static,
            # but we don't know vx yet at very first samples.
            self.imu_bias_buffer.append(raw_wz)
            elapsed = (now - self.first_imu_time).nanoseconds / 1e9

            if len(self.imu_bias_buffer) % 50 == 0:
                self.get_logger().info(
                    f'IMU bias collecting: {len(self.imu_bias_buffer)}/'
                    f'{self.imu_bias_samples} samples, elapsed={elapsed:.1f}s'
                )

            if (len(self.imu_bias_buffer) >= self.imu_bias_samples
                    or elapsed >= self.bias_estimate_timeout):
                self.imu_bias = sum(self.imu_bias_buffer) / len(self.imu_bias_buffer)
                self.bias_estimated = True
                self.get_logger().info(
                    f'IMU bias estimated: {self.imu_bias:.6f} rad/s '
                    f'({len(self.imu_bias_buffer)} samples)'
                )
                self.last_time = now
            return

        # ---------- integrate ----------
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now

        if dt <= 0.0 or dt > 0.1:
            self.get_logger().warn(
                f'[integrate] dt={dt:.4f} out of range, skipping integration'
            )
            return

        self.wz_imu = raw_wz - self.imu_bias

        dth = self.wz_imu * dt
        self.th += dth
        self.th = self.normalize_angle(self.th)

        dx = self.vx * math.cos(self.th + dth / 2.0) * dt
        dy = self.vx * math.sin(self.th + dth / 2.0) * dt
        self.x += dx
        self.y += dy

        self.get_logger().debug(
            f'[integrate] dt={dt:.4f} vx={self.vx:.4f} wz={self.wz_imu:.4f} '
            f'dx={dx:.6f} x={self.x:.4f} y={self.y:.4f} th={self.th:.4f}'
        )

        self.publish_odom(now)

    # ---------- publish ----------
    def publish_odom(self, now):
        q = Rotation.from_euler('z', self.th).as_quat()

        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        odom.twist.twist.linear.x = self.vx
        odom.twist.twist.angular.z = self.wz_imu
        # typical covariances for fused odometry
        odom.pose.covariance[0] = 0.01
        odom.pose.covariance[7] = 0.01
        odom.pose.covariance[35] = 0.02
        odom.twist.covariance[0] = 0.01
        odom.twist.covariance[35] = 0.02
        self.odom_pub.publish(odom)

        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp = now.to_msg()
            t.header.frame_id = 'odom'
            t.child_frame_id = 'base_footprint'
            t.transform.translation.x = self.x
            t.transform.translation.y = self.y
            t.transform.rotation.x = q[0]
            t.transform.rotation.y = q[1]
            t.transform.rotation.z = q[2]
            t.transform.rotation.w = q[3]
            self.tf_broadcaster.sendTransform(t)

    # ---------- utilities ----------
    @staticmethod
    def yaw_from_quaternion(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def normalize_angle(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = OdomFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
