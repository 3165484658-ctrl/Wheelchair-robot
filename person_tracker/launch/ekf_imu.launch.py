#!/usr/bin/env python3
"""
robot_localization EKF IMU + 轮式里程计融合 Launch 文件。

独立启动 EKF 融合，只依赖 /odom 和 /imu_data_raw 话题。

Usage:
  ros2 launch person_tracker ekf_imu.launch.py
  ros2 launch person_tracker ekf_imu.launch.py odom_topic:=/wheel_odom imu_topic:=/imu/data
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    from ament_index_python.packages import get_package_share_directory

    pkg_dir = get_package_share_directory('person_tracker')
    ekf_config = os.path.join(pkg_dir, 'config', 'ekf_imu.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('odom_topic', default_value='/odom',
                              description='Wheel odometry topic name'),
        DeclareLaunchArgument('imu_topic', default_value='/imu_data_raw',
                              description='IMU data topic name'),
        DeclareLaunchArgument('publish_tf', default_value='true',
                              description='Whether EKF publishes odom→base_link TF'),

        # robot_localization EKF：融合 /odom + /imu_data_raw → 发布 odom→base_link TF
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[ekf_config, {
                'odom0': LaunchConfiguration('odom_topic'),
                'imu0': LaunchConfiguration('imu_topic'),
                'publish_tf': LaunchConfiguration('publish_tf'),
            }],
            remappings=[('/odometry/filtered', '/odom')],
        ),
    ])
