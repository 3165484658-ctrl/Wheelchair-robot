#!/usr/bin/env python3
"""
Person tracker launch file.

Usage:
  # 检测 + 锁定 + 融合 + 可视化（不启动跟随控制）
  ros2 launch person_tracker tracker.launch.py

  # 完整启动（加上 cmd_vel 跟随控制）
  ros2 launch person_tracker tracker.launch.py enable_follow:=true

  # 不启动融合节点（纯相机模式）
  ros2 launch person_tracker tracker.launch.py enable_fusion:=false

  # 启用人脸验证
  ros2 launch person_tracker tracker.launch.py enable_face_verify:=true
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    from ament_index_python.packages import get_package_share_directory
    pkg_dir = get_package_share_directory('person_tracker')
    config = os.path.join(pkg_dir, 'config', 'tracker_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=config),
        DeclareLaunchArgument('enable_follow', default_value='false'),
        DeclareLaunchArgument('enable_fusion', default_value='true'),
        DeclareLaunchArgument('enable_face_verify', default_value='false'),

        # Camera
        Node(
            package='person_tracker',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),

        # RKNN YOLOv8 detector
        Node(
            package='person_tracker',
            executable='rknn_detector_node',
            name='rknn_detector_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),

        # Face verification filter (optional, sits between detector and lock)
        Node(
            package='person_tracker',
            executable='face_verify_node',
            name='face_verify_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
            condition=IfCondition(LaunchConfiguration('enable_face_verify')),
        ),

        # Person lock-on tracker (camera only)
        Node(
            package='person_tracker',
            executable='person_lock_node',
            name='person_lock_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),

        # Camera-LiDAR fusion tracker
        Node(
            package='person_tracker',
            executable='fusion_tracker_node',
            name='fusion_tracker_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
            condition=IfCondition(LaunchConfiguration('enable_fusion')),
        ),

        # Visualization
        Node(
            package='person_tracker',
            executable='tracker_vis_node',
            name='tracker_vis_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),

        # Follow controller (optional)
        Node(
            package='person_tracker',
            executable='follow_cmd_node',
            name='follow_cmd_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
            condition=IfCondition(LaunchConfiguration('enable_follow')),
        ),
    ])
