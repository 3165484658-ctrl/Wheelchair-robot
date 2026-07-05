#!/usr/bin/env python3
"""
onepoint launch：复用 tracker 节点（相机/RKNN/人脸验证/人体锁定）
              + onepoint 控制节点（NAV → 旋转 → 人脸对齐 → 后退）

Usage:
  ros2 launch person_tracker onepoint.launch.py \
      target_x:=2.814 target_y:=1.1 target_yaw_deg:=114.6
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('person_tracker')
    config = os.path.join(pkg_dir, 'config', 'tracker_params.yaml')

    return LaunchDescription([
        # ══════════ 导航目标 ══════════
        DeclareLaunchArgument('target_x',       default_value='0.0'),
        DeclareLaunchArgument('target_y',       default_value='0.0'),
        DeclareLaunchArgument('target_yaw_deg', default_value='0.0'),

        # ══════════ 相机 ══════════
        Node(
            package='person_tracker',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[config],
        ),

        # ══════════ RKNN YOLO 检测 ══════════
        Node(
            package='person_tracker',
            executable='rknn_detector_node',
            name='rknn_detector_node',
            output='screen',
            parameters=[config],
        ),

        # ══════════ 人脸验证 ══════════
        Node(
            package='person_tracker',
            executable='face_verify_node',
            name='face_verify_node',
            output='screen',
            parameters=[config],
        ),

        # ══════════ 人体锁定 ══════════
        Node(
            package='person_tracker',
            executable='person_lock_node',
            name='person_lock_node',
            output='screen',
            parameters=[config],
        ),

        # ══════════ 可视化（可选） ══════════
        Node(
            package='person_tracker',
            executable='tracker_vis_node',
            name='tracker_vis_node',
            output='screen',
            parameters=[config],
        ),

        # ══════════ onepoint 控制节点（延迟 1s 等检测链路起来） ══════════
        TimerAction(
            period=1.0,
            actions=[
                Node(
                    package='person_tracker',
                    executable='onepoint_controller_node',
                    name='onepoint_controller_node',
                    output='screen',
                    parameters=[
                        config,
                        {'target_x': LaunchConfiguration('target_x'),
                         'target_y': LaunchConfiguration('target_y'),
                         'target_yaw_deg': LaunchConfiguration('target_yaw_deg')},
                    ],
                ),
            ],
        ),
    ])
