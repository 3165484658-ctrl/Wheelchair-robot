#!/usr/bin/env python3
"""
人体跟随 launch
启动：相机 + 人体检测 + follow_controller + 可视化
注意：需要单独启动 local_costmap（或 Nav2 的 costmap 部分）用于避障
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    from ament_index_python.packages import get_package_share_directory
    pkg_dir = get_package_share_directory('person_follow')
    config_file = os.path.join(pkg_dir, 'config', 'follow_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('config_file', default_value=config_file),
        DeclareLaunchArgument('detector', default_value='person_detector_rknn_node',
                             description='person_detector_rknn_node or person_detector_node'),

        Node(
            package='person_follow',
            executable='opencv_camera_node',
            name='opencv_camera_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),
        Node(
            package='person_follow',
            executable=LaunchConfiguration('detector'),
            name=LaunchConfiguration('detector'),
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),
        Node(
            package='person_follow',
            executable='follow_controller_node',
            name='follow_controller_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),
        Node(
            package='person_follow',
            executable='detection_vis_node',
            name='detection_vis_node',
            output='screen',
            parameters=[LaunchConfiguration('config_file')],
        ),
    ])
