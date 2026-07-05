#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Launch yaw_align_server 节点。"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument('map_frame', default_value='map'),
        DeclareLaunchArgument('robot_frame', default_value='rot_center_link'),
        DeclareLaunchArgument('align_angular_speed', default_value='0.4'),
        DeclareLaunchArgument('align_slow_speed', default_value='0.3'),
        DeclareLaunchArgument('min_angular_speed', default_value='0.3'),
        DeclareLaunchArgument('yaw_tolerance', default_value='0.1396'),

        Node(
            package='yaw_align_server',
            executable='yaw_align_server',
            name='yaw_align_server',
            output='screen',
            parameters=[{
                'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
                'map_frame': LaunchConfiguration('map_frame'),
                'robot_frame': LaunchConfiguration('robot_frame'),
                'align_angular_speed': LaunchConfiguration('align_angular_speed'),
                'align_slow_speed': LaunchConfiguration('align_slow_speed'),
                'min_angular_speed': LaunchConfiguration('min_angular_speed'),
                'yaw_tolerance': LaunchConfiguration('yaw_tolerance'),
            }],
        ),
    ])
