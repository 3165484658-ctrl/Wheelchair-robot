import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    amcl_pose_topic = LaunchConfiguration('amcl_pose_topic')

    declare_cmd = DeclareLaunchArgument(
        'cmd_vel_topic', default_value='/cmd_vel',
        description='底盘速度话题'
    )
    declare_amcl = DeclareLaunchArgument(
        'amcl_pose_topic', default_value='/amcl_pose',
        description='AMCL 位姿话题'
    )

    yaw_node = Node(
        package='yaw_align',
        executable='yaw_align_node',
        name='yaw_align_node',
        output='screen',
        parameters=[{
            'cmd_vel_topic': cmd_vel_topic,
            'amcl_pose_topic': amcl_pose_topic,
            'yaw_tolerance': 0.05,        # rad ≈ 2.9°
            'angular_speed': 0.4,         # rad/s 旋转角速度
            'settle_time': 2.0,           # s 每步后等待 AMCL 收敛
            'max_iterations': 30,         # 最大步进次数
            'timeout': 60.0,              # s 总超时
        }],
    )

    return LaunchDescription([declare_cmd, declare_amcl, yaw_node])
