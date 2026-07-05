import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

def generate_launch_description():
    map_save_path = '/home/ztl/ros2_ws/src/robot_mapping/map/'

    map_file_name_arg = DeclareLaunchArgument(
        'map_file_name',
        default_value='16',
        description='Map file name to save'
    )
    map_file_name = LaunchConfiguration('map_file_name')

    make_dir = ExecuteProcess(
        cmd=['mkdir', '-p', map_save_path],
        shell=True
    )

    map_file_path = PathJoinSubstitution([map_save_path, map_file_name])

    map_saver_node = Node(
        package='nav2_map_server',
        executable='map_saver_cli',
        name='map_saver',
        output='screen',
        arguments=['-f', map_file_path]
    )

    return LaunchDescription([
        map_file_name_arg,
        make_dir,
        map_saver_node,
    ])
