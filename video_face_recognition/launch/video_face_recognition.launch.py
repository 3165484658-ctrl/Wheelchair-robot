from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target_x', default_value='0.0'),
        DeclareLaunchArgument('target_y', default_value='0.0'),
        DeclareLaunchArgument('target_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('target_id', default_value='1'),
        DeclareLaunchArgument('tolerance', default_value='0.5'),
        DeclareLaunchArgument('camera', default_value='/dev/tracker_cam'),
        DeclareLaunchArgument('show_window', default_value='true'),
        Node(
            package='video_face_recognition',
            executable='face_align',
            name='face_align',
            parameters=[{
                'target_x': LaunchConfiguration('target_x'),
                'target_y': LaunchConfiguration('target_y'),
                'target_yaw_deg': LaunchConfiguration('target_yaw_deg'),
                'target_id': LaunchConfiguration('target_id'),
                'tolerance': LaunchConfiguration('tolerance'),
                'camera': LaunchConfiguration('camera'),
                'show_window': LaunchConfiguration('show_window'),
            }],
            output='screen',
        ),
    ])
