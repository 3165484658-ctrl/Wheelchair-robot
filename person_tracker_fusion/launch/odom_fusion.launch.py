from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='person_tracker_fusion',
            executable='odom_fusion_node',
            name='odom_fusion_node',
            output='screen',
            parameters=[{
                'wheel_odom_topic': '/wheel_odom',
                'imu_topic': '/imu_data_raw',
                'publish_tf': True,
                'imu_bias_samples': 200,
                'use_wheel_theta_correction': False,
                'wheel_theta_gain': 0.005,
            }],
            arguments=['--ros-args', '--log-level', 'debug']
        ),
    ])
