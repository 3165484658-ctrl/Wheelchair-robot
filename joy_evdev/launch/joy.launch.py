from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    device_arg = DeclareLaunchArgument(
        'device', default_value='',
        description='Joystick device path, e.g. /dev/input/eventX')

    return LaunchDescription([
        device_arg,
        Node(
            package='joy_evdev',
            executable='joy_node',
            name='joy_node',
            parameters=[{
                'device': LaunchConfiguration('device'),
                'deadzone': 0.05,
                'autorepeat_rate': 0.0,
            }],
            output='screen',
        ),
    ])
