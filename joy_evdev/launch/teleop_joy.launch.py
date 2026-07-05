from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """
    Launch joy_evdev + teleop_node + odom_publisher.

    Joystick (DragonRise arcade stick) mapping:
      axes[0] +1/-1  -> forward/backward   linear  0.14 m/s
      axes[1] -1/+1  -> left/right         angular 0.3 rad/s
      button[0]      -> toggle Y1+Y2 relay (press 1: on, press 2: off, ...)
      button[1]      -> Y1 ON + Y2 OFF (each press)

    NOTE: relay control is handled inside odom_publisher (it already owns
    /dev/ttyS3), so there is no separate relay_node here.
    """
    return LaunchDescription([
        # joy node (reads the gamepad, publishes /joy)
        Node(
            package='joy_evdev',
            executable='joy_node',
            name='joy_node',
            parameters=[{
                'deadzone': 0.05,
                'autorepeat_rate': 20.0,   # 20Hz 持续发布, 即使摇杆静止
            }],
            output='screen',
        ),
        # teleop (joystick axes -> /cmd_vel)
        Node(
            package='joy_evdev',
            executable='teleop_node',
            name='teleop_node',
            parameters=[{
                'linear_speed': 0.14,
                'angular_speed': 0.3,
                'axis_linear': 0,
                'axis_angular': 1,
                'deadzone': 0.5,
            }],
            remappings=[('cmd_vel', 'cmd_vel')],
            output='screen',
        ),
        # odom_publisher (owns /dev/ttyS3: motor control + relay control)
        # Node(
        #     package='person_tracker',
        #     executable='odom_publisher',
        #     name='unified_driver_node',
        #     output='screen',
        # ),
    ])
