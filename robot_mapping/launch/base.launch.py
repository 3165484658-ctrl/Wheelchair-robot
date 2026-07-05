from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

def generate_launch_description():
    joint_state_publisher_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'launch',
                'joint_state_publisher.launch.py'
            ])
        ])
    )

    uart_lidar_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('bluesea2'),
                'launch',
                'uart_lidar.launch'
            ])
        ])
    )
    
    yaw_align_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('yaw_align_server'),
                'launch',
                'yaw_align.launch.py'
            ])
        ])
    )
    mu_driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('imu_driver_py'),
                'launch',
                'mu_driver.launch.py'
            ])
        ])
    )

    teleop_joy = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('joy_evdev'),
                'launch',
                'teleop_joy.launch.py'
            ])
        ])
    )

    odom_publisher = Node(
        package='serial_control',
        executable='odom_publisher',
        name='odom_publisher',
        output='screen'
    )

    motor_controller_node = Node(
        package='serial_control',
        executable='motor_controller_node',
        name='motor_controller_node',
        output='screen'
    )

    odom_node = Node(
        package='serial_control',
        executable='odom_node',
        name='odom_node',
        output='screen',
        parameters=[{
            'wheel_odom_topic': '/wheel_odom',
            'imu_topic': '/imu_data_raw',
            'odom_topic': '/odom',
            'publish_tf': True,
            'publish_rate': 20.0,
            'x_offset': 0.325,
            'fuse_wheel_wz': True,
            'r_vx': 0.01,
            'r_wz_imu': 0.005,
            'r_wz_wheel': 0.08,
            }],
        )

    return LaunchDescription([
        odom_publisher,
#        motor_controller_node,
        joint_state_publisher_launch,
        uart_lidar_launch,
        odom_node,
        mu_driver_launch,
        teleop_joy,
        yaw_align_server,
    ])
