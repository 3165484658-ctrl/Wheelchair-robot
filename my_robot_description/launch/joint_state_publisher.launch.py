from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution, TextSubstitution
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    urdf_file = PathJoinSubstitution([
        FindPackageShare('my_robot_description'),
        'urdf',
        'diff_drive_robot.urdf.xacro'
    ])

    robot_description = {'robot_description': Command([
        FindExecutable(name='xacro'),
        TextSubstitution(text=' '),
        urdf_file
    ])}

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[robot_description]
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',  # 无GUI版本
            name='joint_state_publisher',
            output='screen',
            parameters=[robot_description]
        )
    ])
