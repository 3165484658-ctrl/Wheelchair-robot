import os

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # 默认参数文件
    default_params_file = os.path.join(
        get_package_share_directory('nav2_bringup'),
        'params',
        'nav2_params.yaml'
    )

    # bt_navigator自定义参数文件
    bt_navigator_params_file = '/home/ztl/ros2_ws/src/nav2_custom/config/bt_navigator.yaml'

    use_sim_time = False

    nav2_nodes = []

    nav2_nodes.append(Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[default_params_file, {'use_sim_time': use_sim_time}],
        arguments=['--ros-args', '--log-level', 'info']
    ))

    nav2_nodes.append(Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        parameters=[default_params_file, {'use_sim_time': use_sim_time}],
        arguments=['--ros-args', '--log-level', 'info']
    ))

    nav2_nodes.append(Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        output='screen',
        parameters=[default_params_file, {'use_sim_time': use_sim_time}],
        arguments=['--ros-args', '--log-level', 'info']
    ))

    nav2_nodes.append(Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        output='screen',
        parameters=[default_params_file, {'use_sim_time': use_sim_time}],
        arguments=['--ros-args', '--log-level', 'info']
    ))

    # bt_navigator单独加载自定义参数文件
    nav2_nodes.append(Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        output='screen',
        parameters=[bt_navigator_params_file, {'use_sim_time': use_sim_time}],
        arguments=['--ros-args', '--log-level', 'info']
    ))

    lifecycle_nodes = ['map_server', 'amcl', 'planner_server', 'controller_server', 'bt_navigator']

    lifecycle_manager_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'autostart': True,
            'node_names': lifecycle_nodes
        }]
    )

    nav2_nodes.append(lifecycle_manager_node)

    return LaunchDescription(nav2_nodes)
