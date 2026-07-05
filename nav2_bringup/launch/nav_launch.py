from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.actions import ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.substitutions import PythonExpression
def generate_launch_description():
    map_id_arg = DeclareLaunchArgument(
        'map_id',
        default_value='15.yaml',
        description='µØÍ¼ÎÄ¼þÃû£¬´øÀ©Õ¹Ãû£¬ÀýÈç 11.yaml'
    )

    map_id = LaunchConfiguration('map_id')

    map_dir = '/home/ztl/ros2_ws/src/robot_mapping/map'

    map_yaml_path = PathJoinSubstitution([
        map_dir,
        PythonExpression(["'", map_id, ".yaml'"])
    ])

    amcl_params_file = '/home/ztl/ros2_ws/src/nav2_bringup/config/amcl.yaml'
    nav2_params_file = '/home/ztl/ros2_ws/src/nav2_bringup/config/nav2_params4.yaml'

    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{'yaml_filename': map_yaml_path, 'use_sim_time': False}]
    )
    keepout_process = ExecuteProcess(
        cmd=['ros2', 'run', 'b2_nav', 'keepout3', map_id, '1'],
        output='screen'
    )
    amcl_node = Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        parameters=[amcl_params_file, {'use_sim_time': False}],
    )

    planner_server_node = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        output='screen',
        parameters=[nav2_params_file, {'use_sim_time': False}],
    )

    controller_server_node = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        output='screen',
        parameters=[nav2_params_file, {'use_sim_time': False}],
    )

    behavior_server_node = Node(
        package='nav2_behaviors',
        executable='behavior_server',
        name='behavior_server',
        output='screen',
        parameters=[nav2_params_file, {'use_sim_time': False}],
    )

    bt_navigator_node = Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        output='screen',
        parameters=[nav2_params_file, {'use_sim_time': False}],
    )

    lifecycle_manager_localization_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'autostart': True,
            'node_names': ['map_server', 'amcl']
        }]
    )

    lifecycle_manager_navigation_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'autostart': True,
            'node_names': [
                'planner_server',
                'controller_server',
                'behavior_server',
                'bt_navigator'
            ]
        }]
    )

    return LaunchDescription([
        map_id_arg,
        map_server_node,
        amcl_node,
        planner_server_node,
        controller_server_node,
        behavior_server_node,
        bt_navigator_node,
        lifecycle_manager_localization_node,
        lifecycle_manager_navigation_node,
        keepout_process
    ])
