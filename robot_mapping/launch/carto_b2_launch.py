import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    carto_config_dir = os.path.join(
        get_package_share_directory('robot_mapping'), 'config')

    print("Cartographer config dir:", carto_config_dir)

    return LaunchDescription([
        Node(
            package='cartographer_ros',
            executable='cartographer_node',
            name='cartographer_node',
            output='screen',
            arguments=[
                f'--configuration_directory={carto_config_dir}',
                '--configuration_basename=b2_2d.lua',
                '--ros-args',
                '--log-level', 'info',
            ],
            # remappings=[
            #     ('/scan', '/scan'),
            # ],
        ),
        Node(
            package='cartographer_ros',
            executable='cartographer_occupancy_grid_node',
            name='occupancy_grid_node',
            output='screen',
            parameters=[{
                'use_sim_time': False,
            }],
        ),
    ])