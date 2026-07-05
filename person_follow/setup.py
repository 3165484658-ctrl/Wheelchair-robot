from setuptools import find_packages, setup

package_name = 'person_follow'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/follow_params.yaml']),
        ('share/' + package_name + '/launch', ['launch/follow.launch.py']),
    ],
    install_requires=['setuptools', 'opencv-python', 'numpy'],
    zip_safe=True,
    maintainer='ztl',
    maintainer_email='ztl@todo.todo',
    description='Person following with obstacle avoidance',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'opencv_camera_node = person_follow.opencv_camera_node:main',
            'person_detector_node = person_follow.person_detector_node:main',
            'person_detector_rknn_node = person_follow.person_detector_rknn_node:main',
            'detection_vis_node = person_follow.detection_vis_node:main',
            'image_view_node = person_follow.image_view_node:main',
            'follow_controller_node = person_follow.follow_controller_node:main',
        ],
    },
)
