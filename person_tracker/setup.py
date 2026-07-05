from setuptools import find_packages, setup

package_name = 'person_tracker'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/tracker_params.yaml', 'config/ekf_imu.yaml']),
        ('share/' + package_name + '/launch', ['launch/tracker.launch.py', 'launch/onepoint.launch.py', 'launch/ekf_imu.launch.py']),
    ],
    install_requires=['setuptools', 'opencv-python', 'numpy'],
    zip_safe=True,
    maintainer='ztl',
    maintainer_email='ztl@todo.todo',
    description='Person detection and lock-on tracking using RKNN YOLOv8 on RK3588',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_node = person_tracker.camera_node:main',
            'rknn_detector_node = person_tracker.rknn_detector_node:main',
            'person_lock_node = person_tracker.person_lock_node:main',
            'tracker_vis_node = person_tracker.tracker_vis_node:main',
            'fusion_tracker_node = person_tracker.fusion_tracker_node:main',
            'follow_cmd_node = person_tracker.follow_cmd_node:main',
            'face_verify_node = person_tracker.face_verify_node:main',
            'onepoint_controller_node = person_tracker.onepoint_controller_node:main',
            'align_debug = person_tracker.align_debug:main',
            'bedface = person_tracker.bedface:main',
            'toilet_face = person_tracker.toilet_face:main',
            'aruco_face_node = person_tracker.aruco_face_node:main',
            'nav_and_align = person_tracker.nav_and_align:main',
        ],
    },
)
