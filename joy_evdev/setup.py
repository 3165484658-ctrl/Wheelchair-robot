import os
from glob import glob
from setuptools import setup

package_name = 'joy_evdev'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='Joystick driver using evdev',
    license='MIT',
    entry_points={
        'console_scripts': [
            'joy_node = joy_evdev.joy_node:main',
            'teleop_node = joy_evdev.teleop_node:main',
            'joy_button = joy_evdev.joy_button:main',
        ],
    },
)
