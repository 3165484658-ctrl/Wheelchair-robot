from setuptools import find_packages, setup

package_name = 'video_face_recognition'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config',
         ['config/video_face_recognition.yaml']),
        ('share/' + package_name + '/launch',
         ['launch/video_face_recognition.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ztl',
    maintainer_email='ztl@todo.todo',
    description='Video face recognition using dlib',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'face_collect = video_face_recognition.face_collect_node:main',
            'face_train   = video_face_recognition.face_train_node:main',
            'face_recog   = video_face_recognition.face_recog_node:main',
            'face_align   = video_face_recognition.face_align_node:main',
        ],
    },
)
