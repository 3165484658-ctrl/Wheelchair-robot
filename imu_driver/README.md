# IMU Driver - ROS2 Humble 版本

## 概述
这是基于原 ROS1 `imu` 包移植到 **ROS2 Humble** 的 IM948 IMU 传感器驱动包。

- **传感器**: IM948 惯性导航模块
- **通信方式**: 串口 (UART)
- **发布话题**: `imu_data_raw` (sensor_msgs/Imu)
- **订阅话题**: `imuSendCmd` (std_msgs/String, 用于发送控制指令)

## 与原 ROS1 版本的对比

| 项目 | ROS1 (原版) | ROS2 (本版) |
|------|------------|-------------|
| 构建系统 | catkin | ament_cmake |
| package.xml | format 2 | format 3 |
| 节点库 | roscpp | rclcpp |
| 坐标系 | tf | 直接设置 frame_id |
| 消息路径 | sensor_msgs/Imu.h | sensor_msgs/msg/imu.hpp |
| Launch | XML | Python |
| 参数 | 硬编码 | 可配置参数 |
| 库链接 | `im948_CMD` | `im948_CMD` (shared lib) |
| 串口库 | `serial/serial.h` | `serial/serial.h` (相同) |

## 构建

```bash
cd imu_ros2_ws
colcon build --packages-select imu_driver
source install/setup.bash
```

## 运行

### 使用默认参数
```bash
ros2 launch imu_driver imu_driver.launch.py
```

### 自定义串口
```bash
ros2 launch imu_driver imu_driver.launch.py port:=/dev/ttyUSB1 baudrate:=115200
```

### 直接运行节点
```bash
ros2 run imu_driver imu_driver_node --ros-args -p port:=/dev/ttyUSB0 -p baudrate:=115200
```

## 话题

### 发布
- `/imu_data_raw` (`sensor_msgs/Imu`): IMU 数据
  - `linear_acceleration`: 含重力的加速度 (m/s^2)
  - `angular_velocity`: 角速度 (rad/s)
  - `orientation`: 四元数姿态

### 订阅
- `/imuSendCmd` (`std_msgs/String`): 发送控制命令
  - `1`: 睡眠传感器
  - `2`: 唤醒传感器
  - `3`: 关闭主动上报
  - `4`: 开启主动上报
  - `5`: 获取一次订阅数据
  - 更多命令见 `im948_test()` 函数

## 文件结构

```
imu_ros2_ws/
└── src/
    └── imu_driver/
        ├── CMakeLists.txt
        ├── package.xml
        ├── include/
        │   └── imu_driver/
        │       └── im948_CMD.h          # IM948 协议头文件
        ├── src/
        │   ├── im948_CMD.cpp            # 协议实现 (串口组包/解包/数据解析)
        │   └── imu_driver_node.cpp      # ROS2 节点主程序
        └── launch/
            └── imu_driver.launch.py     # Launch 文件
```

## 注意事项

1. 确保用户有串口权限: `sudo usermod -a -G dialout $USER`
2. 传感器上电后会自动开始上报数据，需要先配置参数
3. 传感器支持的功能订阅标识 (`Cmd_ReportTag`):
   - `0x0002`: 含重力加速度
   - `0x0004`: 角速度
   - `0x0020`: 四元数
   - `0x0026`: 上述三项组合
4. 首次使用可能需要校准 (见 `im948_test()` 中的校准命令)
