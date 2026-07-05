# Person Follow - 人体跟随

人体跟随 + 避障，纯 ROS2 节点实现。

## 流程概览

```
相机 /image_raw → person_detector_node → /person_detections
                                              ↓
local_costmap ─────────────→ follow_controller_node → /cmd_vel → 底盘
```

## 包结构

- **person_follow_msgs**: 自定义消息 `PersonDetection`, `PersonDetectionArray`
- **person_follow**: 节点和 launch
  - `person_detector_node`: 人体检测（当前为 OpenCV HOG，可替换 RKNN+YOLOv8）
  - `follow_controller_node`: 跟人控制 + costmap 避障

## 实现步骤

### 步骤 1：编译

```bash
cd ~/ros2_ws  # 或 y:\ros2_ws
colcon build --packages-select person_follow_msgs person_follow
source install/setup.bash
```

### 步骤 2：启动 costmap（避障需要）

跟随时需要 local_costmap 提供障碍信息。可以：

- 只启动 costmap 相关节点（不启动 planner/controller）
- 或使用你现有的 Nav2 bringup，但关闭 navigation 的 goal，只保留 costmap

### 步骤 3：启动相机

确保相机发布 `/camera/image_raw`。

### 步骤 4：启动跟随

```bash
ros2 launch person_follow follow.launch.py
```

### 步骤 5：标定与调参

1. **focal_length**：根据相机标定修改 `config/follow_params.yaml` 中的 `focal_length`，用于距离估计
2. **image_width/height**：与相机分辨率一致
3. **target_distance**：目标跟随时距人的距离（米）
4. **max_linear_vel / max_angular_vel**：最大线速度和角速度

## 使用 RKNN + YOLOv8（NPU 加速）

默认使用 HOG。若要 RKNN 加速：

```bash
ros2 launch person_follow follow.launch.py detector:=person_detector_rknn_node
```

### 获取 yolov8.rknn（直接下载，无需自己转换）

```bash
cd ~/ros2_ws/src/person_follow/scripts
chmod +x download_yolov8_rknn.sh
./download_yolov8_rknn.sh
```

脚本从 Radxa 官方 release 下载 deb 并提取模型到 `person_follow/model/`。  
修改 `config/follow_params.yaml` 中 `model_path` 为实际路径。

**板子需安装**：
1. `pip3 install rknn-toolkit-lite2`
2. RKNN 运行时库（若报 "Can not find dynamic library"）：
   ```bash
   cd ~/ros2_ws/src/person_follow/scripts
   chmod +x install_rknn_runtime.sh
   sudo ./install_rknn_runtime.sh
   ```

## 后续优化

- 增加人丢失时的 Spin 搜索行为
- 与 Nav2 做模式切换（导航 ↔ 跟随）
