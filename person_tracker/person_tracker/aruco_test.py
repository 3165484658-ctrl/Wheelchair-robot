#!/usr/bin/env python3
"""
ArUco 码检测测试（纯终端，无 GUI）
  python3 aruco_test.py          # 跟踪 ID=0 位姿
  python3 aruco_test.py --gen    # 生成 DICT_6X6_250 ID=0 的 PNG 图片
  python3 aruco_test.py --scan   # 扫描模式：列出检测到的所有 ID
  python3 aruco_test.py --find   # 字典查找：自动匹配你打印的码是哪种字典
  python3 aruco_test.py --align  # 对码模式：6秒采集最频位置，输出转角后退出
"""
import cv2
import numpy as np
import math
import signal
import sys
import time
import threading

# ROS2 延迟导入，仅跟踪模式需要
_rclpy = None
_TransformStamped = None
_TransformBroadcaster = None
_Header = None
_Duration = None
_executor_and_thread = None

# ── 参数 ──
VIDEO_DEV = '/dev/tracker_cam3'
IMAGE_W = 640
IMAGE_H = 480
MARKER_SIZE = 0.05            # 码的真实边长（米）
ARUCO_DICT = cv2.aruco.DICT_6X6_250
MARKER_ID = 0                 # 只关注这个ID；scan 模式设为 None

# 坐标系模式：
#   'camera' → OpenCV原始 (Z前/X右/Y下)
#   'robot'  → 机器人常用 (X前/Y左/Z上)
FRAME_MODE = 'robot'

# 相机系 → 机器人系 旋转矩阵
R_CAM2ROBOT = np.array([
    [0, 0, 1],   # X_robot = Z_cam
    [-1, 0, 0],   # Y_robot = -X_cam
    [0, -1, 0],   # Z_robot = -Y_cam
], dtype=np.float64)

# 码自身坐标系的旋转修正（欧拉角：绕 X, Y, Z 轴旋转，单位：度）
# 如果码的 X/Z 轴反了，试试：MARKER_FIX_ROLL=0, MARKER_FIX_PITCH=90, MARKER_FIX_YAW=0
MARKER_FIX_ROLL  = 0.0    # 绕 X 轴
MARKER_FIX_PITCH = 90.0    # 绕 Y 轴
MARKER_FIX_YAW   = -90.0  # 绕 Z 轴（顺时针）

# ── 相机标定 ──
CAMERA_MATRIX = np.array([
    [511.123508, 0.0, 352.635027],
    [0.0, 513.018152, 233.036335],
    [0.0, 0.0, 1.0]
], dtype=np.float32)
DIST_COEFFS = np.array([0.132723, -0.174722, 0.003834, 0.002494, 0.0], dtype=np.float32)

# 全局变量：用于 Ctrl+C 时保存帧
_last_frame = None
_frame_count = 0
_last_print_time = 0


def rotation_matrix_to_quaternion(R):
    """旋转矩阵 → 四元数 [x, y, z, w] (ROS 顺序)"""
    trace = R[0,0] + R[1,1] + R[2,2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = s / 4.0
        x = (R[2,1] - R[1,2]) / s
        y = (R[0,2] - R[2,0]) / s
        z = (R[1,0] - R[0,1]) / s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
        w = (R[2,1] - R[1,2]) / s
        x = s / 4.0
        y = (R[0,1] + R[1,0]) / s
        z = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
        w = (R[0,2] - R[2,0]) / s
        x = (R[0,1] + R[1,0]) / s
        y = s / 4.0
        z = (R[1,2] + R[2,1]) / s
    else:
        s = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
        w = (R[1,0] - R[0,1]) / s
        x = (R[0,2] + R[2,0]) / s
        y = (R[1,2] + R[2,1]) / s
        z = s / 4.0
    return x, y, z, w


def _init_ros2():
    """延迟初始化 ROS2（仅跟踪模式需要）"""
    global _rclpy, _TransformStamped, _TransformBroadcaster, _Header, _Duration, _executor_and_thread
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from geometry_msgs.msg import TransformStamped
    from std_msgs.msg import Header
    from builtin_interfaces.msg import Duration
    from tf2_ros import TransformBroadcaster
    _rclpy = rclpy
    _TransformStamped = TransformStamped
    _TransformBroadcaster = TransformBroadcaster
    _Header = Header
    _Duration = Duration
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('aruco_tf_publisher')

    # 后台线程 spin，保证 sendTransform 能真正发出
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def _spin():
        executor.spin()

    thread = threading.Thread(target=_spin, daemon=True)
    thread.start()
    _executor_and_thread = (executor, thread)
    return node


def rotation_to_euler(R):
    """旋转矩阵 → yaw, pitch, roll (弧度)"""
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy < 1e-6:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0
    else:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    return z, y, x


def transform_cam_to_robot(tvec_cam, R_cam):
    """OpenCV相机系 → 机器人系 (X前/Y左/Z上) + 码自身旋转修正"""
    # 相机 → 机器人
    t_robot = R_CAM2ROBOT @ tvec_cam.flatten()
    R_robot = R_CAM2ROBOT @ R_cam

    # 码自身坐标修正
    roll  = math.radians(MARKER_FIX_ROLL)
    pitch = math.radians(MARKER_FIX_PITCH)
    yaw   = math.radians(MARKER_FIX_YAW)
    Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    R_fix = Rz @ Ry @ Rx
    R_robot = R_fix @ R_robot

    return t_robot, R_robot


def sig_handler(signum, frame):
    """Ctrl+C：保存最后一帧并退出"""
    global _last_frame
    if _last_frame is not None:
        cv2.imwrite('/tmp/aruco_last.jpg', _last_frame)
        print('\n💾 已保存最后一帧: /tmp/aruco_last.jpg')
    print('退出')
    sys.exit(0)


def generate_marker():
    """生成 ArUco 码图片并保存"""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    img = cv2.aruco.generateImageMarker(d, 0, 600)
    # 加白边方便识别
    bordered = cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite('aruco_DICT6X6_ID0.png', bordered)
    print('✅ 已生成: aruco_DICT6X6_ID0.png（DICT_6X6_250, ID=0, 600px + 白边）')
    print('   打印时量一下黑色方块的实际边长，填入 MARKER_SIZE')


def scan_markers():
    """扫描模式：列出所有检测到的 ID"""
    global _last_frame, _frame_count, _last_print_time

    print('🔍 扫描模式：列出视野中所有 ArUco 码 ID')
    print('   按 Ctrl+C 退出并保存截图\n')

    cap = _open_camera()
    if cap is None:
        return

    detector = _create_detector()
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        _last_frame = frame.copy()
        _frame_count += 1

        corners, ids, rejected = detector.detectMarkers(frame)
        t = time.time()

        if ids is not None and len(ids) > 0:
            id_list = [int(mid[0]) for mid in ids]
            n_rej = len(rejected) if rejected else 0
            fps = _frame_count / (t - t0) if (t - t0) > 0 else 0
            print(f'[{t:.0f}] FPS:{fps:.1f} | 检测到ID:{id_list} | 拒识:{n_rej}')
            # 画框
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            _last_frame = frame.copy()
        else:
            # 每隔 2 秒打印一次，避免刷屏
            n_rej = len(rejected) if rejected else 0
            if t - _last_print_time > 2.0:
                fps = _frame_count / (t - t0) if (t - t0) > 0 else 0
                print(f'[{t:.0f}] FPS:{fps:.1f} | (未检测到码 | 候选:{n_rej})')
                _last_print_time = t

    cap.release()


def track_marker():
    """跟踪模式：检测指定 ID 的码，打印位姿"""
    global _last_frame, _frame_count, _last_print_time

    print(f'🎯 跟踪模式：检测 ID={MARKER_ID} 的 ArUco 码')
    print('   按 Ctrl+C 退出并保存截图\n')

    cap = _open_camera()
    if cap is None:
        return

    detector = _create_detector()

    # 3D 角点：marker 在 XY 平面，中心为原点
    half = MARKER_SIZE / 2.0
    obj_pts = np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float32)

    t0 = time.time()
    found_once = False

    # ── 初始化 TF 广播 ──
    try:
        node = _init_ros2()
        tf_broadcaster = _TransformBroadcaster(node)
        print(f'📡 TF 发布: tracker_cam_optical → aruco_marker')
        use_tf = True
    except Exception as e:
        print(f'⚠️  TF 初始化失败: {e}（跳过 TF 发布）')
        use_tf = False
        node = None

    print()
    coord_info = 'X前 Y左 Z上 (机器人系)' if FRAME_MODE == 'robot' else 'Z前 X右 Y下 (相机系原始)'
    print(f'   坐标系: {coord_info}')
    print()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        _last_frame = frame.copy()
        _frame_count += 1

        corners, ids, rejected = detector.detectMarkers(frame)
        t = time.time()

        if ids is not None and len(ids) > 0:
            # 画框
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            for i, (corner, marker_id) in enumerate(zip(corners, ids)):
                mid = int(marker_id[0])
                if mid != MARKER_ID:
                    continue

                # PnP 求解位姿（IPPE_SQUARE 专为方形标记设计，消歧义）
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, corner, CAMERA_MATRIX, DIST_COEFFS,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue

                # 画坐标轴
                cv2.drawFrameAxes(frame, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, 0.05)

                # 解析相机系位姿
                tvec_cam = tvec.flatten()
                R_cam, _ = cv2.Rodrigues(rvec)

                # ── 可选：转换到机器人坐标系 ──
                if FRAME_MODE == 'robot':
                    tvec_use, R_use = transform_cam_to_robot(tvec_cam, R_cam)
                    axis_label = '机器人系 (X前 Y左 Z上)'
                else:
                    tvec_use, R_use = tvec_cam.copy(), R_cam.copy()
                    axis_label = '相机系 (Z前 X右 Y下)'

                tx, ty, tz = tvec_use
                yaw, pitch, roll = rotation_to_euler(R_use)

                # 画文字
                cx = int(np.mean(corner[:, 0]))
                cy = int(np.mean(corner[:, 1]))
                text = f'ID:{mid} x:{tx:.2f} y:{ty:.2f} z:{tz:.2f}'
                cv2.putText(frame, text, (cx - 80, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # 终端打印
                fps = _frame_count / (t - t0) if (t - t0) > 0 else 0
                # 机器人 X轴 与 码连线 的水平夹角：atan2(y, x)
                #   正值 = 码在左侧 → 机器人左转；负值 = 码在右侧 → 机器人右转
                heading_deg = math.degrees(math.atan2(ty, tx))
                print(f'[{t:.0f}] FPS:{fps:.1f} | ID:{mid} '
                      f'x={tx:.3f}m y={ty:.3f}m z={tz:.3f} | '
                      f'转向={heading_deg:+.1f}° | '
                      f'yaw={math.degrees(yaw):.1f}° pitch={math.degrees(pitch):.1f}° roll={math.degrees(roll):.1f}°')

                # ── 发布 TF ──
                if use_tf and node:
                    qx, qy, qz, qw = rotation_matrix_to_quaternion(R_use)
                    now = node.get_clock().now().to_msg()
                    transform = _TransformStamped()
                    transform.header.stamp = now
                    transform.header.frame_id = 'tracker_cam_optical'
                    transform.child_frame_id = 'aruco_marker'
                    transform.transform.translation.x = float(tx)
                    transform.transform.translation.y = float(ty)
                    transform.transform.translation.z = float(tz)
                    transform.transform.rotation.x = float(qx)
                    transform.transform.rotation.y = float(qy)
                    transform.transform.rotation.z = float(qz)
                    transform.transform.rotation.w = float(qw)
                    tf_broadcaster.sendTransform(transform)

                _last_frame = frame.copy()
                found_once = True

            if not found_once:
                n_rej = len(rejected) if rejected else 0
                id_list = [int(mid[0]) for mid in ids] if ids is not None else []
                if t - _last_print_time > 2.0:
                    print(f'[{t:.0f}] (检测到ID:{id_list}, 目标ID={MARKER_ID}未出现 | 候选:{n_rej})')
                    _last_print_time = t
        else:
            n_rej = len(rejected) if rejected else 0
            if t - _last_print_time > 2.0:
                fps = _frame_count / (t - t0) if (t - t0) > 0 else 0
                print(f'[{t:.0f}] FPS:{fps:.1f} | (未检测到码 | 候选:{n_rej})')
                _last_print_time = t

    if use_tf and node:
        if _executor_and_thread:
            executor, _ = _executor_and_thread
            executor.shutdown()
        node.destroy_node()
        if _rclpy:
            _rclpy.shutdown()
    cap.release()


def _open_camera():
    cap = cv2.VideoCapture(VIDEO_DEV)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_H)

    if not cap.isOpened():
        print(f'❌ 无法打开相机 {VIDEO_DEV}')
        return None

    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'✅ 相机: {VIDEO_DEV} | {real_w}x{real_h}')
    print(f'   标定: fx={CAMERA_MATRIX[0,0]:.1f} fy={CAMERA_MATRIX[1,1]:.1f} '
          f'cx={CAMERA_MATRIX[0,2]:.1f} cy={CAMERA_MATRIX[1,2]:.1f}')
    print(f'   字典: DICT_6X6_250, 码边长={MARKER_SIZE}m')

    # 跳帧稳定
    for _ in range(10):
        cap.read()

    return cap


def _create_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    # 放宽容差提高检测率
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.03
    params.polygonalApproxAccuracyRate = 0.03
    # 角点亚像素细化（提高位姿精度）
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, params)


def find_dictionary():
    """自动匹配：遍历所有字典，找出你打印的 ArUco 码属于哪种"""
    import itertools

    # 所有内置字典
    ALL_DICTS = [
        ('DICT_4X4_50',     cv2.aruco.DICT_4X4_50),
        ('DICT_4X4_100',    cv2.aruco.DICT_4X4_100),
        ('DICT_4X4_250',    cv2.aruco.DICT_4X4_250),
        ('DICT_4X4_1000',   cv2.aruco.DICT_4X4_1000),
        ('DICT_5X5_50',     cv2.aruco.DICT_5X5_50),
        ('DICT_5X5_100',    cv2.aruco.DICT_5X5_100),
        ('DICT_5X5_250',    cv2.aruco.DICT_5X5_250),
        ('DICT_5X5_1000',   cv2.aruco.DICT_5X5_1000),
        ('DICT_6X6_50',     cv2.aruco.DICT_6X6_50),
        ('DICT_6X6_100',    cv2.aruco.DICT_6X6_100),
        ('DICT_6X6_250',    cv2.aruco.DICT_6X6_250),
        ('DICT_6X6_1000',   cv2.aruco.DICT_6X6_1000),
        ('DICT_7X7_50',     cv2.aruco.DICT_7X7_50),
        ('DICT_7X7_100',    cv2.aruco.DICT_7X7_100),
        ('DICT_7X7_250',    cv2.aruco.DICT_7X7_250),
        ('DICT_7X7_1000',   cv2.aruco.DICT_7X7_1000),
    ]

    print('🔍 字典查找模式：自动匹配你的 ArUco 码\n')

    cap = cv2.VideoCapture(VIDEO_DEV)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_H)
    if not cap.isOpened():
        print(f'❌ 无法打开相机 {VIDEO_DEV}')
        return

    # 采集 3 帧用于匹配
    print('📸 采集中...')
    frames = []
    for _ in range(20):
        ret, f = cap.read()
        if ret:
            frames.append(f)
    cap.release()
    frames = frames[-3:]  # 取最后 3 帧
    print(f'   已采集 {len(frames)} 帧，开始匹配...\n')

    found = {}
    for name, dict_type in ALL_DICTS:
        d = cv2.aruco.getPredefinedDictionary(dict_type)
        detector = _create_detector_for_dict(d)
        all_ids = set()
        all_rej = 0
        for frame in frames:
            corners, ids, rejected = detector.detectMarkers(frame)
            if ids is not None:
                for mid in ids:
                    all_ids.add(int(mid[0]))
            if rejected is not None:
                all_rej += len(rejected)

        if all_ids:
            print(f'   ✅ {name}: 检测到 ID={sorted(all_ids)}')
            found[name] = sorted(all_ids)
        elif all_rej > 0:
            print(f'   ⚠️  {name}: 未匹配 (候选: {all_rej})')
        else:
            print(f'   ❌ {name}: 无候选')

    print()
    coord_info = 'X前 Y左 Z上 (机器人系)' if FRAME_MODE == 'robot' else 'Z前 X右 Y下 (相机系原始)'
    print(f'   坐标系: {coord_info}')
    print()
    if found:
        print('=' * 50)
        print('🎉 匹配成功！你的码属于以下字典：')
        for name, ids in found.items():
            print(f'   {name}: ID = {ids}')
            print(f'   → 修改代码 ARUCO_DICT = cv2.aruco.{name}')
        print('=' * 50)
    else:
        print('❌ 所有字典都未匹配。可能原因：')
        print('   1. 码太小/太远/反光 → 把码怼近一点再试')
        print('   2. 码不是标准 OpenCV ArUco 格式')
        print('   3. 或者直接用：python3 aruco_test.py --gen 重新生成靠谱的码')
        print()
        print('💡 建议：python3 aruco_test.py --gen 生成标准码，打印出来再用')


def align_marker():
    """对码模式：6秒采集最频X轴朝向 → 输出转角 → 退出"""
    ALIGN_TIME = 6.0      # 采集秒数
    YAW_BIN_SIZE = 2.0    # 2° 一格
    ANGLE_SCALE = 1.0     # 角度放大系数
    ANGULAR_SPEED = 0.3   # 旋转角速度 rad/s
    MIN_ANGLE_DEG = 1.5   # 小于此角度不执行

    print(f'🎯 对码模式：采集 {ALIGN_TIME}s，对齐机器人X轴与码X轴...')
    print(f'   请保持相机和码不动\n')

    cap = _open_camera()
    if cap is None:
        return

    detector = _create_detector()

    # 3D 角点
    half = MARKER_SIZE / 2.0
    obj_pts = np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float32)

    yaw_samples = []  # 码X轴在机器人坐标系中的水平朝向（度）

    # 跳几帧稳定
    for _ in range(10):
        cap.read()

    t_start = time.time()
    last_print = 0
    frame_count = 0

    while time.time() - t_start < ALIGN_TIME:
        ret, frame = cap.read()
        if not ret:
            continue
        frame_count += 1

        corners, ids, rejected = detector.detectMarkers(frame)

        t_now = time.time()
        if ids is not None:
            for corner, marker_id in zip(corners, ids):
                mid = int(marker_id[0])
                if mid != MARKER_ID:
                    continue
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, corner, CAMERA_MATRIX, DIST_COEFFS,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                tvec_cam = tvec.flatten()
                R_cam, _ = cv2.Rodrigues(rvec)

                if FRAME_MODE == 'robot':
                    _, R_use = transform_cam_to_robot(tvec_cam, R_cam)
                else:
                    R_use = R_cam.copy()

                # 码的 Y 轴（绿色）在水平面的朝向：R 第二列 → atan2(Y分量, X分量)
                marker_x_yaw = math.degrees(math.atan2(float(R_use[1, 1]),
                                                        float(R_use[0, 1])))
                yaw_samples.append(marker_x_yaw)

        # 进度提示
        elapsed = t_now - t_start
        if t_now - last_print > 1.0:
            print(f'   [{elapsed:.0f}s/{ALIGN_TIME}s] 已采集 {len(yaw_samples)} 个有效样本')
            last_print = t_now

    cap.release()

    if len(yaw_samples) < 5:
        print(f'\n❌ 样本不足（仅 {len(yaw_samples)} 个），请确认码在视野内')
        sys.exit(1)

    yaws = np.array(yaw_samples)

    # ── 1D 直方图：找最频 yaw 区间 ──
    y_min, y_max = yaws.min(), yaws.max()
    y_range = max(y_max - y_min, YAW_BIN_SIZE * 2)
    n_bins = max(int(y_range / YAW_BIN_SIZE) + 2, 3)

    hist, edges = np.histogram(yaws, bins=n_bins)

    best_idx = int(np.argmax(hist))
    best_count = int(hist[best_idx])

    # 取该 bin 内所有样本的中位数
    mask = (yaws >= edges[best_idx]) & (yaws < edges[best_idx + 1] if best_idx + 1 < len(edges) else True)
    if mask.sum() == 0:
        yaw_final = float(np.median(yaws))
    else:
        yaw_final = float(np.median(yaws[mask]))

    print(f'\n{"="*50}')
    print(f'📊 采集完成：共 {len(yaw_samples)} 样本，最频 bin 内 {best_count} 次')
    print(f'   码Y轴(绿色)朝向: {yaw_final:+.1f}°（相对机器人X轴）')
    print(f'{"="*50}')
    print(f'🎯 机器人需转动: {yaw_final:+.1f}°（X轴对齐码Y轴）')
    if yaw_final > 0:
        print(f'   → 逆时针（左转）{yaw_final:.1f}°')
    else:
        print(f'   → 顺时针（右转）{-yaw_final:.1f}°')
    print(f'{"="*50}')

    # ── cmd_vel 步进控制 ──
    CMD_VEL_TOPIC = '/cmd_vel'

    if abs(yaw_final) < MIN_ANGLE_DEG:
        print(f'\n✅ 角度误差 {yaw_final:+.1f}° < {MIN_ANGLE_DEG}°，无需调整')
        return

    # 初始化 ROS2 并创建 Twist 发布器
    from geometry_msgs.msg import Twist
    try:
        import rclpy as rclpy_local
        if not _rclpy:
            rclpy_local.init(args=sys.argv)
        node = rclpy_local.create_node('aruco_align_controller')
        pub = node.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        print(f'📡 连接 {CMD_VEL_TOPIC} ...')
        # 等一小会儿让 publisher 就绪
        time.sleep(0.3)
    except Exception as e:
        print(f'❌ 无法连接 cmd_vel: {e}')
        sys.exit(1)

    angle_rad = math.radians(yaw_final) * ANGLE_SCALE
    angular_z = -ANGULAR_SPEED if angle_rad > 0 else ANGULAR_SPEED
    duration = max(abs(angle_rad / angular_z), 0.4)

    twist = Twist()
    twist.angular.z = float(angular_z)

    print(f'\n🚀 执行旋转: ang={angular_z:.2f} rad/s, 持续 {duration:.1f}s')

    # 执行旋转
    t_end = time.time() + duration
    while time.time() < t_end:
        pub.publish(twist)
        rclpy_local.spin_once(node, timeout_sec=0.01)
        time.sleep(0.03)

    # 停止 — 多发几次确保送达
    twist.angular.z = 0.0
    for _ in range(20):
        pub.publish(twist)
        rclpy_local.spin_once(node, timeout_sec=0.05)
        time.sleep(0.05)

    print(f'✅ 旋转完成')
    node.destroy_node()
    rclpy_local.shutdown()


def face_marker():
    """对准模式：实时闭环控制，角度进入死区后停止并退出"""
    SMOOTH_ALPHA = 0.3       # EMA 平滑系数
    KP = 0.8                 # 比例系数
    MIN_ANGULAR = 0.3        # 最小角速度 rad/s
    MAX_ANGULAR = 0.6        # 最大角速度 rad/s
    MIN_ANGLE_DEG = 6.0      # 死区角度
    LINEAR_SPEED = 0.14      # 后退线速度 m/s
    TARGET_DIST = 0.65        # 目标距离 m
    STABLE_COUNT_REQUIRED = 5  # 连续在死区内 N 次后退出
    TIMEOUT = 40.0           # 超时秒数

    print(f'🎯 实时对准模式：闭环控制，到达死区+目标距离后自动退出')
    print(f'   死区={MIN_ANGLE_DEG}°，Kp={KP}，角速度={MIN_ANGULAR}~{MAX_ANGULAR} rad/s')
    print(f'   后退速度={LINEAR_SPEED} m/s，目标距离={TARGET_DIST}m')
    print(f'   请保持码在视野内\n')

    cap = _open_camera()
    if cap is None:
        return

    detector = _create_detector()

    half = MARKER_SIZE / 2.0
    obj_pts = np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float32)

    # 初始化 ROS2
    from geometry_msgs.msg import Twist
    try:
        import rclpy as rclpy_local
        if not _rclpy:
            rclpy_local.init(args=sys.argv)
        node = rclpy_local.create_node('aruco_face_controller')
        pub = node.create_publisher(Twist, '/cmd_vel', 10)
        print(f'📡 已连接 /cmd_vel')
        time.sleep(0.3)
    except Exception as e:
        print(f'❌ 无法连接 cmd_vel: {e}')
        sys.exit(1)

    # EMA 平滑状态
    ema_tx = None
    ema_ty = None

    for _ in range(10):
        cap.read()

    t_start = time.time()
    last_print = 0
    stable_count = 0
    prev_heading = 0
    dist = 0.0
    is_backing = False       # 进入后退状态后持续后退，不受角度波动影响

    twist = Twist()
    running = True

    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        corners, ids, rejected = detector.detectMarkers(frame)
        t_now = time.time()

        heading_deg = None

        if ids is not None:
            for corner, marker_id in zip(corners, ids):
                mid = int(marker_id[0])
                if mid != MARKER_ID:
                    continue
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, corner, CAMERA_MATRIX, DIST_COEFFS,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                tvec_cam = tvec.flatten()
                R_cam, _ = cv2.Rodrigues(rvec)

                if FRAME_MODE == 'robot':
                    tvec_use, _ = transform_cam_to_robot(tvec_cam, R_cam)
                else:
                    tvec_use = tvec_cam.copy()

                tx = float(tvec_use[0])
                ty = float(tvec_use[1])

                # EMA 平滑
                if ema_tx is None:
                    ema_tx, ema_ty = tx, ty
                else:
                    ema_tx = SMOOTH_ALPHA * tx + (1 - SMOOTH_ALPHA) * ema_tx
                    ema_ty = SMOOTH_ALPHA * ty + (1 - SMOOTH_ALPHA) * ema_ty

                heading_deg = math.degrees(math.atan2(ema_ty, ema_tx))
                break  # 只处理第一个匹配的码

        # ── 控制逻辑 ──
        if heading_deg is not None and ema_tx is not None:
            abs_deg = abs(heading_deg)
            dist = math.sqrt(ema_tx**2 + ema_ty**2)

            # 线速度：一旦进入后退状态就持续退，不受角度波动影响
            if dist > TARGET_DIST and abs_deg <= MIN_ANGLE_DEG:
                is_backing = True
            if is_backing and dist > TARGET_DIST:
                twist.linear.x = -LINEAR_SPEED
            else:
                twist.linear.x = 0.0

            # 角速度：始终独立调节
            if abs_deg <= MIN_ANGLE_DEG:
                twist.angular.z = 0.0
            else:
                angle_rad = math.radians(heading_deg)
                raw = KP * angle_rad
                sign = 1.0 if raw > 0 else -1.0
                angular_z = float(sign * np.clip(abs(raw), MIN_ANGULAR, MAX_ANGULAR))
                twist.angular.z = angular_z

            # 稳定计数：只有退过才开始计
            if is_backing and abs_deg <= MIN_ANGLE_DEG:
                stable_count += 1
            elif abs_deg > MIN_ANGLE_DEG:
                stable_count = 0

            # 退出条件：退过 + 角度死区内稳定 + 距离 ≤ 目标
            if is_backing and stable_count >= STABLE_COUNT_REQUIRED and dist <= TARGET_DIST:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                running = False
        else:
            stable_count = 0
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            heading_deg = prev_heading

        pub.publish(twist)
        rclpy_local.spin_once(node, timeout_sec=0.01)
        prev_heading = heading_deg if heading_deg is not None else prev_heading

        # 进度打印
        if t_now - last_print > 0.5:
            elapsed = t_now - t_start
            if stable_count > 0 and dist <= TARGET_DIST:
                status = f'⚠ 到位 x{stable_count}/{STABLE_COUNT_REQUIRED}'
            elif stable_count > 0:
                status = f'死区✓ x{stable_count}/{STABLE_COUNT_REQUIRED}'
            else:
                status = '↻ 调节中'
            pos_str = f'EMA({ema_tx:.2f}, {ema_ty:.2f}) 距={dist:.2f}m' if ema_tx is not None else '---'
            hd_str = f'{prev_heading:+.1f}°' if prev_heading is not None else '---'
            lin_str = f'{twist.linear.x:+.2f}'
            ang_str = f'{twist.angular.z:+.2f}'
            print(f'[{elapsed:.0f}s] 朝向={hd_str} | lin={lin_str}/ang={ang_str} | {pos_str} | {status}')
            last_print = t_now

        # 超时保护
        if t_now - t_start > TIMEOUT:
            print(f'\n⚠️ 超时（{TIMEOUT}s），停止')
            running = False

        time.sleep(0.03)

    # 停止并退出
    twist.linear.x = 0.0
    twist.angular.z = 0.0
    for _ in range(20):
        pub.publish(twist)
        rclpy_local.spin_once(node, timeout_sec=0.05)
        time.sleep(0.05)

    cap.release()
    node.destroy_node()
    rclpy_local.shutdown()

    if stable_count >= STABLE_COUNT_REQUIRED and dist <= TARGET_DIST:
        print(f'\n✅ 对准完成！朝向={prev_heading:+.1f}°，距离={dist:.2f}m')
    elif stable_count >= STABLE_COUNT_REQUIRED:
        print(f'\n⚠️ 角度到位，但距离={dist:.2f}m > 目标{TARGET_DIST}m')
    else:
        print(f'\n🛑 程序退出')


def _create_detector_for_dict(aruco_dict):
    """创建检测器（给定字典）"""
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.03
    params.polygonalApproxAccuracyRate = 0.03
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, params)


# ── 主入口 ──
if __name__ == '__main__':
    signal.signal(signal.SIGINT, sig_handler)

    if '--gen' in sys.argv:
        generate_marker()
    elif '--scan' in sys.argv:
        scan_markers()
    elif '--find' in sys.argv:
        find_dictionary()
    elif '--align' in sys.argv:
        align_marker()
    elif '--face' in sys.argv:
        face_marker()
    else:
        track_marker()
