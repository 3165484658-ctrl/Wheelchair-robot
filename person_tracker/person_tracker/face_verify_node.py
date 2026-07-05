#!/usr/bin/env python3
"""
=============================================================================
  face_verify_node1.py  —  人脸验证过滤节点（基于人员ID的验证+跟踪）
=============================================================================

【整体定位】
  位于 rknn_detector_node（YOLO人体检测） 和 person_lock_node（人员锁定跟踪）之间，
  起到"人脸验证门控"作用：为每个检测到的人体分配稳定ID，验证通过后只放行目标人员。

【三状态状态机】
  ┌──────────────┐  注册人脸    ┌──────────────┐  人脸匹配成功    ┌──────────────┐
  │ UNREGISTERED │ ──────────→ │  VERIFYING   │ ────────────────→ │  TRACKING    │
  │  (未注册)     │             │  (正在验证)   │                   │ (按ID跟踪)    │
  └──────┬───────┘             └──────┬───────┘                   └──────┬───────┘
         │                            │                                  │
         │   clear_face               │  超时无匹配                      │ 锁定ID丢失
         └────────────────────────────┴──────────────────────────────────┘
                                                 (回到 VERIFYING)

【核心设计：基于人员ID的跟踪 — 解决多人跳变问题】
  1. 每帧为所有 YOLO 检测分配稳定的人员ID（基于IoU位置匹配）
  2. VERIFYING 状态：每0.5秒跑 InsightFace，找到与注册人脸匹配的人员ID
  3. TRACKING 状态：只转发匹配人员的检测，停止 InsightFace，忽略其他所有人
     即使后续出现新的人员（id3, id4...），也只跟踪已锁定的那个人
  4. 当锁定的人员丢失（连续多帧无 IoU 匹配）→ 回到 VERIFYING，重新找人

  与旧版 IDLE（透传模式）的最大区别：
    旧版 IDLE 把所有 YOLO 检测都转给 person_lock_node，由它按"最大框"选目标
    → 当多人出现时，person_lock_node 可能跳变到其他人
    新版 TRACKING 在验证节点内部按 ID 过滤，只输出已验证的那个人
    → 无论如何都不会跟踪到未验证的人

【ROS 接口】
  订阅：
    - /camera/image_raw  (Image)         : 原始相机图像
    - /person_detections (PersonDetectionArray) : YOLO 人体检测结果
  发布：
    - /verified_detections (PersonDetectionArray) : 人脸验证通过的人员检测
  服务：
    - /register_face (Trigger) : 注册当前画面中的人脸到数据库
    - /clear_face    (Trigger) : 清空所有人脸数据，回到 UNREGISTERED
=============================================================================
"""

import os
import threading
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray

# ---------------------------------------------------------------------------
# 状态常量
# ---------------------------------------------------------------------------
ST_UNREGISTERED = 0   # 未注册：无人脸数据，屏蔽所有检测
ST_TRACKING = 1       # 按ID跟踪：只转发已验证人员，停止InsightFace推理
ST_VERIFYING = 2      # 验证中：每0.5秒跑 InsightFace 匹配人脸
_SNAME = {ST_UNREGISTERED: 'UNREGISTERED', ST_TRACKING: 'TRACKING',
           ST_VERIFYING: 'VERIFYING'}

# 人脸特征嵌入向量的默认保存路径（.npy 格式）
_DEFAULT_EMB_PATH = os.path.expanduser(
    '~/ros2_ws/src/person_tracker/config/face_embeddings.npy')


# =========================================================================
# IoU 计算 — 用于人员ID的跨帧匹配
# =========================================================================

def _iou(a, b):
    """
    计算两个 PersonDetection 的 IoU（交并比），用于判断跨帧是否是同一个人。
    PersonDetection 使用 (center_x, center_y, bbox_width, bbox_height) 表示。

    参数:
        a, b: PersonDetection 对象
    返回:
        float: IoU 值 [0, 1]，0 表示不重叠，1 表示完全重合
    """
    ax1 = a.center_x - a.bbox_width / 2
    ay1 = a.center_y - a.bbox_height / 2
    ax2 = a.center_x + a.bbox_width / 2
    ay2 = a.center_y + a.bbox_height / 2

    bx1 = b.center_x - b.bbox_width / 2
    by1 = b.center_y - b.bbox_height / 2
    bx2 = b.center_x + b.bbox_width / 2
    by2 = b.center_y + b.bbox_height / 2

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# =========================================================================
# FaceVerifyNode — 人脸验证节点主类
# =========================================================================
class FaceVerifyNode(Node):

    def __init__(self):
        """
        初始化节点：声明参数、加载人脸库、创建订阅/发布/服务。
        
        新增内部状态（用于人员ID跟踪）：
          - _person_tracks: {track_id: {'det': PersonDetection, 'lost': int}}
            维护当前画面中所有人员的ID及对应最新检测
          - _next_track_id: 自增计数器，用于分配新ID
          - _locked_id: 人脸验证通过后锁定的人员ID（TRACKING状态下有效）
        """
        super().__init__('face_verify_node')

        # -------- ROS 参数声明 --------
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('verified_topic', '/verified_detections')
        self.declare_parameter('model_name', 'buffalo_sc')
        self.declare_parameter('similarity_threshold', 0.3)
        self.declare_parameter('bbox_padding', 0.15)
        self.declare_parameter('verify_interval', 3.0)

        # 人员ID跟踪参数
        self.declare_parameter('id_iou_threshold', 0.25)
        self.declare_parameter('id_max_lost_frames', 5)
        self.declare_parameter('tracking_max_lost_frames', 15)

        self.declare_parameter('embedding_path', _DEFAULT_EMB_PATH)

        # -------- 读取参数值 --------
        img_topic = self.get_parameter('image_topic').value
        det_topic = self.get_parameter('detections_topic').value
        ver_topic = self.get_parameter('verified_topic').value
        self._model_name = self.get_parameter('model_name').value
        self._sim_thresh = self.get_parameter('similarity_threshold').value
        self._pad = self.get_parameter('bbox_padding').value
        self._verify_interval = self.get_parameter('verify_interval').value
        self._id_iou_thresh = self.get_parameter('id_iou_threshold').value
        self._id_max_lost = self.get_parameter('id_max_lost_frames').value
        self._tracking_max_lost = self.get_parameter('tracking_max_lost_frames').value
        emb_param = self.get_parameter('embedding_path').value
        self._emb_path = emb_param if emb_param else _DEFAULT_EMB_PATH

        # -------- 初始化内部状态 --------
        self._state = ST_UNREGISTERED
        self._embeddings = []                   # 注册的人脸特征向量列表 [(512,) ndarray, ...]
        self._latest_frame = None               # 最新相机帧（BGR格式）
        self._frame_lock = threading.Lock()     # 帧数据读写锁
        self._app = None                        # InsightFace 实例（懒加载）

        self._last_verify_time = None           # 上次验证时间戳（用于限流）

        # -------- 人员ID跟踪状态 --------
        self._person_tracks = {}    # {track_id: {'det': PersonDetection, 'lost': int}}
        self._next_track_id = 1     # 自增ID计数器
        self._locked_id = None      # 人脸验证通过的 track_id（TRACKING 状态下有效）
        self._lost_count = 0        # 锁定目标连续丢失帧计数

        # -------- 尝试从磁盘加载已保存的人脸嵌入 --------
        self._try_load_embeddings()

        # -------- ROS 通信创建 --------
        self.create_subscription(Image, img_topic, self._cb_image, 5)
        self.create_subscription(PersonDetectionArray, det_topic,
                                 self._cb_detections, 10)

        self.create_service(Trigger, 'register_face', self._srv_register)
        self.create_service(Trigger, 'clear_face', self._srv_clear)

        self._pub = self.create_publisher(PersonDetectionArray, ver_topic, 10)

        self.get_logger().info(
            f'Face verify node ready  model={self._model_name}  '
            f'thresh={self._sim_thresh}  '
            f'faces={len(self._embeddings)}  state={_SNAME[self._state]}')

    # =====================================================================
    # 人脸嵌入持久化
    # =====================================================================

    def _try_load_embeddings(self):
        """
        从磁盘加载已保存的人脸嵌入向量 (.npy)。
        支持单个 (512,) 和多个 (N, 512) 格式。
        加载成功 → 自动进入 VERIFYING 状态。
        """
        if not os.path.isfile(self._emb_path):
            return
        try:
            data = np.load(self._emb_path)
            if data.ndim == 1 and data.shape == (512,):
                self._embeddings = [data]
            elif data.ndim == 2 and data.shape[1] == 512:
                self._embeddings = [data[i] for i in range(data.shape[0])]
            else:
                self.get_logger().warn(
                    f'Saved embeddings have wrong shape {data.shape}, ignoring')
                return
            self._state = ST_VERIFYING
            self.get_logger().info(
                f'Loaded {len(self._embeddings)} face(s) from {self._emb_path} -> VERIFYING')
        except Exception as e:
            self.get_logger().warn(f'Failed to load embeddings: {e}')

    def _save_embeddings(self):
        """将所有人脸嵌入向量保存为 (N, 512) 的 .npy 文件。"""
        try:
            os.makedirs(os.path.dirname(self._emb_path), exist_ok=True)
            mat = np.stack(self._embeddings, axis=0)
            np.save(self._emb_path, mat)
            self.get_logger().info(
                f'{len(self._embeddings)} face(s) saved to {self._emb_path}')
        except Exception as e:
            self.get_logger().error(f'Failed to save embeddings: {e}')

    def _delete_embeddings(self):
        """删除磁盘上的人脸嵌入文件。"""
        try:
            if os.path.isfile(self._emb_path):
                os.remove(self._emb_path)
                self.get_logger().info(f'Deleted {self._emb_path}')
        except Exception as e:
            self.get_logger().error(f'Failed to delete embeddings: {e}')

    # =====================================================================
    # InsightFace 模型懒加载
    # =====================================================================

    def _ensure_model(self):
        """
        确保 InsightFace 模型已加载（首次调用时加载）。
        buffalo_sc 模型 + CPU 推理（ONNX Runtime）。
        """
        if self._app is not None:
            return True
        try:
            from insightface.app import FaceAnalysis
            self.get_logger().info(
                f'Loading InsightFace model "{self._model_name}" ...')
            self._app = FaceAnalysis(
                name=self._model_name,
                providers=['CPUExecutionProvider'])
            self._app.prepare(ctx_id=-1, det_size=(640, 640))
            self.get_logger().info('InsightFace model loaded.')
            return True
        except Exception as e:
            self.get_logger().error(f'Failed to load InsightFace: {e}')
            return False

    # =====================================================================
    # 图像格式转换
    # =====================================================================

    @staticmethod
    def _imgmsg_to_bgr(msg: Image):
        """
        ROS Image → OpenCV BGR numpy 数组。
        支持 rgb8 / bgr8 / mono8 编码。
        """
        h, w = msg.height, msg.width
        if msg.encoding in ('rgb8', 'RGB8'):
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if msg.encoding in ('bgr8', 'BGR8'):
            return np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        if msg.encoding in ('mono8',):
            grey = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)
            return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)

    # =====================================================================
    # 回调函数
    # =====================================================================

    def _cb_image(self, msg: Image):
        """
        相机图像回调：将 ROS Image 转为 BGR 格式并存储（线程安全）。
        """
        with self._frame_lock:
            self._latest_frame = self._imgmsg_to_bgr(msg)

    # =====================================================================
    # ★ 核心：人员ID分配 — 基于IoU的跨帧人员跟踪
    # =====================================================================

    def _update_person_ids(self, dets):
        """
        将当前帧的 YOLO 检测与已有的 track_id 做 IoU 匹配，分配稳定的人员ID。
        
        算法（逐帧执行）:
          1. 对每个已有的 track，在当前帧检测中找 IoU 最大的匹配
          2. IoU >= id_iou_threshold → 更新该 track 的位置，重置 lost 计数
          3. IoU <  id_iou_threshold → lost++，超过 id_max_lost_frames 则删除
          4. 未被匹配到的当前帧检测 → 分配新的 track_id
          5. 仍存活的 track（即使当前帧无匹配）→ 保留但 lost 递增
        
        日志输出：
          - 新出现的人员：'Person ID N appeared (bbox: WxH)'
          - 持续跟踪的人员不重复打印
        
        参数:
            dets: 当前帧的 PersonDetection 列表
        返回:
            dict: {track_id: PersonDetection} 当前活跃的人员映射
        """
        # 记录已匹配的检测索引，避免重复匹配
        matched_det_indices = set()
        active = {}   # 返回的结果

        # ---- 第1步：为每个已有 track 找当前帧中的最佳 IoU 匹配 ----
        for tid in list(self._person_tracks.keys()):
            track_info = self._person_tracks[tid]
            best_iou = 0.0
            best_idx = -1

            for i, d in enumerate(dets):
                if i in matched_det_indices:
                    continue
                v = _iou(track_info['det'], d)
                if v >= self._id_iou_thresh and v > best_iou:
                    best_iou = v
                    best_idx = i

            if best_idx >= 0:
                # 匹配成功 → 更新该 track 的检测结果和丢失计数
                matched_det_indices.add(best_idx)
                self._person_tracks[tid] = {'det': dets[best_idx], 'lost': 0}
                active[tid] = dets[best_idx]
            else:
                # 当前帧无匹配 → 丢失计数递增
                track_info['lost'] += 1
                if track_info['lost'] <= self._id_max_lost:
                    # 短暂丢失期间仍保留该 track（用旧位置）
                    active[tid] = track_info['det']
                else:
                    # 丢失超过阈值 → 删除该 track
                    del self._person_tracks[tid]

        # ---- 第2步：为未匹配的检测分配新 track_id ----
        for i, d in enumerate(dets):
            if i not in matched_det_indices:
                tid = self._next_track_id
                self._next_track_id += 1
                self._person_tracks[tid] = {'det': d, 'lost': 0}
                active[tid] = d
                self.get_logger().info(
                    f'Person ID {tid} appeared '
                    f'(bbox: {d.bbox_width:.0f}x{d.bbox_height:.0f})')

        return active

    # =====================================================================
    # ★ 核心回调：YOLO 检测结果处理 — 三状态状态机
    # =====================================================================

    def _cb_detections(self, msg: PersonDetectionArray):
        """
        处理 YOLO 检测结果，根据当前状态决定发布内容。

        ┌──────────────────────────────────────────────────────────────────┐
        │ 每帧首先调用 _update_person_ids() 为所有检测分配稳定ID            │
        │                                                                  │
        │ 状态处理流程：                                                    │
        │                                                                  │
        │ 1. UNREGISTERED → 发布空结果，拦截所有检测                         │
        │                                                                  │
        │ 2. TRACKING → 维护人员ID，只转发 _locked_id 对应的检测             │
        │    ├─ locked_id 仍在活跃中 → 发布该人员                           │
        │    ├─ locked_id 短时间丢失 → 发布空（等待恢复）                    │
        │    └─ locked_id 丢失超限 → 回到 VERIFYING                         │
        │                                                                  │
        │ 3. VERIFYING → 维护人员ID，每0.5秒跑 InsightFace                  │
        │    ├─ 间隔未到 → 发布空结果                                       │
        │    ├─ 对所有活跃 track 做人脸验证                                 │
        │    ├─ 匹配成功 → locked_id = 该 track_id → 进入 TRACKING          │
        │    └─ 全不匹配 → 发布空结果                                       │
        └──────────────────────────────────────────────────────────────────┘
        """
        dets = list(msg.detections)

        # ================================================================
        # 状态1：UNREGISTERED（未注册人脸）
        #   发布空结果，屏蔽所有检测
        # ================================================================
        if self._state == ST_UNREGISTERED:
            out = PersonDetectionArray()
            out.header = msg.header
            self._pub.publish(out)
            return

        # ---- 无论什么状态，都先更新人员ID ----
        active_tracks = self._update_person_ids(dets)

        # ================================================================
        # 无检测的通用处理
        # ================================================================
        if not active_tracks:
            if self._state == ST_TRACKING and self._locked_id is not None:
                # 锁定状态下完全没有检测 → 累积丢失
                self._lost_count += 1
                if self._lost_count > self._tracking_max_lost:
                    self.get_logger().info(
                        f'Target lost ({self._tracking_max_lost} no-detect frames) -> VERIFYING')
                    self._locked_id = None
                    self._lost_count = 0
                    self._state = ST_VERIFYING
                    self._last_verify_time = None
            out = PersonDetectionArray()
            out.header = msg.header
            self._pub.publish(out)
            return

        # ================================================================
        # ★ 状态2：TRACKING（按ID跟踪模式）
        #
        #   人脸已验证通过，锁定到 _locked_id。
        #   - 只转发锁定人员的检测，忽略画面中其他所有人
        #   - 不再运行 InsightFace，省算力
        #   - 当锁定人员丢失 → 回到 VERIFYING 重新找人
        # ================================================================
        if self._state == ST_TRACKING:
            if self._locked_id is not None and self._locked_id in active_tracks:
                # 锁定目标仍在 → 发布该人员的检测
                self._lost_count = 0
                out = PersonDetectionArray()
                out.header = msg.header
                out.detections = [active_tracks[self._locked_id]]
                self._pub.publish(out)
                return
            else:
                # 锁定目标丢失
                self._lost_count += 1
                if self._lost_count > self._tracking_max_lost:
                    # 丢失超过阈值 → 回到验证状态
                    self.get_logger().info(
                        f'Locked person ID {self._locked_id} lost '
                        f'({self._tracking_max_lost} frames) -> VERIFYING')
                    self._locked_id = None
                    self._lost_count = 0
                    self._state = ST_VERIFYING
                    self._last_verify_time = None
                # 丢失但未超限 → 发布空结果
                out = PersonDetectionArray()
                out.header = msg.header
                self._pub.publish(out)
                return

        # ================================================================
        # 状态3：VERIFYING（正在验证）
        #
        #   每0.5秒对所有活跃的人员做一次 InsightFace 人脸比对。
        #   验证间隔内不发布任何结果（不给下游未验证的数据）。
        #   匹配成功后记住是哪个 track_id，进入 TRACKING。
        # ================================================================
        if self._state == ST_VERIFYING:
            now = self.get_clock().now()

            # ---- 限流检查：距离上次验证不到 verify_interval 秒则跳过 ----
            if self._last_verify_time is not None:
                dt = (now - self._last_verify_time).nanoseconds * 1e-9
                if dt < self._verify_interval:
                    out = PersonDetectionArray()
                    out.header = msg.header
                    self._pub.publish(out)
                    return

            self._last_verify_time = now

            # ---- 获取当前相机帧 ----
            with self._frame_lock:
                frame = self._latest_frame

            if frame is None:
                out = PersonDetectionArray()
                out.header = msg.header
                self._pub.publish(out)
                return

            # ---- 对所有活跃人员做人脸验证 ----
            verified = self._verify_candidates(active_tracks, frame)
            out = PersonDetectionArray()
            out.header = msg.header

            if verified:
                # 匹配成功 → 取最佳匹配，锁定该 track_id
                best_tid, best_det, best_sim = verified[0]
                self._locked_id = best_tid
                self._lost_count = 0
                self._state = ST_TRACKING
                out.detections = [best_det]
                self._pub.publish(out)
                self.get_logger().info(
                    f'Face verified: Person ID {best_tid} '
                    f'(sim={best_sim:.3f}, thresh={self._sim_thresh}) -> TRACKING')
                return
            else:
                # 全不匹配 → 发布空结果
                self._pub.publish(out)

    # =====================================================================
    # 人脸验证辅助方法
    # =====================================================================

    def _crop_face_region(self, det: PersonDetection, frame):
        """
        根据人体检测框裁剪出人脸所在区域。
        
        YOLO 检测的是全身框，人脸位于上半部分。
        通过扩展 padding 确保裁剪区域包含人脸。
        
        参数:
            det:   人体检测结果
            frame: 完整相机帧 (H, W, 3)
        返回:
            裁剪后的 BGR 图像块，或 None（区域无效）
        """
        h, w = frame.shape[:2]
        bw, bh = det.bbox_width, det.bbox_height
        cx, cy = det.center_x, det.center_y
        pw = bw * self._pad      # 水平扩展
        ph = bh * self._pad      # 垂直扩展

        x1 = max(0, int(cx - bw / 2 - pw))
        y1 = max(0, int(cy - bh / 2 - ph))
        x2 = min(w, int(cx + bw / 2 + pw))
        y2 = min(h, int(cy - bh / 2 + bh * 0.4 + ph))  
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _extract_embedding(self, crop):
        """
        InsightFace 人脸特征提取。
        
        流程：
          1. 在裁剪区域中检测人脸
          2. 取置信度最高的人脸
          3. 返回 512 维 L2 归一化嵌入向量
        
        参数:
            crop: 裁剪后的 BGR 图像块
        返回:
            (normed_embedding, det_score) 元组，或 None
            normed_embedding: (512,) 归一化向量，可直接用于余弦相似度
        """
        if not self._ensure_model():
            return None
        faces = self._app.get(crop)
        if not faces:
            return None
        best = max(faces, key=lambda f: f.det_score)
        return best.normed_embedding, best.det_score

    def _match_any(self, emb):
        """
        将人脸嵌入向量与所有已注册人脸做余弦相似度比对。
        
        由于 InsightFace 输出的 normed_embedding 已是 L2 归一化向量（模长=1），
        向量点积 = cos(θ) = 余弦相似度。
        
        参数:
            emb: (512,) 待比对的归一化嵌入向量
        返回:
            float: 最高余弦相似度，范围 [-1, 1]，值越大越相似
        """
        best_sim = -1.0
        for ref in self._embeddings:
            sim = float(np.dot(emb, ref))   # 归一化向量点积 = 余弦相似度
            if sim > best_sim:
                best_sim = sim
        return best_sim

    # =====================================================================
    # ★ 批量验证人员 — 返回 (track_id, detection, similarity) 列表
    # =====================================================================

    def _verify_candidates(self, active_tracks, frame):
        """
        对所有活跃的人员 track 做人脸验证，返回匹配的列表。
        
        遍历每个活跃人员 → 裁剪人脸区域 → InsightFace 提取特征 → 与注册库比对。
        返回所有通过验证的 (track_id, detection, similarity)，
        按相似度从高到低排序，取最佳匹配。
        
        参数:
            active_tracks: {track_id: PersonDetection} 当前活跃人员映射
            frame:         当前相机帧 (BGR)
        返回:
            list[(track_id, PersonDetection, sim)]: 通过验证的人员列表
        """
        matched = []
        for tid, det in active_tracks.items():
            # 步骤1：裁剪人脸区域
            crop = self._crop_face_region(det, frame)
            if crop is None:
                continue

            # 步骤2：提取人脸嵌入
            result = self._extract_embedding(crop)
            if result is None:
                continue

            emb, score = result

            # 步骤3：与注册库比对
            sim = self._match_any(emb)
            if sim >= self._sim_thresh:
                self.get_logger().info(
                    f'Face MATCH: Person ID {tid}, sim={sim:.3f} '
                    f'(thresh={self._sim_thresh})')
                matched.append((tid, det, sim))
            else:
                self.get_logger().debug(
                    f'Face reject: Person ID {tid}, sim={sim:.3f}')

        # 按相似度从高到低排序，返回最佳匹配优先
        matched.sort(key=lambda x: x[2], reverse=True)
        return matched

    # =====================================================================
    # 人脸注册服务回调：/register_face
    # =====================================================================

    def _srv_register(self, request, response):
        """
        注册服务：拍摄当前相机帧中的人脸并录入数据库。
        
        流程：
          1. 确保 InsightFace 模型已加载
          2. 获取当前相机帧 → 全图检测人脸（不依赖 YOLO 框）
          3. 取置信度最高的人脸 → 提取 512 维嵌入向量
          4. 去重检查（与已有注册库比对，防止重复注册）
          5. 保存到内存列表和磁盘 .npy 文件
          6. 切换到 VERIFYING 状态
        """
        if not self._ensure_model():
            response.success = False
            response.message = 'Failed to load InsightFace model'
            return response

        with self._frame_lock:
            frame = self._latest_frame

        if frame is None:
            response.success = False
            response.message = 'No camera frame available'
            return response

        faces = self._app.get(frame.copy())
        if not faces:
            response.success = False
            response.message = 'No face detected in current frame'
            return response

        best = max(faces, key=lambda f: f.det_score)
        new_emb = best.normed_embedding.copy()

        # 去重：与已有注册人脸比较
        dup_sim = self._match_any(new_emb) if self._embeddings else -1.0
        if dup_sim >= self._sim_thresh:
            response.success = True
            response.message = (
                f'Face already registered (sim={dup_sim:.3f}), skipped. '
                f'Total faces: {len(self._embeddings)}')
            self.get_logger().info(response.message)
            return response

        self._embeddings.append(new_emb)
        self._state = ST_VERIFYING          # 切换到验证状态
        self._last_verify_time = None       # 重置验证计时器（立即开始验证）

        self._save_embeddings()

        box = best.bbox.astype(int)
        response.success = True
        response.message = (
            f'Face #{len(self._embeddings)} registered & saved: '
            f'score={best.det_score:.3f}, '
            f'box=[{box[0]},{box[1]},{box[2]},{box[3]}]. '
            f'Total faces: {len(self._embeddings)}')

        self.get_logger().info(response.message)
        return response

    # =====================================================================
    # 人脸清空服务回调：/clear_face
    # =====================================================================

    def _srv_clear(self, request, response):
        """
        清空服务：删除所有已注册人脸，清除追踪状态，回到 UNREGISTERED。
        """
        n = len(self._embeddings)
        self._embeddings = []               # 清空嵌入
        self._state = ST_UNREGISTERED       # 回到未注册
        self._locked_id = None              # 清除锁定ID
        self._lost_count = 0                # 清除丢失计数
        self._person_tracks.clear()         # 清除人员ID跟踪表
        self._delete_embeddings()           # 删除磁盘文件

        response.success = True
        response.message = f'Cleared {n} face(s), state -> UNREGISTERED'
        self.get_logger().info(response.message)
        return response


# =========================================================================
# 主函数
# =========================================================================

def main(args=None):
    """
    启动入口：使用 MultiThreadedExecutor 多线程运行。
    多线程保证图像回调和检测回调可以并行处理，互不阻塞。
    """
    rclpy.init(args=args)
    node = FaceVerifyNode()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
