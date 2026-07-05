#!/usr/bin/env python3
"""
人体检测节点 - RKNN + YOLOv8
使用 NPU 加速，需安装 rknn-toolkit-lite2 和 yolov8.rknn 模型
"""

import os
import sys

# 添加 rknn_model_zoo 路径，优先用 coco_utils 保证与官方 letterbox 一致
_co = None
for base in ['/usr/share/rknn_model_zoo', os.path.expanduser('~/rknn_model_zoo')]:
    if not os.path.exists(base):
        continue
    if base not in sys.path:
        sys.path.insert(0, base)
    for candidate in [base, os.path.join(base, 'common')]:
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
        try:
            from py_utils.coco_utils import COCO_test_helper
            _co = COCO_test_helper(enable_letter_box=True)
            break
        except ImportError:
            pass
    if _co is not None:
        break

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray
from cv_bridge import CvBridge
import cv2
import numpy as np

PERSON_CLASS_ID = 0
IMG_SIZE = (640, 640)
OBJ_THRESH, NMS_THRESH = 0.25, 0.45

COCO_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
)


def dfl_numpy(position):
    n, c, h, w = position.shape
    y = position.reshape(n, 4, c // 4, h, w).astype(np.float32)
    y_max = np.max(y, axis=2, keepdims=True)
    y = np.exp(y - y_max) / (np.sum(np.exp(y - y_max), axis=2, keepdims=True) + 1e-8)
    acc = np.arange(c // 4, dtype=np.float32).reshape(1, 1, -1, 1, 1)
    return np.sum(y * acc, axis=2)


def box_process(position):
    gh, gw = position.shape[2:4]
    col, row = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
    grid = np.stack([col, row], axis=0).reshape(1, 2, gh, gw)
    stride = np.array([IMG_SIZE[1] // gh, IMG_SIZE[0] // gw], dtype=np.float32).reshape(1, 2, 1, 1)
    pos = dfl_numpy(position)
    xy1 = (grid + 0.5 - pos[:, :2]) * stride
    xy2 = (grid + 0.5 + pos[:, 2:4]) * stride
    return np.concatenate([xy1, xy2], axis=1)


def filter_boxes(boxes, class_probs, obj_thresh):
    """class_probs: [N, 80] 每行 80 类置信度"""
    cls_max = np.max(class_probs, axis=-1)
    cls = np.argmax(class_probs, axis=-1)
    mask = cls_max >= obj_thresh
    return boxes[mask], cls[mask], cls_max[mask]


def nms_boxes(boxes, scores, thresh):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return np.array(keep)


def post_process(outputs, obj_thresh=OBJ_THRESH, nms_thresh=NMS_THRESH, swap_box_xy=False):
    nb, ppb = 3, len(outputs) // 3
    all_boxes = np.concatenate([box_process(outputs[i * ppb]).reshape(-1, 4) for i in range(nb)])
    if swap_box_xy:
        # DFL 输出为 [y1,x1,y2,x2] 时，交换为 [x1,y1,x2,y2]
        all_boxes = all_boxes[:, [1, 0, 3, 2]]
    all_conf = np.concatenate([outputs[i * ppb + 1].transpose(0, 2, 3, 1).reshape(-1, 80) for i in range(nb)])
    boxes, cls, scores = filter_boxes(all_boxes, all_conf, obj_thresh)
    if len(boxes) == 0:
        return None, None, None
    keep_list = []
    for c in set(cls):
        idx = np.where(cls == c)[0]
        k = nms_boxes(boxes[idx], scores[idx], nms_thresh)
        keep_list.extend(idx[k])
    return boxes[keep_list], cls[keep_list], scores[keep_list]


def letterbox(img, new_shape=IMG_SIZE):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(h * r), int(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((new_shape[0], new_shape[1], 3), dtype=np.uint8)
    dh, dw = (new_shape[0] - nh) // 2, (new_shape[1] - nw) // 2
    out[dh:dh + nh, dw:dw + nw] = resized
    return out, (r, dw, dh, nh, nw)


def scale_boxes(boxes, params, oh, ow):
    if len(boxes) == 0:
        return boxes
    r, dw, dh = params[0], params[1], params[2]
    b = boxes.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - dw) / r
    b[:, [1, 3]] = (b[:, [1, 3]] - dh) / r
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, ow)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, oh)
    return b


class PersonDetectorRknnNode(Node):
    def __init__(self):
        super().__init__('person_detector_rknn_node')
        self.declare_parameter('model_path', '/usr/share/rknn_model_zoo/examples/yolov8/model/yolov8.rknn')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('nms_threshold', 0.35)
        self.declare_parameter('max_detections', 10)
        self.declare_parameter('smoothing_alpha', 0.4)  # EMA 系数，0=关闭 0.3~0.5 平滑框
        self.declare_parameter('debug_all_classes', False)  # true=发布全部 80 类，用于调试
        self.declare_parameter('swap_box_xy', False)       # 若 DFL 输出为 [y,x,y,x]，设为 true
        self.declare_parameter('swap_xy_output', False)    # 框在对角线上时，输出前交换 x/y
        self.declare_parameter('person_height_m', 1.65)
        self.declare_parameter('focal_length', 500.0)

        mp = self.get_parameter('model_path').value
        self.img_topic = self.get_parameter('image_topic').value
        self.det_topic = self.get_parameter('detections_topic').value
        self.conf_thresh = self.get_parameter('confidence_threshold').value
        self.nms_thresh = self.get_parameter('nms_threshold').value
        self.max_det = self.get_parameter('max_detections').value
        self.smooth_alpha = self.get_parameter('smoothing_alpha').value
        self.debug_all = self.get_parameter('debug_all_classes').value
        self.swap_box_xy = self.get_parameter('swap_box_xy').value
        self.swap_xy_output = self.get_parameter('swap_xy_output').value
        self.person_h = self.get_parameter('person_height_m').value
        self.focal = self.get_parameter('focal_length').value

        self.bridge = CvBridge()
        from rknnlite.api import RKNNLite
        self.rknn = RKNNLite()
        if self.rknn.load_rknn(mp) != 0:
            raise RuntimeError('load_rknn failed')
        if self.rknn.init_runtime() != 0:
            raise RuntimeError('init_runtime failed')
        # 验证为 YOLOv8 模型：做一次空推理检查输出格式（RFB 等模型会在此失败）
        dummy = np.zeros((1, 3, IMG_SIZE[0], IMG_SIZE[1]), dtype=np.uint8)
        try:
            outs = self.rknn.inference(inputs=[dummy])
            if outs is None or len(outs) < 6:
                raise ValueError('output count')
            s = outs[0].shape
            if len(s) < 4 or s[2] * s[3] < 4:
                raise ValueError('output shape')
        except (ValueError, IndexError, Exception) as e:
            raise RuntimeError(
                f'模型 {mp} 不是 YOLOv8 格式！person_detector_rknn_node 仅支持 yolov8.rknn。'
                f'RFB/RetinaFace 等模型输出格式不同。请修改 follow_params.yaml 中 model_path 为 yolov8.rknn'
            ) from e
        self.get_logger().info(f'RKNN loaded: {mp} (YOLOv8)')
        if self.swap_box_xy or self.swap_xy_output:
            self.get_logger().info(f'坐标修正: swap_box_xy={self.swap_box_xy}, swap_xy_output={self.swap_xy_output}')

        self._first_frame = True
        self._prev_cx = self._prev_cy = self._prev_w = self._prev_h = 0.0
        self._prev_valid = False
        self.image_sub = self.create_subscription(Image, self.img_topic, self.image_callback, 10)
        self.pub = self.create_publisher(PersonDetectionArray, self.det_topic, 10)

    def est_dist(self, h_px):
        if h_px <= 0:
            return 10.0
        return max(0.5, min((self.focal * self.person_h) / h_px, 10.0))

    def image_callback(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge: {e}')
            return
        oh, ow = img.shape[:2]
        if self._first_frame:
            self._first_frame = False
            self.get_logger().info(f'Camera resolution: {ow}x{oh} (需与 follow_params 中 width/height 一致)')
            self.get_logger().info(f'Letterbox: {"coco_utils" if _co else "builtin"}')
        use_coco = False
        if _co is not None:
            try:
                lb = _co.letter_box(im=img.copy(), new_shape=(IMG_SIZE[1], IMG_SIZE[0]), pad_color=(0, 0, 0))
                use_coco = True
            except Exception:
                lb, params = letterbox(img)
        else:
            lb, params = letterbox(img)
        img_rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        # RKNN 需要 4D 输入 NCHW: (1, 3, H, W)
        img_nchw = img_rgb.transpose(2, 0, 1)[np.newaxis, ...].astype(np.uint8)
        outputs = self.rknn.inference(inputs=[img_nchw])
        if outputs is None:
            out = PersonDetectionArray()
            out.header = msg.header
            out.detections = []
            self.pub.publish(out)
            return
        boxes, cls, scores = post_process(
            outputs, obj_thresh=self.conf_thresh, nms_thresh=self.nms_thresh,
            swap_box_xy=self.swap_box_xy
        )

        dets = []
        if boxes is not None:
            if self.swap_xy_output:
                # 框在对角线上：模型输出为 [y1,x1,y2,x2]，交换为 [x1,y1,x2,y2]
                boxes = boxes[:, [1, 0, 3, 2]]
            if use_coco and _co is not None:
                boxes = _co.get_real_box(boxes)
            else:
                boxes = scale_boxes(boxes, params, oh, ow)
            for (x1, y1, x2, y2), c, sc in zip(boxes, cls, scores):
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                ci = int(c)
                if not self.debug_all and ci != PERSON_CLASS_ID:
                    continue
                d = PersonDetection()
                d.header = msg.header
                d.center_x = float((x1 + x2) / 2)
                d.center_y = float((y1 + y2) / 2)
                d.bbox_width = float(x2 - x1)
                d.bbox_height = float(y2 - y1)
                d.estimated_distance = float(self.est_dist(float(y2 - y1)))
                d.confidence = float(sc)
                d.class_id = ci
                dets.append(d)
        # person 优先，再按距离
        dets.sort(key=lambda x: (0 if x.class_id == PERSON_CLASS_ID else 1, x.estimated_distance))
        limit = 50 if self.debug_all else self.max_det
        dets = dets[: limit]

        # EMA 平滑最近目标（仅 person 模式，debug 全类时跳过）
        if dets and self.smooth_alpha > 0 and not self.debug_all:
            d0 = dets[0]
            cx, cy = d0.center_x, d0.center_y
            w, h = d0.bbox_width, d0.bbox_height
            if self._prev_valid:
                alpha = self.smooth_alpha
                cx = alpha * cx + (1 - alpha) * self._prev_cx
                cy = alpha * cy + (1 - alpha) * self._prev_cy
                w = alpha * w + (1 - alpha) * self._prev_w
                h = alpha * h + (1 - alpha) * self._prev_h
            self._prev_cx, self._prev_cy = cx, cy
            self._prev_w, self._prev_h = w, h
            self._prev_valid = True
            d0.center_x = float(cx)
            d0.center_y = float(cy)
            d0.bbox_width = float(w)
            d0.bbox_height = float(h)
            d0.estimated_distance = float(self.est_dist(h))
        elif not dets:
            self._prev_valid = False

        out = PersonDetectionArray()
        out.header = msg.header
        out.detections = dets
        self.pub.publish(out)

    def destroy_node(self):
        if hasattr(self, 'rknn') and self.rknn is not None:
            self.rknn.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PersonDetectorRknnNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
