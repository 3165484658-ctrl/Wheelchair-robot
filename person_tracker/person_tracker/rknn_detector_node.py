#!/usr/bin/env python3
"""
RKNN YOLOv8 person detector for RK3588.

Key differences from the old person_follow version:
  - Input defaults to NHWC (1, H, W, 3) which is what most RKNN models expect.
  - Output format auto-detected (NCHW/NHWC) based on tensor channel dimensions.
  - Self-contained post-processing, no dependency on rknn_model_zoo.
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray
from cv_bridge import CvBridge

IMG_SIZE = 640
PERSON_CLS = 0
DFL_REG_MAX = 16


# ---------------------------------------------------------------------------
# YOLOv8 post-processing utilities
# ---------------------------------------------------------------------------

def letterbox(img, size=IMG_SIZE, pad_val=114):
    """Letterbox resize keeping aspect ratio. Returns (padded_img, scale, pad_w, pad_h)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    pad_h, pad_w = (size - nh) // 2, (size - nw) // 2
    canvas[pad_h:pad_h + nh, pad_w:pad_w + nw] = resized
    return canvas, scale, pad_w, pad_h


def unletterbox(boxes, scale, pad_w, pad_h, orig_h, orig_w):
    """Map boxes from letterbox coords back to original image coords."""
    if len(boxes) == 0:
        return boxes
    b = boxes.copy().astype(np.float32)
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_w) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_h) / scale
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, orig_w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, orig_h)
    return b


def _dfl(x):
    """Distribution Focal Loss: (N, 4*reg_max) -> (N, 4) distance values."""
    n = x.shape[0]
    x = x.reshape(n, 4, DFL_REG_MAX).astype(np.float32)
    xmax = x.max(axis=2, keepdims=True)
    exp = np.exp(x - xmax)
    sm = exp / (exp.sum(axis=2, keepdims=True) + 1e-8)
    w = np.arange(DFL_REG_MAX, dtype=np.float32)
    return (sm * w).sum(axis=2)


def parse_outputs(outputs):
    """
    Pair RKNN YOLOv8 outputs into 3 (box, cls) tuples, largest feature map first.
    Supports both 6-output (box+cls × 3) and 9-output (box+cls+obj × 3) models.
    Tensors are classified by channel dim: 64→box, 80→cls, others ignored.
    Handles both NCHW and NHWC layouts.
    """
    tensors = [o if o.ndim == 4 else o[np.newaxis] for o in outputs]

    # Try NCHW first (shape[1] is channel dim)
    box_ts = sorted([t for t in tensors if t.shape[1] == 64],
                    key=lambda t: t.shape[2] * t.shape[3], reverse=True)
    cls_ts = sorted([t for t in tensors if t.shape[1] == 80],
                    key=lambda t: t.shape[2] * t.shape[3], reverse=True)

    if len(box_ts) == 3 and len(cls_ts) == 3:
        ignored = len(tensors) - len(box_ts) - len(cls_ts)
        if ignored:
            import logging
            logging.getLogger('rknn_det').debug(
                f'Ignored {ignored} extra tensors (objectness etc.)')
        return list(zip(box_ts, cls_ts))

    # Fallback: try NHWC (shape[3] is channel dim)
    box_ts = sorted([t.transpose(0, 3, 1, 2) for t in tensors
                     if t.shape[3] == 64 and t.shape[1] not in (64, 80)],
                    key=lambda t: t.shape[2] * t.shape[3], reverse=True)
    cls_ts = sorted([t.transpose(0, 3, 1, 2) for t in tensors
                     if t.shape[3] == 80 and t.shape[1] not in (64, 80)],
                    key=lambda t: t.shape[2] * t.shape[3], reverse=True)

    if len(box_ts) == 3 and len(cls_ts) == 3:
        return list(zip(box_ts, cls_ts))

    raise RuntimeError(
        f'Cannot parse outputs: need 3 box(ch=64) + 3 cls(ch=80) tensors. '
        f'Shapes: {[o.shape for o in outputs]}'
    )


def _nms(boxes, scores, thresh):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        order = order[np.where(iou <= thresh)[0] + 1]
    return np.array(keep, dtype=np.intp)


def decode_yolov8(outputs, conf_thresh=0.25, iou_thresh=0.45):
    """
    Full YOLOv8 decode: DFL box regression + class scores + NMS.
    Returns (boxes_xyxy, scores, class_ids) in letterbox pixel coords.
    """
    pairs = parse_outputs(outputs)
    strides = [8, 16, 32]
    all_boxes, all_scores, all_cls = [], [], []

    for (box_feat, cls_feat), stride in zip(pairs, strides):
        _, _, gh, gw = box_feat.shape

        # (64, gh*gw) -> (gh*gw, 64) -> DFL -> (gh*gw, 4)
        box_flat = box_feat[0].reshape(64, -1).T
        dists = _dfl(box_flat)

        # (80, gh*gw) -> (gh*gw, 80)
        cls_flat = cls_feat[0].reshape(80, -1).T.astype(np.float32)

        # Grid centres
        yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing='ij')
        grid = np.stack([xv.ravel(), yv.ravel()], axis=1).astype(np.float32)
        ct = grid + 0.5

        # Decode to xyxy (pixel coords on the 640x640 letterbox)
        x1y1 = (ct - dists[:, :2]) * stride
        x2y2 = (ct + dists[:, 2:]) * stride
        boxes = np.concatenate([x1y1, x2y2], axis=1)

        max_sc = cls_flat.max(axis=1)
        cls_id = cls_flat.argmax(axis=1)

        mask = max_sc >= conf_thresh
        all_boxes.append(boxes[mask])
        all_scores.append(max_sc[mask])
        all_cls.append(cls_id[mask])

    if not any(len(b) > 0 for b in all_boxes):
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int32)

    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    cls_ids = np.concatenate(all_cls).astype(np.int32)

    # Per-class NMS
    keep = []
    for c in np.unique(cls_ids):
        idx = np.where(cls_ids == c)[0]
        k = _nms(boxes[idx], scores[idx], iou_thresh)
        keep.extend(idx[k].tolist())
    keep = np.array(keep, dtype=np.intp)

    return boxes[keep], scores[keep], cls_ids[keep]


# ---------------------------------------------------------------------------
# ROS 2 Node
# ---------------------------------------------------------------------------

class RknnDetectorNode(Node):
    def __init__(self):
        super().__init__('rknn_detector_node')

        self.declare_parameter('model_path',
                               '/home/ztl/ros2_ws/src/person_follow/model/yolov8.rknn')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('confidence_threshold', 0.45)
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('max_detections', 10)
        self.declare_parameter('person_only', True)
        self.declare_parameter('input_nhwc', True)
        self.declare_parameter('person_height_m', 1.65)
        self.declare_parameter('focal_length', 500.0)

        model_path = self.get_parameter('model_path').value
        img_topic = self.get_parameter('image_topic').value
        det_topic = self.get_parameter('detections_topic').value
        self.conf_thresh = self.get_parameter('confidence_threshold').value
        self.nms_thresh = self.get_parameter('nms_threshold').value
        self.max_det = self.get_parameter('max_detections').value
        self.person_only = self.get_parameter('person_only').value
        self.input_nhwc = self.get_parameter('input_nhwc').value
        self.person_h = self.get_parameter('person_height_m').value
        self.focal = self.get_parameter('focal_length').value

        self.bridge = CvBridge()
        self._first_frame = True

        # Load RKNN model
        from rknnlite.api import RKNNLite
        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f'load_rknn failed ({ret}) for {model_path}')
        ret = self.rknn.init_runtime()
        if ret != 0:
            raise RuntimeError(f'init_runtime failed ({ret})')
        self.get_logger().info(
            f'RKNN loaded: {model_path}  input_nhwc={self.input_nhwc}'
        )

        self.sub = self.create_subscription(Image, img_topic, self.on_image, 10)
        self.pub = self.create_publisher(PersonDetectionArray, det_topic, 10)

    def _estimate_distance(self, h_px):
        if h_px <= 0:
            return 15.0
        return float(np.clip(self.focal * self.person_h / h_px, 0.3, 15.0))

    def on_image(self, msg: Image):
        try:
            img_bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge: {e}')
            return

        orig_h, orig_w = img_bgr.shape[:2]
        log_first = self._first_frame
        if self._first_frame:
            self._first_frame = False
            self.get_logger().info(f'First frame: {orig_w}x{orig_h}')

        # Letterbox + BGR->RGB
        lb, scale, pad_w, pad_h = letterbox(img_bgr, IMG_SIZE)
        img_rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)

        # Prepare input tensor
        if self.input_nhwc:
            inp = np.expand_dims(img_rgb, 0).astype(np.uint8)   # (1,640,640,3)
        else:
            inp = img_rgb.transpose(2, 0, 1)[np.newaxis].astype(np.uint8)  # (1,3,640,640)

        outputs = self.rknn.inference(inputs=[inp])
        if outputs is None:
            self._publish_empty(msg.header)
            return

        if log_first:
            self.get_logger().info(
                f'Model outputs ({len(outputs)} tensors): '
                f'{[o.shape for o in outputs]}'
            )

        boxes, scores, cls_ids = decode_yolov8(
            outputs, self.conf_thresh, self.nms_thresh
        )

        if len(boxes) == 0:
            self._publish_empty(msg.header)
            return

        # Map back to original image coords
        boxes = unletterbox(boxes, scale, pad_w, pad_h, orig_h, orig_w)

        # Build detections
        dets = []
        for (x1, y1, x2, y2), sc, cid in zip(boxes, scores, cls_ids):
            cid = int(cid)
            if self.person_only and cid != PERSON_CLS:
                continue
            d = PersonDetection()
            d.header = msg.header
            d.center_x = float((x1 + x2) / 2)
            d.center_y = float((y1 + y2) / 2)
            d.bbox_width = float(x2 - x1)
            d.bbox_height = float(y2 - y1)
            d.estimated_distance = self._estimate_distance(float(y2 - y1))
            d.confidence = float(sc)
            d.class_id = cid
            dets.append(d)

        # Sort by distance (closest first), keep top N
        dets.sort(key=lambda d: d.estimated_distance)
        dets = dets[:self.max_det]

        out = PersonDetectionArray()
        out.header = msg.header
        out.detections = dets
        self.pub.publish(out)

    def _publish_empty(self, header):
        out = PersonDetectionArray()
        out.header = header
        out.detections = []
        self.pub.publish(out)

    def destroy_node(self):
        if hasattr(self, 'rknn') and self.rknn is not None:
            self.rknn.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RknnDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
