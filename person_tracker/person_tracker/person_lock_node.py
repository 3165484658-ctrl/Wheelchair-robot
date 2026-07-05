#!/usr/bin/env python3
"""
Person lock-on tracker.

Subscribes to raw detections, locks onto one person via IoU matching,
and publishes a single tracked target. Re-acquires when the target is lost.
"""

import rclpy
from rclpy.node import Node
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray


def _iou(a, b):
    """Compute IoU between two (cx, cy, w, h) targets."""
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


class PersonLockNode(Node):
    def __init__(self):
        super().__init__('person_lock_node')

        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('tracked_topic', '/tracked_person')
        self.declare_parameter('iou_threshold', 0.25)
        self.declare_parameter('max_lost_frames', 15)
        self.declare_parameter('smoothing_alpha', 0.5)
        self.declare_parameter('lock_strategy', 'largest')  # largest | closest | center

        det_topic = self.get_parameter('detections_topic').value
        trk_topic = self.get_parameter('tracked_topic').value
        self.iou_thresh = self.get_parameter('iou_threshold').value
        self.max_lost = self.get_parameter('max_lost_frames').value
        self.alpha = self.get_parameter('smoothing_alpha').value
        self.strategy = self.get_parameter('lock_strategy').value

        self._locked = None          # PersonDetection or None
        self._lost_count = 0
        self._track_id = 0

        self.sub = self.create_subscription(
            PersonDetectionArray, det_topic, self.on_detections, 10
        )
        self.pub = self.create_publisher(PersonDetectionArray, trk_topic, 10)

        self.get_logger().info(
            f'Person lock node started: strategy={self.strategy}, '
            f'iou_thresh={self.iou_thresh}, max_lost={self.max_lost}'
        )

    def _pick_target(self, dets):
        """Choose the best initial target from candidates."""
        if not dets:
            return None
        if self.strategy == 'closest':
            return min(dets, key=lambda d: d.estimated_distance)
        if self.strategy == 'center':
            return min(dets, key=lambda d: abs(d.center_x - 320))
        # Default: largest bbox area
        return max(dets, key=lambda d: d.bbox_width * d.bbox_height)

    def _smooth(self, prev, cur):
        """EMA smooth between previous and current detection."""
        a = self.alpha
        out = PersonDetection()
        out.header = cur.header
        out.center_x = a * cur.center_x + (1 - a) * prev.center_x
        out.center_y = a * cur.center_y + (1 - a) * prev.center_y
        out.bbox_width = a * cur.bbox_width + (1 - a) * prev.bbox_width
        out.bbox_height = a * cur.bbox_height + (1 - a) * prev.bbox_height
        out.estimated_distance = a * cur.estimated_distance + (1 - a) * prev.estimated_distance
        out.confidence = cur.confidence
        out.class_id = cur.class_id
        return out

    def on_detections(self, msg: PersonDetectionArray):
        dets = list(msg.detections)
        header = msg.header

        if not dets:
            self._lost_count += 1
            if self._lost_count > self.max_lost:
                if self._locked is not None:
                    self.get_logger().info('Target lost, unlocking')
                self._locked = None
            self._publish(header)
            return

        if self._locked is None:
            # No target locked - acquire one
            self._locked = self._pick_target(dets)
            self._track_id += 1
            self._lost_count = 0
            self.get_logger().info(
                f'Locked target #{self._track_id} '
                f'({self._locked.bbox_width:.0f}x{self._locked.bbox_height:.0f})'
            )
            self._publish(header)
            return

        # Find best IoU match to current locked target
        best_iou = 0.0
        best_det = None
        for d in dets:
            v = _iou(self._locked, d)
            if v > best_iou:
                best_iou = v
                best_det = d

        if best_iou >= self.iou_thresh and best_det is not None:
            self._locked = self._smooth(self._locked, best_det)
            self._lost_count = 0
        else:
            self._lost_count += 1
            if self._lost_count > self.max_lost:
                self.get_logger().info('Target lost, unlocking for re-verification')
                self._locked = None
                self._lost_count = 0

        self._publish(header)

    def _publish(self, header):
        out = PersonDetectionArray()
        out.header = header
        if self._locked is not None:
            self._locked.header = header
            out.detections = [self._locked]
        else:
            out.detections = []
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = PersonLockNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
