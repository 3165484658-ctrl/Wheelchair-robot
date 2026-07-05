#!/usr/bin/env python3
"""
检测可视化节点
订阅相机图像和 person_detections，在图像上绘制 bbox 后发布
用于 rqt_image_view 查看检测效果
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetectionArray
from cv_bridge import CvBridge
import cv2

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


class DetectionVisNode(Node):
    def __init__(self):
        super().__init__('detection_vis_node')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('vis_topic', '/detection_vis/image')
        self.declare_parameter('max_boxes', 1)   # 只画最近的一个目标；debug 全类时可设为 50
        self.declare_parameter('show_class_name', False)  # 显示类别名（需 detector debug_all_classes=true）

        self.image_topic = self.get_parameter('image_topic').value
        self.detections_topic = self.get_parameter('detections_topic').value
        self.vis_topic = self.get_parameter('vis_topic').value
        self.max_boxes = self.get_parameter('max_boxes').value
        self.show_class = self.get_parameter('show_class_name').value

        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_detections = None

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10
        )
        self.det_sub = self.create_subscription(
            PersonDetectionArray,
            self.detections_topic,
            self.detections_callback,
            10
        )
        self.vis_pub = self.create_publisher(Image, self.vis_topic, 10)

        self.timer = self.create_timer(0.033, self.publish_vis)  # ~30Hz

        self.get_logger().info(
            f'Detection vis: {self.vis_topic} (view with rqt_image_view)'
        )

    def image_callback(self, msg: Image):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')

    def detections_callback(self, msg: PersonDetectionArray):
        self.latest_detections = msg

    def publish_vis(self):
        if self.latest_image is None:
            return

        vis = self.latest_image.copy()

        if self.latest_detections and self.latest_detections.detections:
            for i, det in enumerate(self.latest_detections.detections[: self.max_boxes]):
                cx = det.center_x
                cy = det.center_y
                w = det.bbox_width
                h = det.bbox_height
                x1 = int(cx - w / 2)
                y1 = int(cy - h / 2)
                x2 = int(cx + w / 2)
                y2 = int(cy + h / 2)

                color = (0, 255, 0) if (i == 0 or (hasattr(det, 'class_id') and det.class_id == 0)) else (0, 255, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                if self.show_class and hasattr(det, 'class_id') and 0 <= det.class_id < len(COCO_CLASSES):
                    label = f'{COCO_CLASSES[det.class_id]} {det.confidence:.2f}'
                else:
                    label = f'dist={det.estimated_distance:.1f}m conf={det.confidence:.2f}'
                cv2.putText(vis, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        else:
            cv2.putText(vis, 'No person detected', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'
        self.vis_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectionVisNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
