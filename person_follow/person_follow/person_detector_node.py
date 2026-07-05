#!/usr/bin/env python3
"""
人体检测节点
订阅相机图像，发布 PersonDetectionArray
第一版使用 OpenCV HOG 检测器，后续可替换为 RKNN+YOLOv8
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetection, PersonDetectionArray
from cv_bridge import CvBridge
import cv2
import numpy as np


class PersonDetectorNode(Node):
    def __init__(self):
        super().__init__('person_detector_node')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('person_height_m', 1.65)  # 假设人体高度，用于距离估计
        self.declare_parameter('focal_length', 500.0)   # 相机焦距（像素），需根据实际标定

        self.image_topic = self.get_parameter('image_topic').value
        self.detections_topic = self.get_parameter('detections_topic').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        self.person_height = self.get_parameter('person_height_m').value
        self.focal_length = self.get_parameter('focal_length').value

        self.bridge = CvBridge()
        # OpenCV 内置 HOG 人体检测器（第一版，后续可换 RKNN）
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10
        )

        self.detections_pub = self.create_publisher(
            PersonDetectionArray,
            self.detections_topic,
            10
        )

        self.get_logger().info(
            f'Person detector started, subscribed to {self.image_topic}, '
            f'publishing to {self.detections_topic}'
        )

    def estimate_distance(self, bbox_height_px: float) -> float:
        """根据 bbox 高度估计距离：distance = focal * real_height / bbox_height"""
        if bbox_height_px <= 0:
            return 10.0  # 默认较远
        dist = (self.focal_length * self.person_height) / bbox_height_px
        return max(0.5, min(dist, 10.0))  # 限制在 0.5~10m

    def image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        # 缩小图像加速检测（HOG 对尺度敏感）
        scale = 0.5
        small = cv2.resize(gray, None, fx=scale, fy=scale)
        win_stride = (8, 8)
        padding = (8, 8)

        boxes, weights = self.hog.detectMultiScale(
            small, winStride=win_stride, padding=padding, scale=1.05
        )

        detections = []
        h_img, w_img = cv_image.shape[:2]

        for (x, y, w, h), conf in zip(boxes, weights):
            if conf < self.conf_threshold:
                continue
            # 缩放回原图坐标
            x, y, w, h = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
            center_x = x + w / 2.0
            center_y = y + h / 2.0

            det = PersonDetection()
            det.header = msg.header
            det.center_x = float(center_x)
            det.center_y = float(center_y)
            det.bbox_width = float(w)
            det.bbox_height = float(h)
            det.estimated_distance = self.estimate_distance(float(h))
            det.confidence = float(conf)
            detections.append(det)

        # 按距离排序，选最近的作为主要跟踪目标
        detections.sort(key=lambda d: d.estimated_distance)

        out = PersonDetectionArray()
        out.header = msg.header
        out.detections = detections
        self.detections_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = PersonDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
