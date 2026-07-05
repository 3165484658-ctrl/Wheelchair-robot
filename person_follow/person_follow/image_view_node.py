#!/usr/bin/env python3
"""
简易图像查看节点
订阅图像话题，用 OpenCV 窗口显示 或 保存到文件（无显示环境时用 save_mode）
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os


class ImageViewNode(Node):
    def __init__(self):
        super().__init__('image_view_node')

        self.declare_parameter('image_topic', '/detection_vis/image')
        self.declare_parameter('save_mode', False)   # True=保存到文件，无GUI时用
        self.declare_parameter('save_path', '/tmp/detection_vis.jpg')

        topic = self.get_parameter('image_topic').value
        self.save_mode = self.get_parameter('save_mode').value
        self.save_path = self.get_parameter('save_path').value

        self.bridge = CvBridge()
        self.window_name = 'Person Follow - Image View'
        self.frame_count = 0

        self.sub = self.create_subscription(
            Image,
            topic,
            self.image_callback,
            10
        )

        if not self.save_mode:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        if self.save_mode:
            self.get_logger().info(
                f'Save mode: writing to {self.save_path} (update every frame)'
            )
        else:
            self.get_logger().info(f'Viewing {topic} (press q in window to exit)')

    def image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        self.frame_count += 1
        if self.frame_count <= 3:
            self.get_logger().info(f'Received frame #{self.frame_count}')

        if self.save_mode:
            cv2.imwrite(self.save_path, cv_image)
        else:
            cv2.imshow(self.window_name, cv_image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()

    def destroy_node(self):
        if not self.save_mode:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ImageViewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
