#!/usr/bin/env python3
"""
Tracker visualization node.

Draws all raw detections (gray), locked target (green), and status text
onto the camera image. Displays via cv2.imshow and publishes to a ROS topic.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from person_follow_msgs.msg import PersonDetectionArray
from cv_bridge import CvBridge
import cv2


class TrackerVisNode(Node):
    def __init__(self):
        super().__init__('tracker_vis_node')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('tracked_topic', '/tracked_person')
        self.declare_parameter('fused_topic', '/fused_target')
        self.declare_parameter('vis_topic', '/tracker_vis/image')
        self.declare_parameter('show_window', True)
        self.declare_parameter('window_name', 'Person Tracker')

        img_topic = self.get_parameter('image_topic').value
        det_topic = self.get_parameter('detections_topic').value
        trk_topic = self.get_parameter('tracked_topic').value
        fused_topic = self.get_parameter('fused_topic').value
        vis_topic = self.get_parameter('vis_topic').value
        self.show_window = self.get_parameter('show_window').value
        self.win_name = self.get_parameter('window_name').value

        self.bridge = CvBridge()
        self.latest_image = None
        self.raw_dets = []
        self.tracked = None
        self.fused = None        # from fusion node (may be LiDAR-only)

        self.create_subscription(Image, img_topic, self._on_image, 10)
        self.create_subscription(PersonDetectionArray, det_topic, self._on_dets, 10)
        self.create_subscription(PersonDetectionArray, trk_topic, self._on_tracked, 10)
        self.create_subscription(PersonDetectionArray, fused_topic, self._on_fused, 10)
        self.vis_pub = self.create_publisher(Image, vis_topic, 10)

        self.timer = self.create_timer(0.033, self._render)  # ~30 Hz

        if self.show_window:
            cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)

        self.get_logger().info(
            f'Tracker vis started: window={self.show_window}, topic={vis_topic}'
        )

    def _on_image(self, msg: Image):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'CvBridge: {e}')

    def _on_dets(self, msg: PersonDetectionArray):
        self.raw_dets = list(msg.detections)

    def _on_tracked(self, msg: PersonDetectionArray):
        self.tracked = msg.detections[0] if msg.detections else None

    def _on_fused(self, msg: PersonDetectionArray):
        self.fused = msg.detections[0] if msg.detections else None

    def _draw_box(self, vis, det, color, thickness, label=None):
        cx, cy = det.center_x, det.center_y
        w, h = det.bbox_width, det.bbox_height
        x1, y1 = int(cx - w / 2), int(cy - h / 2)
        x2, y2 = int(cx + w / 2), int(cy + h / 2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        if label:
            cv2.putText(vis, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _render(self):
        if self.latest_image is None:
            return

        vis = self.latest_image.copy()
        h_img, w_img = vis.shape[:2]

        # Draw raw detections in gray
        for det in self.raw_dets:
            self._draw_box(vis, det, (160, 160, 160), 1)

        # Draw locked target in green with info
        if self.tracked is not None:
            d = self.tracked
            label = f'{d.estimated_distance:.1f}m  {d.confidence:.0%}'
            self._draw_box(vis, d, (0, 255, 0), 3, label)
            cx, cy = int(d.center_x), int(d.center_y)
            cv2.drawMarker(vis, (cx, cy), (0, 255, 0),
                           cv2.MARKER_CROSS, 20, 2)

        # Fusion state overlay
        fused = self.fused
        if fused is not None and fused.class_id < 0:
            # LiDAR recovery mode — orange vertical line at virtual bearing
            lx = int(fused.center_x)
            cv2.line(vis, (lx, 0), (lx, h_img), (0, 165, 255), 2)
            cv2.putText(vis, 'LIDAR RECOVERY', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)
        elif self.tracked is None and fused is None:
            cv2.putText(vis, 'No target', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif self.tracked is not None:
            state_label = 'TRACKING+LIDAR' if (fused and fused.class_id >= 0) else 'TRACKING'
            cv2.putText(vis, state_label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        # Detection count
        cv2.putText(vis, f'det: {len(self.raw_dets)}', (w_img - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

        # Publish
        out_msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        out_msg.header.stamp = self.get_clock().now().to_msg()
        out_msg.header.frame_id = 'camera_link'
        self.vis_pub.publish(out_msg)

        # Show on screen
        if self.show_window:
            cv2.imshow(self.win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.get_logger().info('Quit requested via window')
                raise SystemExit

    def destroy_node(self):
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TrackerVisNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
