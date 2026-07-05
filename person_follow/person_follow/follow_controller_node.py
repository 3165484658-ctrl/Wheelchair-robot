#!/usr/bin/env python3
"""
跟随控制器节点
订阅人体检测 + local_costmap，发布 cmd_vel
实现：跟人 + 避障
"""

import rclpy
from rclpy.node import Node
from person_follow_msgs.msg import PersonDetectionArray
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Twist
import math
import numpy as np


class FollowControllerNode(Node):
    def __init__(self):
        super().__init__('follow_controller_node')

        self.declare_parameter('detections_topic', '/person_detections')
        self.declare_parameter('costmap_topic', '/local_costmap/costmap')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('max_linear_vel', 0.2)
        self.declare_parameter('max_angular_vel', 0.5)
        self.declare_parameter('target_distance', 1.5)   # 目标跟随时距人的距离
        self.declare_parameter('center_deadzone', 40)   # 图像中心死区（像素）
        self.declare_parameter('lost_timeout', 0.5)     # 检测丢失后停止的延迟（秒）
        self.declare_parameter('costmap_obstacle_threshold', 80)  # costmap 障碍阈值 0~100
        self.declare_parameter('obstacle_check_distance', 0.6)   # 前方检查障碍的距离

        self.detections_topic = self.get_parameter('detections_topic').value
        self.costmap_topic = self.get_parameter('costmap_topic').value
        self.cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.img_w = self.get_parameter('image_width').value
        self.img_h = self.get_parameter('image_height').value
        self.max_v = self.get_parameter('max_linear_vel').value
        self.max_w = self.get_parameter('max_angular_vel').value
        self.target_dist = self.get_parameter('target_distance').value
        self.deadzone = self.get_parameter('center_deadzone').value
        self.lost_timeout = self.get_parameter('lost_timeout').value
        self.obstacle_thresh = self.get_parameter('costmap_obstacle_threshold').value
        self.obstacle_check_dist = self.get_parameter('obstacle_check_distance').value

        self.costmap = None
        self.costmap_info = None
        self.last_detection_time = None

        self.det_sub = self.create_subscription(
            PersonDetectionArray,
            self.detections_topic,
            self.detections_callback,
            10
        )

        self.costmap_sub = self.create_subscription(
            OccupancyGrid,
            self.costmap_topic,
            self.costmap_callback,
            10
        )

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        self.timer = self.create_timer(0.05, self.control_loop)  # 20Hz
        self.current_target = None

        self.get_logger().info(
            f'Follow controller started, cmd_vel -> {self.cmd_vel_topic}'
        )

    def costmap_callback(self, msg: OccupancyGrid):
        self.costmap = msg
        self.costmap_info = {
            'width': msg.info.width,
            'height': msg.info.height,
            'resolution': msg.info.resolution,
            'origin_x': msg.info.origin.position.x,
            'origin_y': msg.info.origin.position.y,
        }

    def detections_callback(self, msg: PersonDetectionArray):
        if not msg.detections:
            self.current_target = None
            return
        self.current_target = msg.detections[0]
        self.last_detection_time = self.get_clock().now()

    def is_obstacle_ahead(self) -> bool:
        """检查前方是否有障碍物"""
        if self.costmap is None or self.costmap_info is None:
            return False

        res = self.costmap_info['resolution']
        ox = self.costmap_info['origin_x']
        oy = self.costmap_info['origin_y']
        w = self.costmap_info['width']
        h = self.costmap_info['height']

        # costmap 原点通常在机器人中心，前方为 x 正
        # 检查正前方若干格子
        center_x = w // 2
        center_y = h // 2
        check_cells = int(self.obstacle_check_dist / res)

        for i in range(1, min(check_cells, center_x)):
            idx = center_y * w + (center_x + i)
            if 0 <= idx < len(self.costmap.data):
                val = self.costmap.data[idx]
                if val > self.obstacle_thresh:
                    return True
        return False

    def control_loop(self):
        cmd = Twist()
        now = self.get_clock().now()

        if self.current_target is None:
            if self.last_detection_time is not None:
                if (now - self.last_detection_time).nanoseconds * 1e-9 > self.lost_timeout:
                    self.last_detection_time = None
            self.cmd_pub.publish(cmd)
            return

        target = self.current_target
        cx = target.center_x
        cy = target.center_y
        dist = target.estimated_distance
        img_center_x = self.img_w / 2.0

        # 1. 避障：前方有障碍物则减速/停止
        if self.is_obstacle_ahead():
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            self.cmd_pub.publish(cmd)
            return

        # 2. 角速度：人偏离图像中心 -> 转向
        offset_x = cx - img_center_x
        if abs(offset_x) < self.deadzone:
            cmd.angular.z = 0.0
        else:
            # 归一化到 -1~1
            norm = offset_x / (self.img_w / 2.0)
            cmd.angular.z = -np.clip(norm, -1.0, 1.0) * self.max_w

        # 3. 线速度：根据距离调整
        dist_error = dist - self.target_dist
        if dist_error > 0.5:
            cmd.linear.x = min(self.max_v, dist_error * 0.3)
        elif dist_error < -0.3:
            cmd.linear.x = max(0.0, dist_error * 0.2)
        else:
            cmd.linear.x = 0.0

        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = FollowControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
