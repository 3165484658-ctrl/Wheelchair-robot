#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ÊÖÍÆ³µ²âÀï³Ì¼ÆÎó²î£º°´»Ø³µ¼ÇÂ¼Æðµã£¬ÍÆ1mÔÙ°´»Ø³µ£¬´òÓ¡Àï³Ì¼Æ×ßµÄ¾àÀë¡£"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import math
import threading


class OdomMeasure(Node):
    def __init__(self):
        super().__init__('odom_measure')
        self.sub = self.create_subscription(Odometry, '/odom', self.odom_cb, 10)
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.start = None

    def odom_cb(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        # È¡ yaw
        ox = msg.pose.pose.orientation.x
        oy = msg.pose.pose.orientation.y
        oz = msg.pose.pose.orientation.z
        ow = msg.pose.pose.orientation.w
        siny = 2.0 * (ow * oz + ox * oy)
        cosy = 1.0 - 2.0 * (oy * oy + oz * oz)
        self.th = math.atan2(siny, cosy)

    def run(self):
        input("°´ Enter ¼ÇÂ¼Æðµã£¨°Ñ»úÆ÷ÈË·Åµ½Æðµã£©...")
        self.start = (self.x, self.y, self.th)
        print(f"Æðµã: x={self.x:.4f}, y={self.y:.4f}, yaw={math.degrees(self.th):.1f}¡ã")
        print()

        input("ÓÃÊÖÍÆ»úÆ÷ÈËÇ°½ø 1m£¬Í£ÎÈºó°´ Enter ¼ÇÂ¼ÖÕµã...")
        end = (self.x, self.y, self.th)
        dx = self.x - self.start[0]
        dy = self.y - self.start[1]
        dist = math.hypot(dx, dy)
        print(f"ÖÕµã: x={self.x:.4f}, y={self.y:.4f}, yaw={math.degrees(self.th):.1f}¡ã")
        print()
        print(f"¦¤x={dx:.4f}, ¦¤y={dy:.4f}")
        print(f"×ÜÎ»ÒÆ£¨Å·¼¸ÀïµÃ¾àÀë£©: {dist:.4f} m")
        print()

        # ÑØÆðµã³¯ÏòµÄ·ÖÁ¿£¨ÀíÏëÇé¿öÊÇ´¿Ç°ÒÆ£¬Õâ¸ö¡Ö×ÜÎ»ÒÆ£©
        forward = dx * math.cos(self.start[2]) + dy * math.sin(self.start[2])
        print(f"ÑØÇ°½ø·½Ïò·ÖÁ¿: {forward:.4f} m")
        print()

        if dist > 0.01:
            ratio = 1.0 / dist
            print(f"¡ú Àï³Ì¼Æ±¨ {dist:.3f}m / Êµ¼Ê 1.0m£¬±ÈÀý = {dist:.3f}")
            print(f"¡ú ÐÞÕýÏµÊý = {ratio:.4f}")
            print(f"¡ú ½¨Òé WHEEL_RADIUS ¸ÄÎª: {0.075 * ratio:.5f}")
            print(f"  (»ò REDUCTION_RATIO ¸ÄÎª: {16.75 / ratio:.2f})")

        self.get_logger().info("Íê³É£¬Ctrl+C ÍË³ö")


def main():
    rclpy.init()
    node = OdomMeasure()
    t = threading.Thread(target=lambda: rclpy.spin(node), daemon=True)
    t.start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()

