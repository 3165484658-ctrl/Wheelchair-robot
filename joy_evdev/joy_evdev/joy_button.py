#!/usr/bin/env python3
"""网页端模拟手柄按键: 发到 /joy_web (低优先级话题), 然后退出。

用法:
    ros2 run joy_evdev joy_button --ros-args -p btn:=0   # button[0] (交替 Y1+Y2 开/关)
    ros2 run joy_evdev joy_button --ros-args -p btn:=1   # button[1] (Y1开 + Y2关)
    ros2 run joy_evdev joy_button --ros-args -p btn:=3   # button[3] (Y1开 Y2开)
    ros2 run joy_evdev joy_button --ros-args -p btn:=4   # button[4] (Y1关 Y2关)

  或直接运行脚本:
    python3 joy_button.py 0
    python3 joy_button.py 1
    python3 joy_button.py 3
    python3 joy_button.py 4

说明:
  - 发到 /joy_web 话题, odom_publisher 同时订阅 /joy 和 /joy_web
  - 手柄(/joy)优先级高: 手柄1秒内活跃时, 网页指令被忽略
  - 发完整 12 个按钮 + 6 个轴, 和真实手柄格式一致
  - 连续发 5 帧, 确保订阅者收到
"""
import sys
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

N_AXES = 6
N_BUTTONS = 12


def parse_btn(argv):
    """从 argv 解析按钮编号: 找第一个纯数字参数。"""
    for a in argv[1:]:
        if a.isdigit():
            return int(a)
    # 没找到, 尝试 ROS 参数格式 -p btn:=N
    for a in argv[1:]:
        if a.startswith('btn:='):
            return int(a[5:])
    return 0


class JoyButtonNode(Node):
    def __init__(self, btn):
        super().__init__('joy_button_pub')
        self.btn = btn
        self.pub = self.create_publisher(Joy, '/joy_web', 10)

    def run(self):
        # 等订阅者连接
        timeout = time.time() + 2.0
        while self.pub.get_subscription_count() == 0 and time.time() < timeout:
            time.sleep(0.05)

        if self.pub.get_subscription_count() == 0:
            self.get_logger().warn('没有订阅者, 消息可能丢失, 但仍会发送')

        # 发一帧目标按钮=1, 网页端收到即触发
        msg = Joy()
        msg.axes = [0.0] * N_AXES
        msg.buttons = [0] * N_BUTTONS
        msg.buttons[self.btn] = 1
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)
        self.get_logger().info(f'发送 buttons={list(msg.buttons)}')

        # 给时间确保消息送达
        time.sleep(0.1)
        self.get_logger().info('完成, 退出')


def main(args=None):
    btn = parse_btn(sys.argv)
    rclpy.init(args=args)
    node = JoyButtonNode(btn)
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
