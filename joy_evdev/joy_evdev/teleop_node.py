#!/usr/bin/env python3
"""Simple teleop node: joystick -> /cmd_vel with fixed speed.

改用定时器持续发布模式 (50Hz):
  - 收到 /joy 时更新目标速度缓存 (瞬时)
  - 50Hz 定时器持续把目标速度发到 /cmd_vel
  - 松手时 /joy 带零值 -> 目标立即变零 -> 定时器下一拍(20ms内)发零
  - 停止后发 0.4 秒零速确保停车, 然后静默让出 /cmd_vel 给导航

这样不依赖 /joy 的实时性, 即使 joy_node 发布有延迟,
teleop_node 也能持续把最新目标推给底盘。
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from geometry_msgs.msg import Twist


class TeleopNode(Node):
    def __init__(self):
        super().__init__('teleop_node')

        self.declare_parameter('linear_speed', 0.14)
        self.declare_parameter('angular_speed', 0.3)
        self.declare_parameter('axis_linear', 0)
        self.declare_parameter('axis_angular', 1)
        self.declare_parameter('deadzone', 0.5)

        self.linear_speed = float(self.get_parameter('linear_speed').value)
        self.angular_speed = float(self.get_parameter('angular_speed').value)
        self.axis_linear = int(self.get_parameter('axis_linear').value)
        self.axis_angular = int(self.get_parameter('axis_angular').value)
        self.deadzone = float(self.get_parameter('deadzone').value)

        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Joy, 'joy', self.cb, 10)

        # 目标速度缓存: cb 更新, 定时器读取发布
        self._target_twist = Twist()
        self._moving = False          # 当前是否在发布非零速度
        self._zero_count = 0          # 停止后还要发多少次零
        self._last_joy_time = self.get_clock().now()

        # 50Hz 定时器: 持续发布目标速度, 保证松手后 20ms 内发零
        self.create_timer(0.02, self._publish_loop)

        self.get_logger().info(
            f'teleop ready (50Hz 持续发布): linear={self.linear_speed} '
            f'on axis[{self.axis_linear}], angular={self.angular_speed} '
            f'on axis[{self.axis_angular}], deadzone={self.deadzone}')

    def cb(self, msg):
        if len(msg.axes) <= max(self.axis_linear, self.axis_angular):
            return

        self._last_joy_time = self.get_clock().now()

        lx = msg.axes[self.axis_linear]
        az = msg.axes[self.axis_angular]

        twist = Twist()
        moving_now = False
        # linear: forward + / backward -
        if lx > self.deadzone:
            twist.linear.x = self.linear_speed
            moving_now = True
        elif lx < -self.deadzone:
            twist.linear.x = -self.linear_speed
            moving_now = True
        # angular: user left (-1) -> ROS +z (ccw); user right (+1) -> ROS -z (cw)
        if az < -self.deadzone:
            twist.angular.z = self.angular_speed
            moving_now = True
        elif az > self.deadzone:
            twist.angular.z = -self.angular_speed
            moving_now = True

        # 瞬时更新目标缓存, 定时器会持续发布
        self._target_twist = twist
        if moving_now:
            self._moving = True
            self._zero_count = 0
        else:
            # 摇杆回中: 目标已变零, 触发停止序列
            if self._moving:
                self._moving = False
                self._zero_count = 20   # 0.4秒 @ 50Hz, 确保停车

    def _publish_loop(self):
        """50Hz 持续发布, 不依赖 /joy 的实时性。"""
        # 看门狗: 200ms 没收到 /joy 且在移动, 强制停止
        elapsed = (self.get_clock().now() - self._last_joy_time).nanoseconds / 1e9
        if self._moving and elapsed > 0.2:
            self._moving = False
            self._target_twist = Twist()
            self._zero_count = 20
            self.get_logger().warn('看门狗触发: /joy 超时, 强制停车')

        if self._moving:
            # 持续发布当前目标速度
            self.pub.publish(self._target_twist)
        elif self._zero_count > 0:
            # 停止序列: 发完指定次数的零速后静默
            self.pub.publish(Twist())
            self._zero_count -= 1
        # else: 静默, 不抢导航的 /cmd_vel


def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
