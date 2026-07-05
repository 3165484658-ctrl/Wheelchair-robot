"""纯摄像头人脸识别"""

import os, cv2, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from .face_detector import FaceDetector


class FaceRecogNode(Node):
    def __init__(self):
        super().__init__('face_recog')
        self.declare_parameter('camera', '/dev/tracker_cam')
        self.declare_parameter('model_dir',
            os.path.join(os.environ.get('HOME','/home/ztl'),
                         'robot_test','face_data','trainer'))
        self.declare_parameter('tolerance', 0.5)
        self.declare_parameter('target_id', '')
        self.declare_parameter('interval', 3)
        self.declare_parameter('show_window', True)

        self._cam_dev = self.get_parameter('camera').value
        self._model = os.path.join(self.get_parameter('model_dir').value, 'encodings.pkl')
        self._tol = self.get_parameter('tolerance').value
        self._tid = self.get_parameter('target_id').value or None
        self._interval = self.get_parameter('interval').value
        self._show_win = bool(self.get_parameter('show_window').value) and bool(os.environ.get('DISPLAY'))

        self._detector = None
        try:
            self._detector = FaceDetector(self._model, self._tol)
            self.get_logger().info(f'模型加载: {self._detector.known_count}人')
        except Exception as e:
            self.get_logger().error(str(e))

        self._cap = cv2.VideoCapture(self._cam_dev)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._bridge = CvBridge()
        self._pub = self.create_publisher(Image, '/face_recog/image', 5)
        self._timer = self.create_timer(1/30.0, self._loop)
        self._frame = 0
        self._results = []

        if self._show_win:
            cv2.namedWindow('FaceRecog', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('FaceRecog', 640, 480)
            self.get_logger().info('GUI窗口已打开')

    def _loop(self):
        ret, frame = self._cap.read()
        if not ret: return
        self._frame += 1
        if self._detector and self._frame % self._interval == 0:
            self._results = self._detector.detect_and_match(frame, self._tid)

        for loc, fid, name, conf, is_target in self._results:
            t, r, b, l = loc
            color = (0,255,0) if is_target else (0,255,255)
            cv2.rectangle(frame, (l,t), (r,b), color, 2)
            label = f'{name} {conf*100:.0f}%' + (' ★' if is_target else '')
            cv2.putText(frame, label, (l+5, t-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        self._pub.publish(self._bridge.cv2_to_imgmsg(frame, 'bgr8'))

        # GUI
        if self._show_win:
            cv2.imshow('FaceRecog', frame)
            cv2.waitKey(1)

        # 终端输出
        if self._frame % 30 == 0 and self._results:
            for loc, fid, name, conf, is_target in self._results:
                self.get_logger().info(
                    f'{"★" if is_target else " "} {name} {conf*100:.0f}%')

    def destroy_node(self):
        if self._cap.isOpened(): self._cap.release()
        if self._show_win: cv2.destroyAllWindows()
        super().destroy_node()


def main():
    rclpy.init()
    node = FaceRecogNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': main()
