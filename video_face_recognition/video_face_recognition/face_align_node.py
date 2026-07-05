"""导航→旋转180°→人脸识别对齐→后退（等同于 bedface 流程）"""

import math, os, time, signal, subprocess, threading
import cv2, rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import Twist, PoseStamped, Quaternion
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from .face_detector import FaceDetector


def euler_to_quat(yaw):
    q = Quaternion(); q.z = math.sin(yaw/2); q.w = math.cos(yaw/2); return q


class FaceAlignNode(Node):
    def __init__(self):
        super().__init__('face_align')
        # 导航
        self._p('target_x', 0.0); self._p('target_y', 0.0)
        self._p('target_yaw_deg', 0.0)
        # 旋转
        self._p('angular_speed', 0.4); self._p('yaw_tolerance', 0.05)
        self._p('extra_rotate_deg', 180.0); self._p('wait_before_rotate', 0.1)
        self._p('enable_rotate', False)  # 旋转180°默认关
        # 对齐
        self._p('align_angular_speed', 0.3); self._p('align_center_deadzone', 60)
        self._p('align_rotate_coeff', 0.15); self._p('align_max_rotate_angle', 25.0)
        self._p('align_stable_wait_first', 2.5); self._p('align_stable_wait_cycle', 2.0)
        self._p('align_timeout', 300.0)
        # 后退
        self._p('backup_linear_speed', 0.14); self._p('target_distance', 0.6)
        self._p('backup_timeout', 20.0)
        # 相机
        self._p('camera', '/dev/tracker_cam3')
        self._p('img_w', 640); self._p('img_h', 480)
        # 人脸
        self._p('model_dir', os.path.join(os.environ.get('HOME','/home/ztl'),
            'robot_test','face_data','trainer'))
        self._p('target_id', 1); self._p('tolerance', 0.5)
        # GUI
        self._p('show_window', True)

        # 目标
        self.tx = self._g('target_x'); self.ty = self._g('target_y')
        self.tyaw_deg = self._g('target_yaw_deg')
        self.tyaw = math.radians(self.tyaw_deg)
        # 旋转
        self.ang_v = self._g('angular_speed'); self.yaw_tol = self._g('yaw_tolerance')
        self.ext_rot = self._g('extra_rotate_deg'); self.wait = self._g('wait_before_rotate')
        self.enable_rotate = self._g('enable_rotate')
        # 对齐
        self.aln_v = self._g('align_angular_speed'); self.dz = self._g('align_center_deadzone')
        self.rot_coeff = self._g('align_rotate_coeff')
        self.rot_max = math.radians(self._g('align_max_rotate_angle'))
        self.first_w = self._g('align_stable_wait_first')
        self.cycle_w = self._g('align_stable_wait_cycle')
        self.aln_to = self._g('align_timeout')
        # 后退
        self.bk_v = abs(self._g('backup_linear_speed'))
        self.bk_dist = self._g('target_distance'); self.bk_to = self._g('backup_timeout')

        self.cam_dev = self._g('camera'); self.img_w = self._g('img_w')
        self.img_h = self._g('img_h')
        self.model_dir = self._g('model_dir')
        self.tid = str(self._g('target_id')); self.tol = self._g('tolerance')
        self.show_win = bool(self._g('show_window')) and bool(os.environ.get('DISPLAY'))

        # 状态
        self.odom_yaw = 0.0; self._nav_done = False; self._nav_ok = False
        self._rot_target = 0.0
        self._detector = None
        try:
            self._detector = FaceDetector(
                os.path.join(self.model_dir, 'encodings.pkl'), self.tol)
            self.get_logger().info(f'模型: {self._detector.known_count}人')
        except Exception as e:
            self.get_logger().error(str(e))

        # 订阅/发布
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self._nav_cli = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._cap = None; self._bridge = CvBridge()
        self._img_pub = self.create_publisher(Image, '/camera/image_raw', 5)
        self._frame_lock = threading.Lock()
        self._latest_frame = None   # 相机线程持续更新的最新帧
        self._frame_cnt = 0         # 帧计数器
        self._cam_running = threading.Event()
        self._det = None; self._det_lock = threading.Lock()
        self._fc = 0; self._joy = None; self._det_fc = -1
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done = self.create_publisher(Bool, '/achieve_onepoint', 10)

    def _p(self, n, v): self.declare_parameter(n, v)
    def _g(self, n): return self.get_parameter(n).value
    @staticmethod
    def _spin(self, t): rclpy.spin_once(self, timeout_sec=t)

    def _odom_cb(self, m):
        q = m.pose.pose.orientation
        self.odom_yaw = math.atan2(2.0*(q.w*q.z+q.x*q.y), 1.0-2.0*(q.y*q.y+q.z*q.z))

    def _adiff(self, a, b):
        d = a-b
        while d>math.pi: d-=2*math.pi
        while d<-math.pi: d+=2*math.pi
        return d

    def _stop(self): self.cmd.publish(Twist())

    def _get_person(self):
        with self._det_lock: d = self._det
        if d is None: return None, None
        # _det = (name, conf, top, right, bottom, left)
        face_w = float(d[3] - d[5])  # right - left
        # 距离 = 焦距 * 实际人脸宽 / 像素人脸宽  (焦距≈512, 人脸≈0.15m)
        dist = 0.15 * 512.0 / max(face_w, 1)
        # 滑动平均平滑
        if not hasattr(self, '_dist_hist'):
            self._dist_hist = [dist] * 5
        self._dist_hist.pop(0); self._dist_hist.append(dist)
        avg_dist = sum(self._dist_hist) / len(self._dist_hist)
        self.get_logger().info(
            f'face={face_w:.0f}px raw_dist={dist:.2f}m avg={avg_dist:.2f}m',
            throttle_duration_sec=1.0)
        return (d[5]+d[3])/2.0, avg_dist

    def _wait_detect(self, wait_s=2.0):
        """等待检测到目标，超时返回None"""
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < wait_s:
            self._show(); FaceAlignNode._spin(self, 0.1)
            cx, _ = self._get_person()
            if cx is not None: return cx
        return None

    def _joy_on(self):
        try:
            self._joy = subprocess.Popen(
                ['ros2','run','joy_evdev','joy_button','--ros-args','-p','btn:=3'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except: pass

    def _joy_off(self):
        if self._joy:
            try: self._joy.send_signal(signal.SIGINT); self._joy.wait(3)
            except: self._joy.kill()
        self._joy = None

    def _open_cam(self):
        """打开相机并启动取帧线程（不开始检测）"""
        self._cap = cv2.VideoCapture(self.cam_dev)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.img_w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_h)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok = self._cap.isOpened()
        if ok:
            self.get_logger().info(f'相机: {self.cam_dev}')
            for _ in range(5): self._cap.read()
            self._cam_running.set()
            self._cam_thread = threading.Thread(target=self._cam_loop, daemon=True)
            self._cam_thread.start()
        return ok

    def _start_detect(self):
        """启动人脸检测"""
        self._cam_timer = self.create_timer(1/30.0, self._detect_loop)
        self.get_logger().info('人脸检测启动')

    def _stop_detect(self):
        """停止人脸检测"""
        if hasattr(self, '_cam_timer') and self._cam_timer:
            self.destroy_timer(self._cam_timer)
            self._cam_timer = None
        with self._det_lock:
            self._det = None
        self.get_logger().info('人脸检测停止')

    def _close_cam(self):
        self._cam_running.clear()
        if hasattr(self, '_cam_thread') and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=2)
        if self._cap and self._cap.isOpened(): self._cap.release()

    def _cam_loop(self):
        """独立线程：持续读帧，始终只保留最新帧"""
        while self._cam_running.is_set() and self._cap.isOpened():
            ret, f = self._cap.read()
            if not ret: continue
            # 只清一次旧缓冲（最多连续 grab 3次）
            for _ in range(3):
                if not self._cap.grab(): break
                ret2, f2 = self._cap.retrieve()
                if ret2: f = f2
            with self._frame_lock:
                self._latest_frame = f
                self._frame_cnt += 1
            time.sleep(0.005)

    def _detect_loop(self):
        """定时器回调：拿最新帧做检测"""
        with self._frame_lock:
            if self._latest_frame is None: return
            f = self._latest_frame.copy()
            fn = self._frame_cnt
        # 发布图像
        try:
            m = self._bridge.cv2_to_imgmsg(f, 'bgr8')
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = 'camera_link'
            self._img_pub.publish(m)
        except: pass
        # 人脸检测：每2帧一次
        if self._detector and fn % 2 == 0:
            res = self._detector.detect_and_match(f, self.tid)
            with self._det_lock:
                self._det_fc = fn  # 无论是否检测到，都更新帧号
                if res and res[0][4]:
                    loc,_,name,conf,_ = res[0]
                    self._det = (name, conf, *loc)
                else:
                    self._det = None

    def _show(self):
        if not self.show_win: return
        with self._frame_lock:
            if self._latest_frame is None: return
            disp = self._latest_frame.copy()
        with self._det_lock: d = self._det
        if d:
            name, conf, t, r, b, l = d
            cv2.rectangle(disp, (l,t), (r,b), (0,255,0), 2)
            cv2.putText(disp, f'{name} {conf*100:.0f}%', (l+5,t-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.line(disp, (self.img_w//2,0), (self.img_w//2,self.img_h), (255,255,0), 1)
        cv2.imshow('FaceAlign', disp); cv2.waitKey(1)

    # ==== Nav2 ====
    def _do_nav(self):
        g = NavigateToPose.Goal()
        g.pose = PoseStamped(); g.pose.header.frame_id = 'map'
        g.pose.pose.position.x = self.tx; g.pose.pose.position.y = self.ty
        g.pose.pose.orientation = euler_to_quat(self.tyaw)
        self._nav_cli.wait_for_server()
        self.get_logger().info(f'导航: ({self.tx:.2f},{self.ty:.2f})')
        f = self._nav_cli.send_goal_async(g)
        f.add_done_callback(lambda fu:
            (lambda h: h.get_result_async().add_done_callback(
                lambda fr: setattr(self, '_nav_done', True) or
                setattr(self, '_nav_ok', fr.result().status==4))
            )(fu.result()) if fu.result().accepted else
            (setattr(self, '_nav_done', True), setattr(self, '_nav_ok', False)))
        while rclpy.ok() and not self._nav_done: FaceAlignNode._spin(self, 0.1)
        self.get_logger().info('到达' if self._nav_ok else '失败')
        return self._nav_ok

    def _do_wait(self):
        self.get_logger().info(f'等待{self.wait}s')
        t0 = self.get_clock().now()
        while rclpy.ok():
            FaceAlignNode._spin(self, 0.1)
            if (self.get_clock().now()-t0).nanoseconds/1e9 >= self.wait: break

    # ==== 旋转 ====
    def _do_rotate(self):
        deg = self.ext_rot
        self.get_logger().info(f'旋转{deg:.1f}°')
        rad = math.radians(deg)
        self._rot_target = self._adiff(self.odom_yaw+rad, self.odom_yaw)+self.odom_yaw
        self._spin_to(self._rot_target, math.radians(60))
        for _ in range(3):
            self._settle()
            d = self._adiff(self._rot_target, self.odom_yaw)
            if abs(d) < self.yaw_tol: break
            ca = abs(d)*0.6; cs = max(0.3, min(self.ang_v, abs(d)*2))
            self._pulse(ca/cs, (1.0 if d>0 else -1.0)*cs); self._stop()
        self._settle()
        self.get_logger().info(f'旋转完成')
        return True

    def _pulse(self, dur, az):
        c=Twist(); c.angular.z=float(az); t0=time.monotonic()
        while rclpy.ok() and time.monotonic()-t0<dur: self.cmd.publish(c); FaceAlignNode._spin(self, 0.01)

    def _spin_to(self, ty, sth):
        ll=0.0
        while rclpy.ok():
            d=self._adiff(ty, self.odom_yaw)
            if abs(d)<self.yaw_tol: break
            s=self.ang_v if abs(d)>=sth else max(0.3,self.ang_v*abs(d)/sth)
            c=Twist(); c.angular.z=s if d>0 else -s; self.cmd.publish(c)
            if time.monotonic()-ll>0.5:
                self.get_logger().info(f'旋转中 {math.degrees(d):.1f}°'); ll=time.monotonic()
            FaceAlignNode._spin(self, 0.02)
        self._stop(); return True

    def _settle(self):
        t0=self.get_clock().now(); ly=self.odom_yaw; sc=0
        while rclpy.ok():
            self._stop(); FaceAlignNode._spin(self, 0.02)
            if (self.get_clock().now()-t0).nanoseconds/1e9>2.0: break
            if abs(self.odom_yaw-ly)<0.005: sc+=1
            else: sc=0
            if sc>=5: break
            ly=self.odom_yaw

    # ==== 人脸步进对齐 ====
    def _do_align(self):
        hfov=math.radians(60); ppr=self.img_w/hfov
        self.get_logger().info(f'人脸对齐 dzd=±{self.dz}px')
        ts=self.get_clock().now()

        # 初次等待检测到目标（不成功就继续等）
        cx = self._wait_detect(self.first_w)
        if cx is None:
            self.get_logger().warn(f'初检未发现目标，继续等待...')

        it = 0
        while rclpy.ok():
            if cx is None:
                cx = self._wait_detect(self.cycle_w)
                if cx is None: continue

            it += 1
            if (self.get_clock().now()-ts).nanoseconds/1e9 > self.aln_to:
                self.get_logger().warn('超时'); return False, None

            off = cx - self.img_w/2.0
            self.get_logger().info(f'[{it}] 偏移{off:.1f}px')
            if abs(off) <= self.dz:
                _, dist = self._get_person()
                self.get_logger().info(f'对齐! dist={dist:.2f}m'); return True, dist

            # 计算旋转
            ta = min(self.rot_coeff*abs(off)/ppr, self.rot_max)
            if ta < 0.01: continue
            direct = -1.0 if off>0 else 1.0; dur = ta/self.aln_v
            self.get_logger().info(f'微调{math.degrees(ta):.1f}°（检测暂停）')

            # 停检测 → 微调旋转 → 停稳 → 等稳定 → 开检测 → 拿结果
            self._stop_detect()
            tr = self.get_clock().now()
            c = Twist(); c.angular.z = self.aln_v*direct
            while rclpy.ok():
                if (self.get_clock().now()-tr).nanoseconds/1e9 >= dur: break
                self.cmd.publish(c); self._show(); FaceAlignNode._spin(self, 0.02)
            self._stop()
            self._settle()

            # 微调完等稳定再开检测
            self._start_detect()
            self.get_logger().info(f'等{self.cycle_w}s稳定...')
            t0 = self.get_clock().now()
            while rclpy.ok():
                self._show(); FaceAlignNode._spin(self, 0.1)
                if (self.get_clock().now()-t0).nanoseconds/1e9 >= self.cycle_w: break

            cx = self._wait_detect(self.cycle_w)
            if cx is None:
                self.get_logger().warn(f'[{it}] 微调后未检测到目标，重试')
                continue
        return False, None

    # ==== 后退（定时，不检测）====
    def _do_backup(self, cur_dist):
        """对齐时算好距离 → 转成时间 → 闭眼后退"""
        need_dist = cur_dist - self.bk_dist
        if need_dist <= 0:
            self.get_logger().info(f'已在目标距离内 (cur={cur_dist:.2f}m ≤ {self.bk_dist:.1f}m)')
            return True
        backup_time = need_dist / self.bk_v
        self.get_logger().info(
            f'后退: 当前{cur_dist:.2f}m → 目标{self.bk_dist:.1f}m, '
            f'需退{need_dist:.2f}m, 耗时{backup_time:.1f}s')
        t0 = time.monotonic()
        c = Twist(); c.linear.x = -self.bk_v
        while rclpy.ok() and time.monotonic() - t0 < backup_time:
            self.cmd.publish(c)
            self._show(); FaceAlignNode._spin(self, 0.02)
        self._stop()
        self.get_logger().info('后退完成')
        return True

    # ==== 主流程 ====
    def run(self):
        if not self._do_nav(): return self._finish()
        self._do_wait()
        self._joy_on()
        t0=self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now()-t0).nanoseconds/1e9>=3.0: break
            FaceAlignNode._spin(self, 0.1)
        # 旋转前先开相机（只取帧，不做检测）
        if not self._open_cam(): self._joy_off(); return self._finish()
        if self.enable_rotate:
            self.get_logger().info('相机已开，开始旋转（不检测）...')
            if not self._do_rotate(): self._joy_off(); self._close_cam(); return self._finish()
        else:
            self.get_logger().info('旋转已关闭，跳过')
        self._joy_off()
        # 启动人脸检测
        self._start_detect()
        # 等识别稳定
        self.get_logger().info('等待人脸识别稳定(1s)...')
        t0=self.get_clock().now()
        while rclpy.ok():
            if (self.get_clock().now()-t0).nanoseconds/1e9>=1.0: break
            FaceAlignNode._spin(self, 0.1)
        ok, dist = self._do_align()
        if not ok:
            self.get_logger().warn('对齐失败，放弃后退')
            return self._finish()
        self._do_backup(dist)
        self._finish()

    def _finish(self):
        self._joy_off(); self._close_cam(); self._stop()
        if self.show_win: cv2.destroyAllWindows()
        self.done.publish(Bool(data=True))
        self.get_logger().info('完成')


def main():
    rclpy.init()
    node = FaceAlignNode()
    try: node.run()
    except KeyboardInterrupt: pass
    finally:
        node._joy_off(); node._close_cam(); node._stop()
        if node.show_win: cv2.destroyAllWindows()
        node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': main()
