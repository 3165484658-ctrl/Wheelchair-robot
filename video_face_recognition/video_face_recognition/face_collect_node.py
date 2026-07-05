"""采集人脸：摄像头或照片导入"""

import os, cv2, pickle, rclpy
from rclpy.node import Node
import face_recognition as fr
import shutil


class FaceCollectNode(Node):
    def __init__(self):
        super().__init__('face_collect')
        self.declare_parameter('id', 1)
        self.declare_parameter('name', 'unknown')
        self.declare_parameter('camera', '/dev/tracker_cam')
        self.declare_parameter('count', 10)
        self.declare_parameter('from_photos_dir', '')
        self.declare_parameter('skip_detect', True)    # True=直接导入不检测人脸
        self.declare_parameter('data_dir',
            os.path.join(os.environ.get('HOME','/home/ztl'),
                         'robot_test','face_data','dataset'))

        self.face_id = str(self.get_parameter('id').value)
        self.name = self.get_parameter('name').value
        self.camera = self.get_parameter('camera').value
        self.count = self.get_parameter('count').value
        self.from_photos = self.get_parameter('from_photos_dir').value
        self.skip_detect = self.get_parameter('skip_detect').value
        self.data_dir = self.get_parameter('data_dir').value

        self.person_dir = os.path.join(self.data_dir, self.face_id)
        os.makedirs(self.person_dir, exist_ok=True)

    def run(self):
        if self.from_photos:
            self._import_photos()
        else:
            self._capture()
        self._save_labels()

    def _capture(self):
        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            self.get_logger().error(f'无法打开: {self.camera}'); return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        existing = len(os.listdir(self.person_dir))
        self.get_logger().info(f'{self.name} ID={self.face_id} 采集{self.count}张...')
        cnt = 0
        while rclpy.ok() and cnt < self.count:
            ret, frame = cap.read()
            if not ret: continue
            small = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            locs = fr.face_locations(rgb, model="hog")
            if locs:
                t,r,b,l = max(locs, key=lambda x:(x[2]-x[0])*(x[3]-x[1]))
                t,r,b,l = t*2,r*2,b*2,l*2
                cnt += 1
                cv2.imwrite(os.path.join(self.person_dir,
                    f"User.{self.face_id}.{existing+cnt}.jpg"), frame[t:b,l:r])
                self.get_logger().info(f'[{cnt}/{self.count}]')
            rclpy.spin_once(self, timeout_sec=0.05)
        cap.release()
        self.get_logger().info(f'完成: {cnt}张')

    def _import_photos(self):
        exts = {'.jpg','.jpeg','.png','.bmp'}
        files = sorted([f for f in os.listdir(self.from_photos)
                       if os.path.splitext(f)[1].lower() in exts])
        existing = len(os.listdir(self.person_dir))
        cnt = 0
        for fname in files:
            path = os.path.join(self.from_photos, fname)
            if self.skip_detect:
                # 直接复制，不做人脸检测
                cnt += 1
                dst = os.path.join(self.person_dir,
                    f"User.{self.face_id}.{existing+cnt}.jpg")
                shutil.copyfile(path, dst)
                self.get_logger().info(f'[{cnt}/{len(files)}] {fname}')
                continue
            try:
                img = fr.load_image_file(path)
                locs = fr.face_locations(img, model="hog")
            except:
                continue
            if not locs: continue
            t,r,b,l = max(locs, key=lambda x:(x[2]-x[0])*(x[3]-x[1]))
            face = img[t:b,l:r]
            if face.shape[-1]==3: face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
            cnt += 1
            cv2.imwrite(os.path.join(self.person_dir,
                f"User.{self.face_id}.{existing+cnt}.jpg"), face)
            self.get_logger().info(f'[{cnt}/{len(files)}] {fname}')
        self.get_logger().info(f'导入: {cnt}张')

    def _save_labels(self):
        dp = os.path.join(os.path.dirname(self.data_dir), 'trainer')
        os.makedirs(dp, exist_ok=True)
        lp = os.path.join(dp, 'labels.pkl')
        labels = {}
        if os.path.exists(lp):
            with open(lp, 'rb') as f: labels = pickle.load(f)
        labels[self.face_id] = self.name
        with open(lp, 'wb') as f: pickle.dump(labels, f)


def main():
    rclpy.init()
    node = FaceCollectNode()
    try: node.run()
    except KeyboardInterrupt: pass
    node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': main()
