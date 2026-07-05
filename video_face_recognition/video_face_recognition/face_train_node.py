"""训练人脸编码"""

import os, pickle, rclpy
from rclpy.node import Node
import face_recognition as fr


class FaceTrainNode(Node):
    def __init__(self):
        super().__init__('face_train')
        self.declare_parameter('data_dir',
            os.path.join(os.environ.get('HOME','/home/ztl'),
                         'robot_test','face_data','dataset'))
        self.declare_parameter('target_id', 0)   # 0=训练全部, 指定ID=只训练该ID
        self.data_dir = self.get_parameter('data_dir').value
        raw_id = self.get_parameter('target_id').value
        self.target_id = str(raw_id) if raw_id > 0 else ''
        self.trainer_dir = os.path.join(os.path.dirname(self.data_dir), 'trainer')
        os.makedirs(self.trainer_dir, exist_ok=True)

    def run(self):
        if not os.path.isdir(self.data_dir):
            self.get_logger().error(f'数据目录不存在: {self.data_dir}'); return

        enc_dict, total = {}, 0

        # 指定ID训练时，保留已有的其他ID编码
        if self.target_id:
            enc_path = os.path.join(self.trainer_dir, 'encodings.pkl')
            if os.path.exists(enc_path):
                with open(enc_path, 'rb') as f:
                    enc_dict = pickle.load(f)
                self.get_logger().info(f'保留已有: {list(enc_dict.keys())}')

        ids_to_train = [self.target_id] if self.target_id else [
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d))
        ]

        for fid in ids_to_train:
            pdir = os.path.join(self.data_dir, fid)
            if not os.path.isdir(pdir): continue
            imgs = [f for f in os.listdir(pdir) if f.endswith(('.jpg','.png'))]
            self.get_logger().info(f'ID={fid}: 共{len(imgs)}张图片')
            encs = []
            for fn in imgs:
                try:
                    img = fr.load_image_file(os.path.join(pdir, fn))
                    e = fr.face_encodings(img)
                    if e: encs.append(e[0])
                    else:
                        self.get_logger().warn(f'  未检测到人脸: {fn}')
                except Exception as ex:
                    self.get_logger().warn(f'  读取失败: {fn} ({ex})')
            if encs:
                enc_dict[fid] = encs; total += len(encs)
                self.get_logger().info(f'ID={fid}: {len(encs)}/{len(imgs)} 编码OK')
            else:
                self.get_logger().warn(f'ID={fid}: 0/{len(imgs)} 编码! 请检查图片是否为正面人脸照')

        if not enc_dict:
            self.get_logger().error('无编码成功'); return
        with open(os.path.join(self.trainer_dir, 'encodings.pkl'), 'wb') as f:
            pickle.dump(enc_dict, f)
        self.get_logger().info(f'完成: {len(enc_dict)}人, {total}编码 → {self.trainer_dir}')


def main():
    rclpy.init()
    node = FaceTrainNode()
    try: node.run()
    except KeyboardInterrupt: pass
    node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': main()
