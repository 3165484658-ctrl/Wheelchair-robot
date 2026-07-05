#!/usr/bin/env python3
"""
用官方 rknn_model_zoo 逻辑测试 yolov8.rknn，验证框是否正确
用法: python3 test_yolov8_rknn.py /path/to/image.jpg
保存 result_test.jpg，若框正确则说明模型/后处理没问题，问题在 person_follow 的 letterbox/scale_boxes
"""

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_dir = os.path.dirname(script_dir)  # person_follow 包根目录
sys.path.insert(0, pkg_dir)

import cv2
import numpy as np

IMG_SIZE = (640, 640)
PERSON_CLASS_ID = 0

COCO_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
)


def dfl_numpy(position):
    n, c, h, w = position.shape
    y = position.reshape(n, 4, c // 4, h, w).astype(np.float32)
    y_max = np.max(y, axis=2, keepdims=True)
    y = np.exp(y - y_max) / (np.sum(np.exp(y - y_max), axis=2, keepdims=True) + 1e-8)
    acc = np.arange(c // 4, dtype=np.float32).reshape(1, 1, -1, 1, 1)
    return np.sum(y * acc, axis=2)


def box_process(position):
    gh, gw = position.shape[2:4]
    col, row = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
    grid = np.stack([col, row], axis=0).reshape(1, 2, gh, gw)
    stride = np.array([IMG_SIZE[1] // gh, IMG_SIZE[0] // gw], dtype=np.float32).reshape(1, 2, 1, 1)
    pos = dfl_numpy(position)
    xy1 = (grid + 0.5 - pos[:, :2]) * stride
    xy2 = (grid + 0.5 + pos[:, 2:4]) * stride
    return np.concatenate([xy1, xy2], axis=1)


def filter_boxes(boxes, class_probs, obj_thresh=0.25):
    cls_max = np.max(class_probs, axis=-1)
    cls = np.argmax(class_probs, axis=-1)
    mask = cls_max >= obj_thresh
    return boxes[mask], cls[mask], cls_max[mask]


def nms_boxes(boxes, scores, thresh=0.45):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return np.array(keep)


def letterbox(img, new_shape=IMG_SIZE):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(h * r), int(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((new_shape[0], new_shape[1], 3), dtype=np.uint8)
    dh, dw = (new_shape[0] - nh) // 2, (new_shape[1] - nw) // 2
    out[dh:dh + nh, dw:dw + nw] = resized
    return out, (r, dw, dh, nh, nw)


def scale_boxes(boxes, params, oh, ow):
    if len(boxes) == 0:
        return boxes
    r, dw, dh = params[0], params[1], params[2]
    b = boxes.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - dw) / r
    b[:, [1, 3]] = (b[:, [1, 3]] - dh) / r
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, ow)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, oh)
    return b


def post_process(outputs, obj_thresh=0.25, nms_thresh=0.45, swap_xy=False):
    nb, ppb = 3, len(outputs) // 3
    all_boxes = np.concatenate([box_process(outputs[i * ppb]).reshape(-1, 4) for i in range(nb)])
    if swap_xy:
        # 模型输出为 [y1,x1,y2,x2]，交换为 [x1,y1,x2,y2]
        all_boxes = all_boxes[:, [1, 0, 3, 2]]
    all_conf = np.concatenate([outputs[i * ppb + 1].transpose(0, 2, 3, 1).reshape(-1, 80) for i in range(nb)])
    boxes, cls, scores = filter_boxes(all_boxes, all_conf, obj_thresh)
    if len(boxes) == 0:
        return None, None, None
    keep_list = []
    for c in set(cls):
        idx = np.where(cls == c)[0]
        k = nms_boxes(boxes[idx], scores[idx], nms_thresh)
        keep_list.extend(idx[k])
    return boxes[keep_list], cls[keep_list], scores[keep_list]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('image', help='输入图像路径')
    ap.add_argument('model', nargs='?', default=None, help='yolov8.rknn 路径（可选）')
    ap.add_argument('--swap-xy', action='store_true', help='框在对角线上时加上此参数，交换 x/y')
    args = ap.parse_args()
    img_path = args.image
    model_path = args.model or os.path.join(pkg_dir, "model", "yolov8.rknn")

    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read {img_path}")
        sys.exit(1)
    oh, ow = img.shape[:2]
    print(f"Image: {ow}x{oh}")

    lb, params = letterbox(img)
    img_rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    img_nchw = img_rgb.transpose(2, 0, 1)[np.newaxis, ...].astype(np.uint8)

    from rknnlite.api import RKNNLite
    rknn = RKNNLite()
    if rknn.load_rknn(model_path) != 0:
        print("load_rknn failed")
        sys.exit(1)
    if rknn.init_runtime() != 0:
        print("init_runtime failed")
        sys.exit(1)

    outputs = rknn.inference(inputs=[img_nchw])
    rknn.release()
    if outputs is None:
        print("inference failed")
        sys.exit(1)
    print("Output shapes:", [o.shape for o in outputs])
    print("swap_xy:", args.swap_xy)

    boxes, cls, scores = post_process(outputs, swap_xy=args.swap_xy)
    if boxes is None:
        print("No detections")
        out = img.copy()
    else:
        boxes = scale_boxes(boxes, params, oh, ow)
        out = img.copy()
        for (x1, y1, x2, y2), c, sc in zip(boxes, cls, scores):
            ci = int(c)
            name = COCO_CLASSES[ci] if 0 <= ci < 80 else str(ci)
            color = (0, 255, 0) if ci == PERSON_CLASS_ID else (0, 255, 255)
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(out, f'{name} {sc:.2f}', (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        print(f"Detected {len(boxes)} objects")

    suffix = "_swap" if args.swap_xy else ""
    save_path = os.path.join(os.path.dirname(img_path), f"result_test{suffix}.jpg")
    cv2.imwrite(save_path, out)
    print(f"Saved to {save_path}")
    if not args.swap_xy:
        print("若框仍在对角线上，请加 --swap-xy 再跑一次；若框正确，在 follow_params.yaml 中设 swap_xy_output: true")


if __name__ == "__main__":
    main()
