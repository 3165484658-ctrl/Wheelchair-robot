"""人脸检测+识别核心（dlib face_recognition）"""

import os
import pickle
import numpy as np
import face_recognition


class FaceDetector:
    def __init__(self, model_path, tolerance=0.5):
        self._tolerance = tolerance
        self._encodings = []
        self._ids = []
        self._names = {}
        self._load(model_path)

    def _load(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型不存在: {path}")
        with open(path, 'rb') as f:
            data = pickle.load(f)
        labels_path = os.path.join(os.path.dirname(path), 'labels.pkl')
        if os.path.exists(labels_path):
            with open(labels_path, 'rb') as f:
                self._names = pickle.load(f)
        for fid, encs in data.items():
            for enc in encs:
                self._encodings.append(enc)
                self._ids.append(fid)

    @property
    def known_count(self):
        return len(set(self._ids))

    @property
    def total_encodings(self):
        return len(self._encodings)

    def detect_faces(self, bgr_frame):
        import cv2
        h, w = bgr_frame.shape[:2]
        scale = 1.0
        if w > 640:
            scale = 640.0 / w
            bgr_frame = cv2.resize(bgr_frame, (int(w*scale), int(h*scale)))
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog")
        if scale != 1.0:
            locs = [(int(t/scale), int(r/scale), int(b/scale), int(l/scale))
                    for t, r, b, l in locs]
        return locs

    def match(self, bgr_frame, face_locs, target_id=None):
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb, face_locs)
        results = []
        for loc, enc in zip(face_locs, encs):
            distances = face_recognition.face_distance(self._encodings, enc)
            if len(distances) == 0:
                results.append((loc, None, "no_model", 0.0, False))
                continue
            best = np.argmin(distances)
            if distances[best] < self._tolerance:
                fid = self._ids[best]
                name = self._names.get(fid, f"ID:{fid}")
                conf = 1.0 - distances[best]
                is_target = (target_id is not None and fid == target_id)
                results.append((loc, fid, name, conf, is_target))
            else:
                results.append((loc, None, "Unknown", 0.0, False))
        return results

    def detect_and_match(self, bgr_frame, target_id=None):
        locs = self.detect_faces(bgr_frame)
        if not locs:
            return []
        return self.match(bgr_frame, locs, target_id)
