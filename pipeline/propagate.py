"""Dự đoán bbox ở các frame KHÔNG chạy detector (run.py --det-every N): detector + tracker chỉ chạy mỗi N frame,
frame ở giữa lấy bbox dự đoán từ frame detect gần nhất.

  kalman: trạng thái Kalman của tracker (ByteTrack: x, y, tỉ lệ, cao + vận tốc). Tracker chỉ được cập nhật mỗi N frame
          nên vận tốc tính theo "1 lần cập nhật = N frame" -> frame thứ j sau lần detect: vị trí + vận tốc * j / N.
          Không sửa trạng thái tracker.
  flow:   optical flow Lucas-Kanade trên lưới điểm trong từng box, frame trước -> frame này; box dịch theo trung vị độ
          dời của các điểm theo được (giữ nguyên kích thước). Bắt được cả camera lia / zoom chậm, Kalman thì không biết.
"""
import cv2
import numpy as np

_LK = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
_GX = np.linspace(0.2, 0.8, 4)
_GY = np.linspace(0.1, 0.7, 4)


class BoxPropagator:
    def __init__(self, mode="kalman"):
        self.mode = mode
        self.gray = None
        self.boxes = np.zeros((0, 4), np.float32)
        self.ids = np.zeros(0, int)
        self.confs = np.zeros(0, np.float32)
        self.clss = np.zeros(0, int)

    def keyframe(self, frame, boxes, ids, confs, clss):
        """Gọi ở mỗi frame có chạy detector + tracker."""
        self.boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.ids, self.confs, self.clss = np.asarray(ids), np.asarray(confs, np.float32), np.asarray(clss)
        if self.mode == "flow":
            self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def step(self, frame, tracker, frac, id_offset):
        """-> (boxes xyxy, ids, confs, clss) dự đoán cho frame này. frac = (frame - frame detect gần nhất) / N."""
        h, w = frame.shape[:2]
        if self.mode == "kalman":
            out = self._kalman(tracker, frac, id_offset)
        else:
            out = self._flow(frame)
        boxes = out[0]
        if len(boxes):
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
            keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            out = tuple(v[keep] for v in out)
        return out

    def _kalman(self, tracker, frac, id_offset):
        st = [s for s in (getattr(tracker, "tracked_stracks", None) or []) if s.is_activated and s.mean is not None]
        if not st:
            return np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, np.float32), np.zeros(0, int)
        boxes = []
        for s in st:
            m0 = s.mean
            m = m0.copy()
            m[:4] = m0[:4] + m0[4:8] * frac          # vị trí + vận tốc (theo lần cập nhật) * phần của N frame
            s.mean = m
            try:
                boxes.append(np.asarray(s.xyxy, np.float32))   # STrack / BOTrack tự đổi xyah / xywh -> xyxy
            finally:
                s.mean = m0
        return (np.stack(boxes), np.array([int(s.track_id) + id_offset for s in st]),
                np.array([float(s.score) for s in st], np.float32), np.array([int(s.cls) for s in st]))

    def _flow(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.boxes.copy()
        if len(boxes) and self.gray is not None:
            x1, y1, x2, y2 = boxes.T
            px = (x1[:, None, None] + (x2 - x1)[:, None, None] * _GX[None, None, :]) + 0 * _GY[None, :, None]
            py = (y1[:, None, None] + (y2 - y1)[:, None, None] * _GY[None, :, None]) + 0 * _GX[None, None, :]
            pts = np.stack([px, py], -1).reshape(-1, 1, 2).astype(np.float32)
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, pts, None, **_LK)
            d = (nxt - pts).reshape(len(boxes), -1, 2)
            ok = ok.reshape(len(boxes), -1).astype(bool)
            for i in range(len(boxes)):
                if ok[i].sum() >= 3:
                    boxes[i] += np.tile(np.median(d[i][ok[i]], 0), 2)
        self.gray, self.boxes = gray, boxes                      # frame sau dịch tiếp từ vị trí này
        return boxes.copy(), self.ids.copy(), self.confs.copy(), self.clss.copy()
