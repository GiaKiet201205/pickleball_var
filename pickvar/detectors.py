"""Bọc model YOLO: phát hiện bóng + pose người chơi. Import ultralytics muộn để test không cần GPU."""
from __future__ import annotations
from pathlib import Path

COCO_SPORTS_BALL = 32


class BallDetector:
    def __init__(self, model_path, imgsz=1280, conf=0.15, device=None):
        from ultralytics import YOLO
        p = Path(model_path)
        if p.exists():
            self.model, self.classes = YOLO(str(p)), None
            self.note = f"model bóng: {p.name}"
        else:  # chưa train xong -> chạy thử bằng model COCO (kém hơn nhiều với bóng pickleball)
            self.model, self.classes = YOLO("yolo11s.pt"), [COCO_SPORTS_BALL]
            self.note = f"CHƯA CÓ {p} -> dùng tạm yolo11s COCO 'sports ball' (độ chính xác thấp)"
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame):
        kw = dict(imgsz=self.imgsz, conf=self.conf, verbose=False, max_det=10, classes=self.classes)
        if self.device:
            kw["device"] = self.device
        r = self.model.predict(frame, **kw)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(((x1 + x2) / 2, (y1 + y2) / 2, float(b.conf[0])))
        return out


class PoseTracker:
    """YOLO-Pose + ByteTrack. Keypoint COCO: 9/10 = cổ tay trái/phải, 15/16 = cổ chân trái/phải."""

    def __init__(self, model_path="yolo11n-pose.pt", imgsz=960, conf=0.4, device=None):
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf, self.device = YOLO(model_path), imgsz, conf, device

    def __call__(self, frame):
        kw = dict(persist=True, imgsz=self.imgsz, conf=self.conf, verbose=False, tracker="bytetrack.yaml")
        if self.device:
            kw["device"] = self.device
        r = self.model.track(frame, **kw)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else list(range(-len(boxes), 0))
        return [{"id": int(i), "bbox": [round(float(v), 1) for v in b],
                 "kpts": [[round(float(a), 1), round(float(c), 1), round(float(s), 2)] for a, c, s in k]}
                for i, b, k in zip(ids, boxes, kpts)]
