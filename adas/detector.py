"""Phát hiện và theo dõi xe, người bằng YOLO11n gốc (COCO) + ByteTrack."""
from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

# id lớp COCO -> (tên hiển thị, chiều cao thực trung bình tính bằng mét)
ROAD_CLASSES = {
    0: ("Người", 1.65),
    1: ("Xe đạp", 1.6),
    2: ("Ô tô", 1.5),
    3: ("Xe máy", 1.5),
    5: ("Xe buýt", 3.1),
    7: ("Xe tải", 3.0),
}


@dataclass
class Track:
    id: int
    cls: int
    conf: float
    box: tuple  # x1, y1, x2, y2 (pixel)

    @property
    def label(self):
        return ROAD_CLASSES[self.cls][0]

    @property
    def real_height(self):
        return ROAD_CLASSES[self.cls][1]


class VehicleDetector:
    def __init__(self, cfg, root):
        exported = Path(root) / cfg["model"]
        self.source = str(exported) if exported.exists() else cfg["fallback"]
        self.model = YOLO(self.source, task="detect")
        self.imgsz, self.conf = cfg["imgsz"], cfg["conf"]

    def __call__(self, frame):
        boxes = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=list(ROAD_CLASSES),
            imgsz=self.imgsz, conf=self.conf, verbose=False,
        )[0].boxes
        if boxes.id is None:  # chưa có track nào được xác nhận
            return []
        return [
            Track(int(i), int(c), float(p), tuple(map(float, b)))
            for i, c, p, b in zip(boxes.id, boxes.cls, boxes.conf, boxes.xyxy)
        ]
