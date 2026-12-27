"""TSR: đọc biển giới hạn tốc độ bằng model YOLO11n bạn tự fine-tune."""
import re
from collections import Counter, deque
from pathlib import Path


def speed_from_name(name):
    """'speed_limit_50' -> 50. Lớp không phải biển tốc độ -> None."""
    m = re.fullmatch(r"(?:speed_?limit_?|p\.?127_?)?(\d{2,3})", name.strip().lower().replace(" ", "_").replace("-", "_"))
    return int(m.group(1)) if m and 5 <= int(m.group(1)) <= 120 else None


class SpeedLimitMemory:
    """Chỉ công nhận biển đã thấy nhiều lần, rồi giữ giá trị trong một thời gian."""

    def __init__(self, confirm_hits, window, hold_seconds):
        self.confirm_hits, self.hold = confirm_hits, hold_seconds
        self.recent = deque(maxlen=window)
        self.limit, self.seen_at = None, None

    def observe(self, speeds, t):
        self.recent.append(set(speeds))
        votes = Counter(s for seen in self.recent for s in seen)
        confirmed = [s for s in speeds if votes[s] >= self.confirm_hits]
        if confirmed:
            self.limit, self.seen_at = max(confirmed, key=lambda s: votes[s]), t

    def current(self, t):
        if self.limit is not None and t - self.seen_at > self.hold:
            self.limit = None
        return self.limit


class TrafficSignRecognizer:
    def __init__(self, cfg, root):
        self.cfg = cfg
        self.memory = SpeedLimitMemory(cfg["confirm_hits"], cfg["window"], cfg["hold_seconds"])
        self.boxes, self.count, self.model = [], 0, None
        path = Path(root) / cfg["model"]
        if path.exists():
            from ultralytics import YOLO
            self.model = YOLO(str(path), task="detect")
            if not any(speed_from_name(n) for n in self.model.names.values()):
                raise ValueError(f"{path} không có lớp biển tốc độ nào (cần dạng speed_limit_50): {self.model.names}")

    @property
    def enabled(self):
        return self.model is not None

    def update(self, frame, t):
        if self.enabled:
            if self.count % self.cfg["every_n_frames"] == 0:
                res = self.model.predict(frame, imgsz=self.cfg["imgsz"], conf=self.cfg["conf"], verbose=False)[0]
                self.boxes = [(tuple(map(float, b)), speed_from_name(res.names[int(c)]))
                              for b, c in zip(res.boxes.xyxy, res.boxes.cls)]
                self.boxes = [(b, s) for b, s in self.boxes if s]
                self.memory.observe([s for _, s in self.boxes], t)
            self.count += 1
        return self.memory.current(t)
