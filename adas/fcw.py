"""FCW: cảnh báo va chạm phía trước.

Khi vật tiến lại gần với tốc độ không đổi, kích thước ảnh h tăng sao cho
TTC = h / (dh/dt) = 1 / d(ln h)/dt. Cách này không cần biết khoảng cách thật
hay thông số camera, nên tin cậy hơn khoảng cách (chỉ là ước lượng thô).
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SAFE, WARNING, DANGER = 0, 1, 2


@dataclass
class Threat:
    track: object
    distance: float  # mét, ước lượng
    ttc: float       # giây, inf nếu không tiến lại gần
    in_path: bool    # nằm trong làn mình, dùng cho ACC
    on_course: bool  # sẽ va vào xe mình nếu giữ hướng đi, dùng cho FCW


class ForwardCollisionWarning:
    MIN_SAMPLES = 6

    def __init__(self, cfg, camera):
        self.cfg = cfg
        self.tan_half_fov = math.tan(math.radians(camera["hfov_deg"]) / 2)
        self.center = camera["center_ratio"]
        self.history = {}  # id -> deque[(t, w, h, chạm mép dọc, chạm mép ngang, x1, x2)]
        self.levels = deque(maxlen=cfg["confirm_frames"])

    def update(self, tracks, t, frame_size, corridor):
        """corridor(y) -> (x_trái, x_phải) của vùng xe sẽ đi qua."""
        width, height = frame_size
        focal = width / 2 / self.tan_half_fov
        threats = []
        for tr in tracks:
            x1, y1, x2, y2 = tr.box
            w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            hist = self.history.setdefault(tr.id, deque())
            hist.append((t, w, h, y1 <= 2 or y2 >= height - 3, x1 <= 2 or x2 >= width - 3, x1, x2))
            while t - hist[0][0] > self.cfg["window_seconds"]:
                hist.popleft()

            left, right = corridor(min(y2, height - 1))
            big_enough = h >= self.cfg["min_height_ratio"] * height
            threats.append(Threat(
                track=tr,
                distance=focal * tr.real_height / h,
                ttc=self._ttc(hist) if big_enough else math.inf,
                in_path=left <= (x1 + x2) / 2 <= right,
                on_course=self._on_course(hist, tr.real_height, width),
            ))
        self.history = {k: v for k, v in self.history.items()
                        if v and t - v[-1][0] <= self.cfg["window_seconds"]}

        in_path = [th for th in threats if th.in_path]
        lead = min(in_path, key=lambda th: th.distance, default=None)
        ttc = min((th.ttc for th in threats if th.on_course), default=math.inf)
        self.levels.append(DANGER if ttc < self.cfg["ttc_danger"]
                           else WARNING if ttc < self.cfg["ttc_warning"] else SAFE)
        # Chỉ báo mức đã duy trì đủ số khung hình liên tiếp, để lọc nhiễu.
        full = len(self.levels) == self.levels.maxlen
        return threats, lead, ttc, min(self.levels) if full else SAFE

    def _on_course(self, hist, real_height, width):
        """Vật có chắn ngang đầu xe khi hai bên gặp nhau không.

        Với vật ở độ lệch ngang X (mét): x = x_tụ + (X / chiều cao thật) * h. Tính X theo hai
        cách: từ vị trí hiện tại, và từ độ dốc của x theo h. Chỉ báo khi cả hai cùng thấy
        chắn đường, vì khung bao của xe bị che khuất thường giật làm độ dốc sai.
        """
        half = self.cfg["ego_width"] / 2
        h = np.array([s[2] for s in hist])
        clipped = any(s[3] or s[4] for s in hist)
        if len(hist) >= self.MIN_SAMPLES and not clipped and h.max() > 1.15 * h.min():
            left, right = (np.polyfit(h, [s[k] for s in hist], 1)[0] * real_height for k in (5, 6))
            if left >= half or right <= -half:
                return False
        left, right = ((hist[-1][k] - self.center * width) * real_height / h[-1] for k in (5, 6))
        return left < half and right > -half

    def _ttc(self, hist):
        if len(hist) < self.MIN_SAMPLES or hist[-1][0] - hist[0][0] < 0.4 * self.cfg["window_seconds"]:
            return math.inf
        # Khung bao bị mép ảnh cắt thì cạnh đó không còn phản ánh kích thước thật.
        if not any(s[3] for s in hist):
            size = [s[2] for s in hist]
        elif not any(s[4] for s in hist):
            size = [s[1] for s in hist]
        else:
            return math.inf
        times = np.array([s[0] for s in hist])
        rate = np.polyfit(times - times[0], np.log(size), 1)[0]
        return 1 / rate if rate > 0.02 else math.inf
