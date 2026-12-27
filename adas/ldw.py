"""LDW: phát hiện vạch làn bằng Canny + Hough và cảnh báo lệch làn.

Vạch được mô tả bằng x = m*y + b, nên vạch gần thẳng đứng (lúc xe đang đè
vạch) vẫn biểu diễn được. Vạch trái/phải phân theo vị trí so với tâm ảnh.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LaneState:
    left: tuple = None     # (m, b)
    right: tuple = None
    offset: float = None   # độ lệch tâm / bề rộng làn; âm = lệch trái
    departing: str = None  # "left", "right" hoặc None


class LaneDepartureWarning:
    SMOOTH = 0.25    # trọng số của phép đo mới
    MAX_MISSES = 12  # số khung hình giữ vạch cũ khi mất dấu

    def __init__(self, cfg, camera):
        self.cfg, self.camera = cfg, camera
        self.lines = {"left": None, "right": None}
        self.misses = {"left": 0, "right": 0}
        self.sides = deque(maxlen=cfg["confirm_frames"])

    def update(self, frame, speed, signal):
        height, width = frame.shape[:2]
        y_top = int(height * (self.camera["horizon_ratio"] + 0.06))
        y_bottom = int(height * self.camera["hood_ratio"])
        found = self._detect(frame, y_top, y_bottom)
        for side in ("left", "right"):
            self._smooth(side, found[side], y_bottom, width)

        state = LaneState(self.lines["left"], self.lines["right"])
        side = None
        if state.left and state.right:
            xl, xr = (m * y_bottom + b for m, b in (state.left, state.right))
            lane = xr - xl
            if 0.25 * width < lane < 1.6 * width:
                state.offset = (width / 2 - (xl + xr) / 2) / lane
                # Mép xe chạm vạch khi |lệch| + nửa bề rộng xe >= nửa làn.
                if abs(state.offset) + self.cfg["vehicle_width_ratio"] / 2 >= 0.5:
                    side = "left" if state.offset < 0 else "right"
        self.sides.append(side)
        confirmed = len(self.sides) == self.sides.maxlen and len(set(self.sides)) == 1
        if side and confirmed and speed >= self.cfg["min_speed"] and signal != side:
            state.departing = side
        return state

    def _detect(self, frame, y_top, y_bottom):
        height, width = frame.shape[:2]
        horizon = height * self.camera["horizon_ratio"]
        roi = frame[y_top:y_bottom]
        # Kênh sáng nhất giữ được cả vạch trắng lẫn vạch vàng.
        gray = cv2.GaussianBlur(roi.max(axis=2), (5, 5), 0)
        # Top-hat theo chiều ngang chỉ giữ dải sáng hẹp: loại vết nứt (tối) và mép nối mặt đường (sáng một bên).
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.05 * width) | 1, 1))
        marks = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        segments = cv2.HoughLinesP(cv2.Canny(marks, 60, 160), 2, np.pi / 180, 30,
                                   minLineLength=int(0.04 * height), maxLineGap=int(0.05 * height))
        groups = {"left": [], "right": []}
        for x1, y1, x2, y2 in ([] if segments is None else segments.reshape(-1, 4)):
            if abs(y2 - y1) < 0.3 * abs(x2 - x1):  # gần nằm ngang: bóng, vạch dừng
                continue
            m = float(x2 - x1) / float(y2 - y1)
            b = float(x1) - m * float(y1 + y_top)
            # Vạch làn phải hướng về điểm tụ ở gần center_ratio trên đường chân trời.
            if abs(m * horizon + b - self.camera["center_ratio"] * width) > 0.12 * width:
                continue
            xb = m * y_bottom + b
            groups["left" if xb < width / 2 else "right"].append(
                (abs(xb - width / 2), m, b, float(np.hypot(x2 - x1, y2 - y1))))
        return {side: self._innermost(g, width, height) for side, g in groups.items()}

    @staticmethod
    def _innermost(group, width, height):
        """Cụm đoạn thẳng gần tâm nhất mà đủ dài: đó là vạch của làn đang đi."""
        for d0, *_ in sorted(group):
            cluster = [g for g in group if d0 <= g[0] <= d0 + 0.08 * width]
            weights = [g[3] for g in cluster]
            if sum(weights) >= 0.15 * height:
                return (float(np.average([g[1] for g in cluster], weights=weights)),
                        float(np.average([g[2] for g in cluster], weights=weights)))
        return None

    def _smooth(self, side, new, y_bottom, width):
        old = self.lines[side]
        if new is None:
            self.misses[side] += 1
            if self.misses[side] > self.MAX_MISSES:
                self.lines[side] = None
            return
        self.misses[side] = 0
        jumped = old and abs((new[0] - old[0]) * y_bottom + new[1] - old[1]) > 0.2 * width
        if old is None or jumped:  # vừa sang làn khác: nhận ngay vạch mới
            self.lines[side] = new
        else:
            self.lines[side] = tuple(o + self.SMOOTH * (n - o) for o, n in zip(old, new))


def make_corridor(state, frame_size, camera):
    """Vùng xe sẽ đi qua: theo làn nếu thấy đủ hai vạch, không thì dùng hình thang mặc định."""
    width, height = frame_size
    if state.offset is not None:
        (ml, bl), (mr, br) = state.left, state.right
        return lambda y: (ml * y + bl, mr * y + br)
    horizon = height * camera["horizon_ratio"]

    def default(y):
        half = width * (0.02 + 0.33 * max(0.0, (y - horizon) / (height - horizon)))
        return width / 2 - half, width / 2 + half
    return default
