"""Vẽ HUD tiếng Việt và phát âm báo."""
import math
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN, AMBER, RED, WHITE, GREY = (80, 220, 100), (255, 180, 0), (255, 50, 50), (255, 255, 255), (150, 150, 150)
LEVEL_COLORS = (GREEN, AMBER, RED)


def _font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Hud:
    def __init__(self, camera):
        self.camera = camera
        self.small, self.mid, self.big = _font(16), _font(24), _font(44)

    @staticmethod
    def button_at(x, y, frame_size):
        """Nút trên bảng dưới tại điểm bấm chuột: "left", "right", "acc" hoặc None."""
        dx, dy = x - frame_size[0] // 2, y - (frame_size[1] - 96)
        if not 0 <= dy <= 88:
            return None
        if 60 <= abs(dx) <= 135:
            return "left" if dx < 0 else "right"
        return "acc" if 140 <= dx <= 270 else None

    def draw(self, frame, t, lane, threats, lead, ttc, fcw_level, signs, limit, tsr_on, car, alerts, fps):
        height, width = frame.shape[:2]
        blink = int(t * 4) % 2 == 0
        self._lane(frame, lane)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")

        # Khi có cảnh báo, tô vật gây ra nó (TTC thấp nhất); bình thường tô xe gần nhất.
        on_course = [th for th in threats if th.on_course]
        focus = min(on_course, key=lambda th: th.ttc) if fcw_level and on_course else lead
        for th in threats:
            is_lead = th is focus
            color = LEVEL_COLORS[fcw_level] if is_lead else GREEN if th.in_path else GREY
            d.rectangle(th.track.box, outline=color, width=4 if is_lead else 2)
            text = f"{th.track.label} ~{th.distance:.0f} m"
            if th.on_course and math.isfinite(th.ttc) and th.ttc < 10:
                text += f"  TTC {th.ttc:.1f}s"
            self._tag(d, th.track.box[0], th.track.box[1] - 20, text, color)
        for box, speed in signs:
            d.rectangle(box, outline=AMBER, width=3)
            self._tag(d, box[0], box[1] - 20, f"Biển {speed}", AMBER)

        # Bảng dưới: xi-nhan, tốc độ, giới hạn, ACC
        cx, top = width // 2, height - 96
        d.rounded_rectangle((cx - 270, top, cx + 270, height - 8), 14, fill=(0, 0, 0, 170))
        over = car.overspeed(limit)
        d.text((cx, top + 32), f"{car.speed:.0f}", font=self.big, fill=RED if over else WHITE, anchor="mm")
        d.text((cx, top + 70), "km/h (giả lập)", font=self.small, fill=GREY, anchor="mm")
        for side, sign in (("left", -1), ("right", 1)):
            x = cx + sign * 95
            on = car.signal == side and blink
            d.polygon([(x + sign * 20, top + 34), (x - sign * 10, top + 16), (x - sign * 10, top + 52)],
                      fill=GREEN if on else (70, 70, 70))
        if limit is not None:
            sx, sy = cx - 200, top + 44
            d.ellipse((sx - 34, sy - 34, sx + 34, sy + 34), fill=WHITE, outline=RED, width=7)
            d.text((sx, sy), str(limit), font=self.mid, fill=(0, 0, 0), anchor="mm")
        else:
            d.text((cx - 200, top + 44), "TSR --" if tsr_on else "TSR tắt", font=self.small, fill=GREY, anchor="mm")
        d.text((cx + 200, top + 32), "ACC" if car.acc else "ACC tắt", font=self.mid,
               fill=GREEN if car.acc else GREY, anchor="mm")
        if car.acc:
            d.text((cx + 200, top + 64), "PHANH" if car.braking else f"đặt {car.set_speed:.0f}",
                   font=self.small, fill=RED if car.braking else WHITE, anchor="mm")

        for i, (level, text) in enumerate(alerts):
            y = 20 + i * 62
            alpha = 230 if level < 2 or blink else 120
            d.rounded_rectangle((cx - 300, y, cx + 300, y + 52), 12, fill=(*LEVEL_COLORS[level], alpha))
            d.text((cx, y + 26), text, font=self.mid, fill=WHITE if level == 2 else (0, 0, 0), anchor="mm")
        self._tag(d, 10, 10, f"{fps:.0f} FPS", GREEN)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _lane(self, frame, lane):
        if lane.offset is None:
            return
        height = frame.shape[0]
        y1 = int(height * (self.camera["horizon_ratio"] + 0.08))
        y2 = int(height * self.camera["hood_ratio"])
        at = lambda line, y: (int(line[0] * y + line[1]), y)
        pts = np.array([at(lane.left, y2), at(lane.left, y1), at(lane.right, y1), at(lane.right, y2)])
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (40, 40, 220) if lane.departing else (90, 200, 80))
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
        for side, a, b in (("left", 0, 1), ("right", 3, 2)):
            color = (50, 50, 255) if lane.departing == side else (255, 255, 255)
            cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])), color, 5)

    def _tag(self, d, x, y, text, color):
        x, y = max(x, 0), max(y, 0)
        d.rectangle((x, y, x + d.textlength(text, font=self.small) + 8, y + 20), fill=(0, 0, 0, 170))
        d.text((x + 4, y + 1), text, font=self.small, fill=color)


class Beeper:
    """Bíp ở luồng riêng để không chặn video. Chỉ có tiếng trên Windows."""

    def __init__(self, enabled=True):
        self.enabled = enabled and sys.platform == "win32"
        self.next_at = 0.0

    def play(self, level):
        now = time.monotonic()
        if not self.enabled or level == 0 or now < self.next_at:
            return
        import winsound
        freq, ms, gap = (1800, 120, 0.25) if level == 2 else (1000, 150, 1.0)
        self.next_at = now + gap
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()
