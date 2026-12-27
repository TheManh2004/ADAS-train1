"""ADAS của xe mình: TSR, FCW/AEB, LDW, điểm mù, ACC, giữ làn (PID) và tự chuyển làn.

Khác với bản video, ở đây khoảng cách và vận tốc lấy thẳng từ mô phỏng (coi như
cảm biến hoàn hảo), để kiểm tra riêng phần ra quyết định và điều khiển.
"""
import math
from collections import deque
from dataclasses import dataclass

from .world import KMH, LANE_W, LANES, idm, lane_center, lane_of

SAFE, WARNING, DANGER = 0, 1, 2
SIDE = {"left": -1, "right": 1}
SIDE_VI = {"left": "trái", "right": "phải"}


@dataclass
class Driver:
    throttle: float = 0.0  # 0..1
    brake: float = 0.0     # 0..1
    steer: float = 0.0     # -1 (trái) .. 1 (phải)


class Pid:
    """Đầu ra là gia tốc ngang mong muốn (m/s²) để kéo xe về quỹ đạo."""

    def __init__(self, kp=1.1, ki=0.12, kd=1.9, limit=2.8):
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def __call__(self, error, error_rate, dt):
        self.integral = min(max(self.integral + error * dt, -1.5), 1.5)
        out = self.kp * error + self.ki * self.integral + self.kd * error_rate
        return min(max(out, -self.limit), self.limit)


class Adas:
    SIGN_RANGE = 45.0   # tầm đọc được biển báo (m)
    AEB_DECEL = 8.5
    BEAM_RANGE = 300.0  # tầm camera nhận ra đèn xe khác (m)
    MAX_MASKS = 8

    def __init__(self, cfg):
        self.cfg = cfg
        self.acc = self.lka = self.auto = False
        self.aeb = True
        self.set_speed = float(cfg["vehicle"]["set_speed"])
        self.time_gap = cfg["vehicle"]["time_gap"]
        self.pid = Pid()
        self.log = deque(maxlen=6)
        self.stats = {"ldw": 0, "aeb": 0, "changes": 0}
        self.limit = None
        self.sign_flash = 0.0
        self.signal, self.signal_time = None, 0.0
        self.change = None            # (d đầu, d cuối, tiến độ 0..1)
        self.target_lane, self.target_d = 1, 0.0
        self.since_change, self.stuck = 0.0, 0.0
        self.lead, self.gap = None, None
        self.threat, self.ttc, self.level = None, math.inf, SAFE
        self.aeb_active = False
        self.departing, self.blocked = None, False
        self.blind = {"left": False, "right": False}
        self.reason, self.offset, self.goal_speed = "", 0.0, 0.0
        self.ahb, self.dark = True, False   # đèn pha thích ứng; trời có tối không
        self.high_beam, self.beam_reason = False, ""
        self.beam_masks = []                # các khoảng góc (trái, phải) phải tắt để không chói, radian
        self.masked = 0

    # ---------- nút bấm ----------
    def set_mode(self, mode):
        """1: tự lái tay, 2: ACC + giữ làn, 3: thêm tự chuyển làn."""
        self.acc = self.lka = mode >= 2
        self.auto = mode == 3
        self.pid.reset()
        self.change = None
        self.signal = None

    @property
    def mode(self):
        return 3 if self.auto else 2 if self.acc and self.lka else 1

    def toggle(self, name):
        setattr(self, name, not getattr(self, name))
        if name == "auto" and self.auto:
            self.acc = self.lka = True
        elif name in ("acc", "lka") and not getattr(self, name):
            self.auto = False
        if name == "lka":
            self.pid.reset()
            self.change = None

    def change_set_speed(self, delta):
        self.set_speed = min(max(self.set_speed + delta, 20), 100)
        print(f"set_speed: {self.set_speed}")

    def toggle_signal(self, side):
        self.signal = None if self.signal == side else side
        self.signal_time = 0.0

    def note(self, world, text):
        self.log.append((world.time, text))

    # ---------- mỗi bước mô phỏng ----------
    def update(self, world, driver, dt):
        """Trả về (gia tốc, góc lái) cho xe."""
        ego = world.ego
        self.since_change += dt
        self.sign_flash = max(0.0, self.sign_flash - dt)
        self._read_signs(world)
        if driver.brake and self.acc:
            self.acc = self.auto = False
            self.note(world, "Người lái phanh: tắt ACC")

        steer = self._lateral(world, driver, dt)
        self._assess_collision(world)
        self._check_lane(world, driver)
        accel = self._longitudinal(world, driver)
        self._headlights(world)
        ego.signal = self.signal
        ego.claim = self.change[1] if self.change else None
        return accel, steer

    def _read_signs(self, world):
        for sign in world.signs:
            if not sign.read and 0 < sign.s - world.ego.s < self.SIGN_RANGE:
                sign.read = True
                self.limit, self.sign_flash = sign.limit, 3.0
                self.note(world, f"Đọc biển giới hạn {sign.limit} km/h")

    def _assess_collision(self, world):
        """FCW: thời gian tới va chạm với mọi vật sẽ nằm trên đường đi của xe."""
        ego = world.ego
        self.threat, self.ttc = None, math.inf
        for b in world.traffic:
            gap = b.s - ego.s - (b.length + ego.length) / 2
            closing = ego.v - b.v
            if b.s <= ego.s or gap > 120 or closing < 0.3:
                continue
            ttc = max(gap, 0.0) / closing
            if ttc > 6:
                continue
            # Vị trí ngang của hai bên vào lúc gặp nhau.
            path = self.target_d if self.lka and not self.change else ego.d + ego.vd * min(ttc, 1.0)
            other = b.d + b.vd * ttc
            reach = (b.width + ego.width) / 2 + 0.2
            crossing = b.kind == "person" and min(b.d, other) - reach < path < max(b.d, other) + reach
            if (abs(other - path) < reach or crossing) and ttc < self.ttc:
                self.threat, self.ttc = b, ttc
        fcw = self.cfg["fcw"]
        # Chạy càng nhanh càng cần phanh sớm: v/(2a) là thời gian tối thiểu để kịp dừng.
        closing = ego.v - self.threat.v if self.threat else 0.0
        danger = max(fcw["ttc_danger"], closing / (2 * self.AEB_DECEL) + 0.45)
        warning = max(fcw["ttc_warning"], danger + 0.8)
        level = DANGER if self.ttc < danger else WARNING if self.ttc < warning else SAFE
        self.level = level
        if self.aeb and level == DANGER and not self.aeb_active and ego.v > 1.5:
            self.aeb_active = True
            self.stats["aeb"] += 1
            self.note(world, f"Phanh khẩn cấp, TTC {self.ttc:.1f} s")
        elif self.aeb_active and (self.threat is None or not self.aeb):
            self.aeb_active = False

    def _check_lane(self, world, driver):
        """LDW và cảnh báo điểm mù."""
        ego = world.ego
        self.offset = ego.d - lane_center(lane_of(ego.d))
        for side, sign in SIDE.items():
            self.blind[side] = any(
                abs(b.d - (ego.d + sign * LANE_W)) < 1.6 and -9 < b.s - ego.s < 4 for b in world.traffic)
        touching = abs(self.offset) + ego.width / 2 > LANE_W / 2
        side = ("left" if self.offset < 0 else "right") if touching else None
        steering = self.lka and abs(self.target_d - lane_center(self.target_lane)) > 0.05  # hệ thống tự đưa về làn
        intended = steering or self.change is not None or self.signal is not None and (
            self.signal == side or ego.vd * SIDE[self.signal] > 0)
        departing = side if side and not intended and ego.v * KMH >= self.cfg["ldw"]["min_speed"] else None
        if departing and not self.departing:
            self.stats["ldw"] += 1
            self.note(world, f"Lệch làn {SIDE_VI[departing]}, không bật xi-nhan")
        self.departing = departing

    def _longitudinal(self, world, driver):
        ego = world.ego
        self.lead, self.gap = world.ahead(ego, reach=120)
        if self.aeb_active:
            self.reason = "PHANH KHẨN CẤP"
            return -self.AEB_DECEL
        if not self.acc:
            self.goal_speed = ego.v * KMH
            self.reason = "Người lái điều khiển ga và phanh"
            return 3.0 * driver.throttle - 7.0 * driver.brake - 0.25 - 0.0006 * ego.v ** 2

        limited = self.limit is not None and self.limit < self.set_speed
        self.goal_speed = self.limit if limited else self.set_speed
        v0 = self.goal_speed / KMH
        accel = idm(ego.v, v0)
        self.reason = f"Theo biển giới hạn {self.limit}" if limited else "Chạy theo tốc độ đặt"
        options = [(self.lead, self.gap, self.change is not None)]
        if self.change:
            options.append((*world.ahead(ego, self.change[1], reach=120), False))
        for lead, gap, leaving in options:
            if lead is None:
                continue
            # Đang rời làn thì cho áp sát hơn; vật đứng yên thì dừng xa để còn chỗ lách.
            standing = 14.0 if lead.fixed else 6.0 if lead.v < 1 else 3.5
            room, t = (1.2, 0.5) if leaving else (standing, self.time_gap)
            a = idm(ego.v, v0, gap, lead.v, t, min_gap=room)
            if a < accel:
                if a < accel - 0.25 and gap < 70:
                    self.reason = (f"Chướng ngại vật cách {gap:.0f} m" if lead.fixed or lead.kind == "person"
                                   else f"Giữ khoảng cách xe trước {gap:.0f} m")
                accel = a
        if driver.throttle:
            accel = max(accel, 2.0)
        return max(accel, -4.5)

    def _headlights(self, world):
        """Đèn pha thích ứng: chiếu xa khi trời tối, đường không đèn, và tắt đúng phần có xe khác."""
        ego = world.ego
        fast = ego.v * KMH > (30 if self.high_beam else 40)
        self.beam_masks, self.masked = [], 0
        self.high_beam = self.ahb and self.dark and fast and not world.road.lit(ego.s)
        self.beam_reason = ("AHB tắt" if not self.ahb else "" if self.high_beam else
                            "đường có đèn" if world.road.lit(ego.s) else "xe chạy chậm")
        if self.high_beam:
            self._mask_vehicles(world)

    def _mask_vehicles(self, world):
        ego, road = world.ego, world.road
        x0, y0, heading = road.pose(ego.s, ego.d)
        heading += ego.psi
        fx, fy = math.sin(heading), math.cos(heading)
        x0, y0 = x0 + fx * ego.length / 2, y0 + fy * ego.length / 2
        spans = []
        for b in [*world.traffic, *world.oncoming]:
            if b.kind in ("person", "barrier") or not -5 < b.s - ego.s < self.BEAM_RANGE:
                continue
            x, y, h = road.pose(b.s, b.d)
            ux, uy, angles, near, front = math.sin(h), math.cos(h), [], math.inf, False
            for along in (-b.length / 2, b.length / 2):
                for side in (-b.width / 2, b.width / 2):
                    dx, dy = x + ux * along + uy * side - x0, y + uy * along - ux * side - y0
                    ahead, across = dx * fx + dy * fy, dx * fy - dy * fx
                    front = front or ahead > 0
                    # Giữ cả góc xe nằm phía sau, nếu không xe đi song song chỉ được che một phần.
                    angles.append(math.atan2(across, ahead))
                    near = min(near, math.hypot(dx, dy))
            if front:
                pad = 0.012 + 0.9 / max(near, 1.0)  # hai đèn lệch tâm xe gần 0,9 m
                spans.append((min(angles) - pad, max(angles) + pad))
        self.masked = len(spans)
        merged = []
        for low, high in sorted(spans):
            if merged and low <= merged[-1][1] + 0.02:
                merged[-1] = (merged[-1][0], max(merged[-1][1], high))
            else:
                merged.append((low, high))
        while len(merged) > self.MAX_MASKS:  # quá số vùng đèn tắt được: gộp hai vùng gần nhau nhất
            i = min(range(len(merged) - 1), key=lambda i: merged[i + 1][0] - merged[i][1])
            merged[i:i + 2] = [(merged[i][0], merged[i + 1][1])]
        self.beam_masks = merged

    # ---------- lái ----------
    def _lateral(self, world, driver, dt):
        ego = world.ego
        curvature = world.road.curvature(ego.s + 0.25 * ego.v)
        self.signal_time += dt
        self.blocked = False
        if driver.steer or not self.lka:
            self.change = None
            self.target_lane, self.target_d = lane_of(ego.d), ego.d
            self.pid.reset()
            if not self.lka and self.signal and self._entered_lane(world):
                self.signal = None
            return driver.steer * ego.max_steer(2.2)

        rate = 0.0  # vận tốc ngang mà quỹ đạo yêu cầu
        if self.auto and not self.change and not self.signal:
            self._decide_lane(world)
        if self.signal and not self.change:
            self._try_change(world)
        if self.change:
            start, end, progress = self.change
            length = max(10.0, 3.4 * ego.v)
            progress += ego.v * dt / length
            lane = self.target_lane
            self.stuck = self.stuck + dt if ego.v < 0.2 else 0.0
            if self.stuck > 4 or progress < 0.35 and not world.lane_free(ego, lane):  # nhường, quay lại làn cũ
                back = lane_of(start)
                self.stuck = 0.0
                self.note(world, "Hủy chuyển làn, nhường đường")
                self.target_lane, self.target_d = back, lane_center(back)
                self.change, self.signal, self.since_change = None, None, 0.0
            elif progress >= 1:
                self.target_d, self.change, self.signal, self.since_change = end, None, None, 0.0
            else:
                self.change = (start, end, progress)
                self.target_d = start + (end - start) * progress * progress * (3 - 2 * progress)
                rate = (end - start) * 6 * progress * (1 - progress) * ego.v / length
        else:
            goal = lane_center(self.target_lane)
            shift = min(max(goal - self.target_d, -0.9 * dt), 0.9 * dt)
            self.target_d += shift
            rate = shift / dt
        pull = self.pid(self.target_d - ego.d, rate - ego.vd, dt)
        # Bù trước độ cong của đường, PID chỉ phải sửa phần sai còn lại.
        return math.atan(ego.WHEELBASE * (curvature + pull / max(ego.v, 3.0) ** 2))

    def _entered_lane(self, world):
        """Lái tay: tự tắt xi-nhan khi đã vào giữa làn mới."""
        lane = lane_of(world.ego.d)
        if not hasattr(self, "_signal_lane") or self.signal_time < 0.1:
            self._signal_lane = lane
        return lane != self._signal_lane and abs(world.ego.d - lane_center(lane)) < 0.5

    def _try_change(self, world):
        ego, lane = world.ego, self.target_lane + SIDE[self.signal]
        if not 0 <= lane < LANES:
            self.note(world, f"Không có làn bên {SIDE_VI[self.signal]}")
            self.signal = None
        elif self.signal_time < 0.9 or ego.v < 2 and world.ahead(ego, reach=4.5)[0]:
            return  # báo trước cho xe khác
        elif world.lane_free(ego, lane):
            self.note(world, f"Chuyển sang làn {SIDE_VI[self.signal]}")
            self.stats["changes"] += 1
            self.target_lane = lane
            self.change = (ego.d, lane_center(lane), 0.0)
        else:
            self.blocked = True
            if self.auto and self.signal_time > 5:
                self.signal, self.since_change = None, 0.0

    def _decide_lane(self, world):
        """Tự lái: vượt khi xe trước chậm hoặc có vật cản, chọn làn thoáng hơn."""
        ego = world.ego
        lead, gap = world.ahead(ego, lane_center(self.target_lane), reach=120)
        want = min(self.set_speed, self.limit or 999) / KMH
        blocked = lead is not None and lead.fixed
        if lead is None or lead.kind == "person" or self.since_change < (1.0 if blocked else 4.0):
            return
        if not blocked and (lead.v > want - 2.5 or gap > 15 + 1.8 * ego.v):
            return
        best, best_score = None, (gap if not blocked else 0) + 15
        for side, sign in SIDE.items():
            lane = self.target_lane + sign
            if not world.lane_free(ego, lane):
                continue
            other, room = world.ahead(ego, lane_center(lane), reach=120)
            if other is None:
                score = 130
            else:
                score = (0 if other.fixed else room) + 6 * min(other.v - lead.v, 5)
            score += 3 if side == "left" else 0  # ưu tiên vượt bên trái
            if score > best_score:
                best, best_score = side, score
        if best:
            what = "có chướng ngại vật" if blocked else f"xe trước chỉ {lead.v * KMH:.0f} km/h"
            self.note(world, f"Xin vượt bên {SIDE_VI[best]}: {what}")
            self.signal, self.signal_time = best, 0.0
