"""Thế giới mô phỏng: con đường, giao thông, biển báo, chướng ngại vật và xe của mình.

Mọi vật được định vị bằng (s, d): s là quãng đường dọc theo tim đường, d là độ lệch
ngang (dương = bên phải). Đơn vị: mét, giây, m/s, radian. File này không phụ thuộc Pygame.
"""
import math
import random
from dataclasses import dataclass, field

import numpy as np

LANES, LANE_W = 3, 3.5
EDGE = LANES * LANE_W / 2     # mép phần đường xe chạy
SHOULDER = 1.6
MEDIAN = 3.0                  # dải phân cách giữa hai chiều
LIMITS = (40, 50, 60, 80)
KMH = 3.6

# loại: (dài, rộng, cao, tốc độ mong muốn thấp nhất, cao nhất tính bằng km/h)
KINDS = {
    "car": (4.4, 1.8, 1.45, 45, 80),
    "suv": (4.8, 1.95, 1.8, 45, 75),
    "truck": (8.5, 2.4, 3.3, 35, 55),
    "bus": (11.0, 2.5, 3.2, 40, 60),
    "moto": (2.0, 0.75, 1.6, 30, 50),
    "barrier": (1.4, 2.6, 1.1, 0, 0),
    "person": (0.5, 0.6, 1.7, 0, 0),
}
COLORS = [(214, 48, 49), (45, 110, 200), (236, 240, 241), (55, 60, 68), (240, 170, 40),
          (30, 150, 110), (150, 160, 170), (120, 70, 160)]


def lane_center(i):
    return (i - (LANES - 1) / 2) * LANE_W


def lane_of(d):
    return min(max(round(d / LANE_W + (LANES - 1) / 2), 0), LANES - 1)


def idm(v, v0, gap=None, v_lead=0.0, time_gap=1.5, accel=1.7, decel=2.2, min_gap=2.5):
    """Intelligent Driver Model: gia tốc để vừa đạt v0 vừa giữ khoảng cách với xe trước."""
    a = accel * max(1 - (v / max(v0, 0.5)) ** 4, -1.8)
    if gap is not None:
        want = min_gap + max(0.0, v * time_gap + v * (v - v_lead) / (2 * math.sqrt(accel * decel)))
        a -= accel * (want / max(gap, 0.3)) ** 2
    return a


class Road:
    """Tim đường nối các đoạn thẳng và cong, sinh thêm dần khi xe chạy tới."""
    DS = 2.0

    @staticmethod
    def lit(s):
        """Đoạn này có đèn đường không: cứ 900 m có đèn lại tới 500 m không đèn."""
        return (s + 500) % 1400 < 900

    def __init__(self, rng):
        self.rng = rng
        self.k = np.zeros(200)  # độ cong; dương = cua phải
        self._integrate()

    def _integrate(self):
        self.heading = np.concatenate([[0], np.cumsum(self.k[:-1]) * self.DS])
        mid = self.heading + self.k * self.DS / 2
        self.x = np.concatenate([[0], np.cumsum(np.sin(mid[:-1])) * self.DS])
        self.y = np.concatenate([[0], np.cumsum(np.cos(mid[:-1])) * self.DS])
        self.length = (len(self.k) - 1) * self.DS

    def ensure(self, s):
        if s < self.length - 10:
            return
        parts = [self.k]
        for _ in range(12):
            parts.append(np.zeros(int(self.rng.uniform(120, 350) / self.DS)))
            n = int(self.rng.uniform(150, 320) / self.DS)
            peak = self.rng.choice((-1, 1)) / self.rng.uniform(260, 600)
            parts.append(peak * np.sin(np.linspace(0, math.pi, n)) ** 2)
        self.k = np.concatenate(parts)
        self._integrate()

    def curvature(self, s):
        return float(self.k[min(max(int(s / self.DS), 0), len(self.k) - 1)])

    def pose(self, s, d=0.0):
        """(s, d) -> x, y, hướng. Nhận cả số lẫn mảng numpy."""
        if isinstance(s, (int, float)):  # đường nhanh cho từng vật
            i = min(max(int(s / self.DS), 0), len(self.x) - 2)
            t, back = min(max(s / self.DS - i, 0.0), 1.0), min(s, 0.0)
            h = self.heading[i] + (self.heading[i + 1] - self.heading[i]) * t
            x = self.x[i] + (self.x[i + 1] - self.x[i]) * t
            y = self.y[i] + (self.y[i + 1] - self.y[i]) * t
            sin, cos = math.sin(h), math.cos(h)
            return float(x + sin * back + cos * d), float(y + cos * back - sin * d), float(h)
        s = np.asarray(s, float)
        i = np.clip((s / self.DS).astype(int), 0, len(self.x) - 2)
        t = np.clip(s / self.DS - i, 0, 1)
        h, x, y = (a[i] + (a[i + 1] - a[i]) * t for a in (self.heading, self.x, self.y))
        back = np.minimum(s, 0)  # trước vạch xuất phát: kéo thẳng ra sau
        return x + np.sin(h) * back + np.cos(h) * d, y + np.cos(h) * back - np.sin(h) * d, h


@dataclass(eq=False)
class Body:
    """Bất kỳ vật nào trên đường mà các xe phải tránh."""
    kind: str
    s: float
    d: float
    v: float = 0.0        # dọc theo đường
    vd: float = 0.0       # ngang đường
    v0: float = 0.0
    lane: int = 0
    color: tuple = (200, 200, 200)
    signal: str = None
    signal_time: float = 0.0
    braking: bool = False
    stalled: bool = False
    cooldown: float = 0.0
    forced_brake: float = 0.0

    @property
    def length(self):
        return KINDS[self.kind][0]

    @property
    def width(self):
        return KINDS[self.kind][1]

    @property
    def height(self):
        return KINDS[self.kind][2]

    @property
    def claimed_d(self):
        """Vị trí ngang mà xe đang hướng tới."""
        return self.d if self.fixed or self.kind == "person" else lane_center(self.lane)

    @property
    def fixed(self):
        return self.stalled or self.kind == "barrier"


@dataclass(eq=False)
class Ego(Body):
    """Xe của mình: mô hình xe đạp động học (kinematic bicycle) trong hệ tọa độ đường."""
    WHEELBASE = 2.7
    psi: float = 0.0      # góc lệch hướng so với đường
    steer: float = 0.0    # góc bánh lái
    accel: float = 0.0
    claim: float = None   # vị trí ngang sẽ tới khi đang tự chuyển làn

    @property
    def claimed_d(self):
        return self.d if self.claim is None else self.claim

    def max_steer(self, lateral_accel=5.0):
        return min(0.55, math.atan(lateral_accel * self.WHEELBASE / max(self.v, 1.0) ** 2))

    def step(self, accel, steer, curvature, dt):
        limit = self.max_steer()
        steer = min(max(steer, -limit), limit)
        self.steer += min(max(steer - self.steer, -0.9 * dt), 0.9 * dt)
        # Phanh gấp dồn lực rất nhanh, còn ga thì êm hơn.
        jerk = (30 if accel < self.accel else 8) * dt
        self.accel += min(max(accel - self.accel, -jerk), jerk)
        self.v = max(0.0, self.v + self.accel * dt)
        if self.v == 0.0:
            self.accel = max(self.accel, 0.0)
        ds = self.v * math.cos(self.psi) / (1 - curvature * self.d)
        self.vd = self.v * math.sin(self.psi)
        self.s += ds * dt
        self.d += self.vd * dt
        self.psi += (self.v * math.tan(self.steer) / self.WHEELBASE - curvature * ds) * dt
        self.psi = min(max(self.psi, -0.6), 0.6)
        lo, hi = -(EDGE + 0.9 - self.width / 2), EDGE + SHOULDER - self.width / 2
        scraping = not lo <= self.d <= hi
        if scraping:  # quệt hộ lan
            self.d, self.psi = min(max(self.d, lo), hi), 0.0
            self.v = max(0.0, self.v - 6 * dt)
        self.braking = accel < -0.6
        return scraping


@dataclass
class Sign:
    s: float
    limit: int
    read: bool = False


@dataclass
class World:
    seed: int = 0
    density: int = 16
    events: bool = True         # tự sinh chướng ngại vật
    traffic: list = field(default_factory=list)
    signs: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.road = Road(self.rng)
        self.ego = Ego("car", 0.0, lane_center(1), v=50 / KMH, color=(0, 170, 190))
        self.time = 0.0
        self.crash_time = 0.0
        self.collisions = 0
        self.scraping = False
        self.passed_limit = 60
        self.next_sign, self.last_sign = 90.0, None
        self.next_event = 700.0
        self.oncoming = []
        for _ in range(self.density):
            self._spawn(self.rng.uniform(35, 260))
        for lane in range(LANES):  # chiều ngược lại chỉ để nhìn, mỗi làn một tốc độ nên không đâm nhau
            for i in range(4):
                b = self._new_vehicle(lane)
                b.s, b.v = -60 + i * 95 + self.rng.uniform(0, 45), (62 - 9 * lane) / KMH
                b.d = -(EDGE + MEDIAN + LANE_W / 2 + lane * LANE_W)
                self.oncoming.append(b)

    # ---------- truy vấn ----------
    def bodies(self):
        return [*self.traffic, self.ego]

    def ahead(self, who, d=None, margin=0.25, reach=150.0):
        """Vật gần nhất phía trước chắn ngang vị trí d: (vật, khoảng hở) hoặc (None, None)."""
        d = who.d if d is None else d
        best, best_gap = None, reach
        for b in self.bodies():
            if b is who or b.s <= who.s:
                continue
            # Xe đang chuyển làn chiếm chỗ ở cả làn cũ lẫn làn sắp vào.
            aside = min(abs(b.d - d), abs(b.claimed_d - d))
            if aside >= (b.width + who.width) / 2 + margin:
                continue
            gap = b.s - who.s - (b.length + who.length) / 2
            if gap < best_gap:
                best, best_gap = b, gap
        return (best, best_gap) if best else (None, None)

    def lane_free(self, who, lane):
        """Có đủ chỗ cho who chuyển sang làn này không, xét cả xe tới từ phía sau."""
        if not 0 <= lane < LANES:
            return False
        center = lane_center(lane)
        for b in self.bodies():
            if b is who:
                continue
            near = abs(b.d - center) < (b.width + LANE_W) / 2 - 0.3
            moving_in = b.kind not in ("barrier", "person") and b.lane == lane and not b.fixed
            if not (near or moving_in):
                continue
            gap = abs(b.s - who.s) - (b.length + who.length) / 2
            if b.s >= who.s:
                need = 5 + 0.5 * who.v + 2.5 * max(0.0, who.v - b.v)
            else:
                need = 4 + 0.4 * b.v + 3.0 * max(0.0, b.v - who.v)
            if gap < need:
                return False
        return True

    def limit_at(self, s):
        return next((g.limit for g in reversed(self.signs) if g.s <= s), self.passed_limit)

    # ---------- sự kiện ----------
    def add_obstacle(self, distance=None, lane=None):
        """Rào chắn hoặc xe chết máy trong làn."""
        s = self.ego.s + (distance or max(55.0, self.ego.v * 4.5))
        lane = lane_of(self.ego.d) if lane is None else lane
        # Dọn trống chỗ đặt và quãng phanh phía trước nó, để xe khác không bị rào hiện ra ngay trước mũi.
        self.traffic = [b for b in self.traffic if not -45 < b.s - s < 14
                        or min(abs(b.d - lane_center(lane)), abs(b.claimed_d - lane_center(lane))) > 2.5]
        if self.rng.random() < 0.6:
            b = Body("barrier", s, lane_center(lane), lane=lane)
        else:
            b = Body("car", s, lane_center(lane), lane=lane, stalled=True, color=self.rng.choice(COLORS))
        self.traffic.append(b)
        return b

    def add_pedestrian(self):
        s = self.ego.s + max(22.0, self.ego.v * 3.2)
        self.traffic = [b for b in self.traffic if abs(b.s - s) > 9]
        b = Body("person", s, EDGE + 0.8, vd=-1.7, color=self.rng.choice(COLORS))
        self.traffic.append(b)
        return b

    def brake_lead(self):
        """Xe ngay phía trước phanh gấp. Trả về xe đó, hoặc None nếu không có."""
        lead, gap = self.ahead(self.ego, reach=90)
        if lead is None or lead.fixed or lead.kind == "person":
            return None
        lead.forced_brake = 2.5
        return lead

    # ---------- cập nhật ----------
    def step(self, accel, steer, dt):
        self.time += dt
        ego = self.ego
        self.road.ensure(ego.s + 700)
        if self.crash_time > 0:
            self.crash_time -= dt
            if self.crash_time <= 0:  # làm lại từ giữa làn, dọn chỗ xung quanh
                self.traffic = [b for b in self.traffic if abs(b.s - ego.s) > 45]
                ego.lane = lane_of(ego.d)
                ego.d, ego.psi, ego.steer, ego.v, ego.accel = lane_center(ego.lane), 0, 0, 30 / KMH, 0
            return
        self.scraping = ego.step(accel, steer, self.road.curvature(ego.s), dt)
        ego.lane = lane_of(ego.d)
        for b in list(self.traffic):
            self._drive(b, dt)
        for b in self.oncoming:
            b.s -= b.v * dt
            if b.s < ego.s - 60:
                b.s += 380
            elif b.s > ego.s + 340:
                b.s -= 380
        self._populate()
        for b in self.traffic:
            if (abs(b.s - ego.s) < (b.length + ego.length) / 2 - 0.1
                    and abs(b.d - ego.d) < (b.width + ego.width) / 2 - 0.08):
                self.collisions += 1
                self.crash_time = 2.5
                ego.v = ego.accel = 0.0
                ego.braking = True
                break

    def _drive(self, b, dt):
        if b.kind == "person":
            b.d += b.vd * dt
            if b.d < -EDGE - 1.2:
                self.traffic.remove(b)
            return
        if b.fixed:
            return
        target = lane_center(b.lane)
        changing = abs(target - b.d) > 0.3
        v0 = min(b.v0, self.limit_at(b.s) / KMH * 1.02)
        lead, gap = self.ahead(b, margin=0.1 if changing else 0.25)
        # Trước vật đứng yên thì dừng xa để còn chỗ lách; đang lách thì được áp sát.
        room = 1.2 if changing else 14.0 if lead and lead.fixed else 5.0 if lead and lead.v < 1 else 2.5
        a = idm(b.v, v0, gap, lead.v if lead else 0.0, 0.5 if changing else 1.5, min_gap=room)
        if changing:
            other, room = self.ahead(b, target)
            a = min(a, idm(b.v, v0, room, other.v if other else 0.0))
        if b.forced_brake > 0:
            b.forced_brake -= dt
            a = -6.5
        a = max(a, -7.5)
        b.braking = a < -0.7
        b.v = max(0.0, b.v + a * dt)
        b.s += b.v * dt

        b.cooldown -= dt
        if b.signal:
            b.signal_time += dt
            if b.signal_time > 1.0 and b.vd == 0 and abs(target - b.d) < 0.05:
                side = -1 if b.signal == "left" else 1
                if self.lane_free(b, b.lane + side):
                    b.lane += side
                elif b.signal_time > 4:
                    b.signal, b.cooldown = None, 2.0
        elif b.cooldown <= 0 and lead and gap < 20 + 2.2 * b.v and lead.v < 0.8 * v0:
            sides = [x for x in (-1, 1) if self.lane_free(b, b.lane + x)]
            if sides:
                b.signal, b.signal_time = ("left" if self.rng.choice(sides) < 0 else "right"), 0.0
            b.cooldown = 1.0
        move = lane_center(b.lane) - b.d
        if abs(move) > 0.02:
            rate = min(1.3, 0.25 + 1.5 * abs(move), 0.5 * b.v)
            if rate < 0.35 and self._side_clear(b, math.copysign(0.4, move)):
                rate = 0.35  # nhích ngang để không kẹt cứng khi đang lách dở
            b.vd = math.copysign(rate, move)
            b.d += math.copysign(min(rate * dt, abs(move)), move)
        else:
            if b.vd:
                b.signal, b.cooldown = None, self.rng.uniform(4, 9)
            b.vd = 0.0

    def _side_clear(self, b, shift):
        return not any(o is not b and abs(o.s - b.s) < (o.length + b.length) / 2 + 0.3
                       and abs(o.d - b.d - shift) < (o.width + b.width) / 2 + 0.2 for o in self.bodies())

    def _new_vehicle(self, lane):
        kinds = ("car", "suv", "truck", "bus", "moto")
        weights = [(5, 3, 0.4, 0.2, 0), (4, 3, 1.2, 0.8, 0.6), (2, 1, 1.2, 0.8, 5)][lane]
        kind = self.rng.choices(kinds, weights)[0]
        low, high = KINDS[kind][3:]
        speed = self.rng.uniform(low, high) / KMH
        return Body(kind, 0.0, lane_center(lane), v=speed, v0=speed, lane=lane,
                    color=self.rng.choice(COLORS), cooldown=self.rng.uniform(1, 6))

    def _spawn(self, offset):
        b = self._new_vehicle(self.rng.randrange(LANES))
        b.s = self.ego.s + offset
        if any(abs(o.s - b.s) < 16 + (o.length + b.length) / 2 and abs(o.d - b.d) < 3
               for o in self.bodies()):
            return
        b.v = min(b.v, self.limit_at(b.s) / KMH)
        if offset < 0:  # xe từ phía sau phải nhanh hơn thì mới tới được
            b.v0 = max(b.v0, KINDS[b.kind][4] / KMH)
        self.traffic.append(b)

    def _populate(self):
        s = self.ego.s
        self.traffic = [b for b in self.traffic if -110 < b.s - s < 330]
        if len(self.traffic) < self.density and self.rng.random() < 0.08:
            self._spawn(self.rng.uniform(210, 300) if self.rng.random() < 0.75 else self.rng.uniform(-100, -75))
        while self.next_sign < s + 400:
            limit = self.rng.choice([x for x in LIMITS if x != self.last_sign])
            self.signs.append(Sign(self.next_sign, limit))
            self.last_sign = limit
            self.next_sign += self.rng.uniform(450, 800)
        while self.signs and self.signs[0].s < s - 120:
            self.passed_limit = self.signs.pop(0).limit
        if self.events and s + 260 > self.next_event:
            self.add_obstacle(self.next_event - s, self.rng.randrange(LANES))
            self.next_event += self.rng.uniform(700, 1300)
