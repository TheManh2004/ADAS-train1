"""Kịch bản dựng sẵn để trình bày: mỗi kịch bản tự sắp đặt tình huống, tự đo và tự chấm kết quả."""
import math
from dataclasses import dataclass, field

from .control import Driver
from .world import COLORS, EDGE, KMH, LANE_W, Body, Sign, World, lane_center


def car(world, kind, gap, lane, speed, color=0):
    """Thêm một xe cách mũi xe mình gap mét (đo tới đuôi xe đó), không tự ý chuyển làn."""
    b = Body(kind, 0.0, lane_center(lane), v=speed / KMH, v0=speed / KMH, lane=lane, color=COLORS[color], cooldown=1e9)
    b.s = world.ego.s + gap + (b.length + world.ego.length) / 2
    world.traffic.append(b)
    return b


@dataclass
class Trial:
    """Một lần chạy kịch bản. Lớp con mô tả tình huống; lớp này lo đo đạc và kết thúc."""
    no_adas: bool = False       # người lái không phản ứng và mọi hỗ trợ đều tắt
    time: float = 0.0
    done: bool = False
    passed: bool = False
    reached: bool = False       # đã đi hết diễn biến, không phải hết giờ
    min_gap: float = math.inf
    min_ttc: float = math.inf
    first_warning: float = None
    hold: float = 0.0
    actors: dict = field(default_factory=dict)

    name = title = hint = ""
    mode, speed, limit_time = 2, 50, 25.0

    def start(self, seed=3):
        self.world = World(seed=seed, density=0, events=False)
        self.world.next_sign = math.inf
        self.world.ego.v = self.speed / KMH
        self.setup(self.world)
        return self.world

    def prepare(self, adas):
        adas.set_speed = float(self.speed)
        adas.set_mode(1 if self.no_adas else self.mode)
        adas.aeb = adas.ahb = not self.no_adas

    # Lớp con viết lại các hàm này.
    def setup(self, world):
        pass

    def script(self, world, adas):
        """Diễn biến theo thời gian."""

    def finished(self, world, adas):
        return world.ego.v < 0.3 and self.time > 4

    def judge(self, world, adas):
        return True

    def pilot(self, world, adas):
        """Người lái trong kịch bản; None là để người dùng tự điều khiển."""
        return None

    def driver(self, world, adas):
        if self.no_adas:  # chỉ giữ ga cho đều tốc độ
            return Driver(throttle=min(max((self.speed / KMH - world.ego.v) * 0.8 + 0.18, 0), 1))
        return self.pilot(world, adas)

    def step(self, world, adas, dt):
        """Gọi sau mỗi bước vật lý."""
        if self.done:
            return
        self.time += dt
        self.script(world, adas)
        if adas.gap is not None:
            self.min_gap = min(self.min_gap, max(adas.gap, 0.0))
        self.min_ttc = min(self.min_ttc, adas.ttc)
        if self.first_warning is None and (adas.level or adas.departing):
            self.first_warning = self.time
        crashed = world.collisions > 0
        # Giữ thêm một giây cho người xem kịp thấy kết cục rồi mới hiện bảng.
        self.reached = self.reached or not crashed and self.finished(world, adas)
        if crashed or self.reached or self.time > self.limit_time:
            self.hold += dt
        if self.hold > 1.0:
            self.done = True
            self.passed = self.reached and not crashed and bool(self.judge(world, adas))

    def rows(self, world, adas):
        """Số liệu hiện trên bảng kết quả: (tên, giá trị)."""
        out = [("Va chạm", "CÓ" if world.collisions else "không")]
        if self.min_gap < math.inf and not world.collisions:
            out.append(("Khoảng cách nhỏ nhất", f"{self.min_gap:.1f} m"))
        if self.min_ttc < 10 and not world.collisions:
            out.append(("TTC nhỏ nhất", f"{self.min_ttc:.1f} s"))
        if not self.no_adas:
            out.append(("Phanh khẩn cấp (AEB)", "có dùng" if adas.stats["aeb"] else "không cần"))
        return out


class LeadBrake(Trial):
    name, title = "lead", "Xe trước phanh gấp"
    hint = "Xe trước đang chạy 50 km/h thì phanh tới khi dừng hẳn"

    def setup(self, world):
        self.actors["lead"] = car(world, "car", 20, 1, 50, 1)

    def script(self, world, adas):
        if self.time > 3:
            self.actors["lead"].forced_brake = 9.0


class CrossingPerson(Trial):
    name, title = "person", "Người băng qua đường"
    hint = "Người đi bộ bất ngờ bước ra từ lề phải"

    def script(self, world, adas):
        if self.time > 2 and "person" not in self.actors:
            self.actors["person"] = world.add_pedestrian()

    def finished(self, world, adas):
        person = self.actors.get("person")
        return person is not None and (person.d < world.ego.d - 3 or world.ego.v < 0.3 and person.d < world.ego.d - 2)


class CutIn(Trial):
    name, title = "cut_in", "Xe tạt đầu"
    hint = "Xe bên trái lấn vào ngay trước mũi rồi giảm tốc"

    def setup(self, world):
        self.actors["car"] = car(world, "suv", 5, 0, 52, 3)

    def script(self, world, adas):
        b = self.actors["car"]
        if self.time > 2.5:
            b.signal = "right" if abs(b.d - lane_center(1)) > 0.1 else None
        if self.time > 3:
            b.lane, b.v0 = 1, 30 / KMH

    def finished(self, world, adas):
        return self.time > 12

    def judge(self, world, adas):
        return self.min_gap > 1.0


class CutOut(Trial):
    name, title = "cut_out", "Xe chết máy bị che khuất"
    hint = "Xe tải phía trước lách đi, để lộ xe chết máy ngay trong làn"

    def setup(self, world):
        self.actors["truck"] = car(world, "truck", 22, 1, 50, 2)
        self.actors["broken"] = car(world, "car", 150, 1, 0, 4)
        self.actors["broken"].stalled = True

    def script(self, world, adas):
        truck = self.actors["truck"]
        if self.actors["broken"].s - truck.s < 52:
            truck.lane, truck.signal = 0, "left" if abs(truck.d - lane_center(0)) > 0.1 else None


class SleepyDriver(Trial):
    name, title = "drift", "Buồn ngủ, lệch làn"
    hint = "Người lái buông tay, xe trôi dần. LDW báo rồi bật giữ làn"
    mode, speed = 1, 60

    def setup(self, world):
        self.worst = 0.0
        self.warned_at = None

    def pilot(self, world, adas):
        hold = min(max((self.speed / KMH - world.ego.v) * 0.8 + 0.18, 0), 1)
        drifting = self.time > 2 and not adas.lka and world.ego.psi < 0.022
        return Driver(throttle=hold, steer=0.12 if drifting else 0.0)

    def driver(self, world, adas):
        return self.pilot(world, adas)

    def script(self, world, adas):
        self.worst = max(self.worst, abs(world.ego.d - lane_center(1)))
        if adas.departing and self.warned_at is None:
            self.warned_at = self.time
        if self.warned_at and self.time > self.warned_at + 0.8 and not adas.lka and not self.no_adas:
            # Kéo về làn giữa, nơi xe xuất phát.
            adas.toggle("lka")
            adas.target_lane = 1
            adas.note(world, "Tự bật giữ làn")

    def finished(self, world, adas):
        return (self.warned_at is not None and self.time > self.warned_at + 7) or world.scraping

    def judge(self, world, adas):
        return self.warned_at is not None and abs(world.ego.d - lane_center(1)) < 0.35

    def rows(self, world, adas):
        out = [("LDW cảnh báo lúc", "không có" if self.warned_at is None or self.no_adas else f"giây {self.warned_at:.1f}"),
               ("Lệch xa nhất khỏi tâm làn", f"{self.worst:.2f} m")]
        out.append(("Lúc kết thúc", "quệt hộ lan" if world.scraping else f"lệch {abs(world.ego.d - lane_center(1)):.2f} m"))
        return out


class SpeedSign(Trial):
    name, title = "sign", "Vào khu vực 40 km/h"
    hint = "Đang chạy 70 km/h thì gặp biển giới hạn 40"
    speed, limit_time = 70, 20.0

    def setup(self, world):
        world.passed_limit = 80
        self.sign = Sign(130.0, 40)
        world.signs.append(self.sign)
        self.slow_at = self.at_sign = None

    def script(self, world, adas):
        ego = world.ego
        if self.at_sign is None and ego.s >= self.sign.s:
            self.at_sign = ego.v * KMH
        if self.slow_at is None and ego.v * KMH <= 43:
            self.slow_at = ego.s - self.sign.s

    def finished(self, world, adas):
        return self.at_sign is not None and world.ego.s > self.sign.s + 110

    def judge(self, world, adas):
        return self.slow_at is not None and self.slow_at < 80

    def rows(self, world, adas):
        where = "không giảm" if self.slow_at is None else (
            f"sau biển {self.slow_at:.0f} m" if self.slow_at > 0 else f"trước biển {-self.slow_at:.0f} m")
        return [("Tốc độ khi qua biển", f"{self.at_sign or 0:.0f} km/h"), ("Xuống tới 43 km/h", where),
                ("Tốc độ lúc kết thúc", f"{world.ego.v * KMH:.0f} km/h")]


class Overtake(Trial):
    name, title = "overtake", "Tự vượt xe tải chậm"
    hint = "Làn phải bị chặn, làn trái có xe đang tới từ phía sau"
    mode, speed, limit_time = 3, 60, 40.0

    def setup(self, world):
        self.actors["truck"] = car(world, "truck", 45, 1, 28, 2)
        self.actors["slow"] = car(world, "moto", 24, 2, 30, 5)
        fast = self.actors["fast"] = car(world, "car", 0, 0, 66, 3)
        fast.s = world.ego.s - 22

    def finished(self, world, adas):
        return world.ego.s > self.actors["truck"].s + 18 and adas.change is None

    def judge(self, world, adas):
        return adas.stats["changes"] >= 1

    def rows(self, world, adas):
        return [("Va chạm", "CÓ" if world.collisions else "không"), ("Số lần chuyển làn", str(adas.stats["changes"])),
                ("Vượt xong sau", f"{self.time:.0f} giây" if not world.collisions else "không vượt được")]


SCENARIOS = {c.name: c for c in (LeadBrake, CrossingPerson, CutIn, CutOut, SleepyDriver, SpeedSign, Overtake)}
