"""Vẽ cảnh 3D low-poly bằng phép chiếu phối cảnh trên Pygame, không cần card đồ họa rời."""
import math
import random
from functools import lru_cache

import numpy as np
import pygame
from pygame import gfxdraw

from .meshes import MESHES
from .world import EDGE, LANE_W, LANES, MEDIAN, SHOULDER

NEAR = 0.6
FAR = 300.0
OPP_IN, OPP_OUT = -(EDGE + MEDIAN), -(EDGE + MEDIAN + LANES * LANE_W)

THEMES = {
    "day": dict(name="Ban ngày", sky=((72, 148, 219), (196, 226, 243)), fog=(200, 222, 234), light=1.0, night=0,
                grass=((112, 168, 84), (104, 159, 78)), road=(84, 88, 96), hill=(134, 172, 160), sun=(255, 250, 225)),
    "sunset": dict(name="Hoàng hôn", sky=((58, 62, 122), (255, 172, 112)), fog=(236, 168, 128), light=0.82, night=0.35,
                   grass=((120, 128, 76), (112, 119, 70)), road=(80, 76, 86), hill=(146, 104, 122), sun=(255, 214, 140)),
    "night": dict(name="Ban đêm", sky=((8, 12, 30), (34, 44, 78)), fog=(26, 34, 58), light=0.42, night=1.0,
                  grass=((70, 100, 70), (64, 92, 64)), road=(78, 82, 96), hill=(22, 30, 52), sun=(236, 240, 250)),
}
BASE = {
    "glass": (52, 72, 92), "tire": (28, 29, 32), "rim": (150, 154, 160), "dark": (42, 44, 50), "plate": (240, 240, 232),
    "cargo": (232, 234, 236), "cargo2": (208, 212, 216), "white": (244, 244, 244), "stripe": (222, 50, 44),
    "cone": (244, 112, 32), "skin": (236, 190, 150), "pants": (52, 62, 92), "helmet": (240, 240, 240),
}
# Góc nhìn: lùi sau xe (m), cao (m), góc chúc xuống (độ), tiêu cự (px)
VIEWS = [("Sau xe", (11.5, 5.0, 15.5, 800)), ("Camera hành trình", (-0.9, 1.35, 3.0, 760)),
         ("Từ trên xuống", (-9.0, 62.0, 89.9, 760))]


def mix(a, b, t):
    return int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t), int(a[2] + (b[2] - a[2]) * t)


def scale(c, k):
    return min(255, int(c[0] * k)), min(255, int(c[1] * k)), min(255, int(c[2] * k))


@lru_cache(maxsize=256)
def glow(radius, color):
    """Quầng sáng tròn, vẽ bằng phép cộng màu."""
    surf = pygame.Surface((radius * 2, radius * 2))
    for r in range(radius, 0, -max(1, radius // 14)):
        k = (1 - r / radius) ** 2
        pygame.draw.circle(surf, scale(color, k), (radius, radius), r)
    return surf


class Camera:
    def __init__(self, size):
        self.w, self.h = size
        self.view = 0
        self.params = np.array(VIEWS[0][1], float)
        self.yaw = None

    def follow(self, world, dt):
        ego = world.ego
        self.params += (np.array(VIEWS[self.view][1]) - self.params) * min(1.0, 5 * dt)
        back, height, pitch, self.f = self.params
        x, y, h = world.road.pose(ego.s, ego.d)
        look = world.road.pose(ego.s + 12)[2]
        yaw = 0.5 * h + 0.5 * look + 0.35 * ego.psi
        self.yaw = yaw if self.yaw is None else self.yaw + (yaw - self.yaw) * min(1.0, 8 * dt)
        self.pitch = math.radians(pitch)
        sy, cy, sp, cp = math.sin(self.yaw), math.cos(self.yaw), math.sin(self.pitch), math.cos(self.pitch)
        self.pos = np.array([x - sy * back, y - cy * back, height])
        self.axes = np.array([[cy, -sy, 0], [sy * sp, cy * sp, cp], [sy * cp, cy * cp, -sp]])
        self.px, self.py, self.pz = map(float, self.pos)
        self.rows = self.axes.tolist()
        self.horizon = self.h * 0.5 - self.f * math.tan(min(self.pitch, 1.5))

    @property
    def top_down(self):
        return self.pitch > 1.0

    def space(self, points):
        """Tọa độ camera: phải, lên, sâu."""
        return (np.asarray(points, float) - self.pos) @ self.axes.T

    def screen(self, cam):
        z = np.maximum(cam[..., 2], 0.05)
        out = np.empty(z.shape + (2,))
        out[..., 0] = self.w / 2 + self.f * cam[..., 0] / z
        out[..., 1] = self.h / 2 - self.f * cam[..., 1] / z
        return out

    def point(self, x, y, z):
        """Một điểm: ((phải, lên, sâu), (px, py)), không qua numpy cho nhanh."""
        dx, dy, dz = x - self.px, y - self.py, z - self.pz
        (a, b, _), (c, d, e), (g, h, i) = self.rows
        right, up, depth = a * dx + b * dy, c * dx + d * dy + e * dz, g * dx + h * dy + i * dz
        near = max(depth, 0.05)
        return (right, up, depth), (self.w / 2 + self.f * right / near, self.h / 2 - self.f * up / near)


class Grid:
    """Lưới điểm đã chiếu sẵn cả lô: tọa độ camera, tọa độ màn hình và độ sâu."""

    def __init__(self, cam, points):
        self.cam = cam.space(points)
        self.xy = np.clip(cam.screen(self.cam), -20000, 20000).tolist()
        self.z = self.cam[..., 2].tolist()


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.w, self.h = screen.get_size()
        self.cam = Camera((self.w, self.h))
        self.overlay = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self.theme_name = "day"
        self.rain = False
        self._skies = {}
        self.boxes = {}  # vật -> khung bao trên màn hình, HUD dùng để đánh dấu
        rng = random.Random(4)
        self.stars = [(rng.random(), rng.random(), rng.choice((1, 1, 2))) for _ in range(140)]
        self.drops = [[rng.random() * self.w, rng.random() * self.h, rng.uniform(0.7, 1.3)] for _ in range(260)]
        self.fonts = {}
        self.shades, self.shades_for = {}, None  # màu đã tính theo khoảng cách
        self.cache, self.world = {}, None  # vật trang trí đã tính sẵn tọa độ

    # ---------- khung chính ----------
    def draw(self, world, adas, dt):
        if world is not self.world:  # ván mới: đường khác nên cảnh ven đường phải tính lại
            self.world = world
            self.cache.clear()
        self.theme = THEMES[self.theme_name]
        self.night, self.light = self.theme["night"], self.theme["light"] * (0.8 if self.rain else 1.0)
        self.fog = mix(self.theme["fog"], (112, 124, 138), 0.55) if self.rain else self.theme["fog"]
        if self.rain and self.night == 1:
            self.fog = (30, 36, 52)
        if self.shades_for != (self.theme_name, self.rain) or len(self.shades) > 60000:
            self.shades, self.shades_for = {}, (self.theme_name, self.rain)
        self.blink = int(world.time * 2.8) % 2 == 0
        self.cam.follow(world, dt)
        self.boxes = {}
        self._sky()
        self._ground(world)
        self._assist_overlay(world, adas)
        self._scenery(world)
        self._vehicles(world, adas)
        if self.rain:
            self._rain(world.ego.v, dt)

    def shade(self, color, depth, lit=1.0):
        depth = 0 if depth < 12 or self.cam.top_down else int(depth) // 3 * 3
        key = (color, depth, int(lit * 50))
        out = self.shades.get(key)
        if out is None:
            out = scale(color, self.light * lit)
            if depth:
                out = mix(out, self.fog, 1 - math.exp(-(depth / (120 if self.rain else 190)) ** 2))
            self.shades[key] = out
        return out

    def _sky(self):
        if self.cam.top_down:
            self.screen.fill(self.shade(self.theme["grass"][0], 0))
            return
        key = (self.theme_name, self.rain)
        if key not in self._skies:
            top, low = self.theme["sky"]
            if self.rain:
                top, low = mix(top, (84, 94, 108), 0.7), self.fog
            strip = pygame.Surface((1, 64))
            for i in range(64):
                strip.set_at((0, i), mix(top, low, (i / 63) ** 1.3))
            self._skies[key] = pygame.transform.smoothscale(strip, (self.w, self.h)).convert()
        horizon = int(self.cam.horizon)
        self.screen.fill(self.fog)
        self.screen.blit(self._skies[key], (0, horizon - self.h))
        turn = self.cam.yaw * self.cam.f
        if self.theme_name == "night" and not self.rain:
            for u, v, r in self.stars:
                x = (u * 3000 - turn * 0.9) % 3000
                if x < self.w:
                    pygame.draw.circle(self.screen, (190, 200, 225), (x, v * (horizon - 40)), r)
        if not self.rain:
            x = (self.w * 0.72 - turn * 0.9 + 1500) % 3000 - 1500
            y = horizon - (70 if self.theme_name == "sunset" else 190)
            size = {"day": 150, "sunset": 230, "night": 90}[self.theme_name]
            halo = glow(size, scale(self.theme["sun"], 0.55))
            self.screen.blit(halo, (x - size, y - size), special_flags=pygame.BLEND_RGB_ADD)
            pygame.draw.circle(self.screen, self.theme["sun"], (x, y), 30 if self.theme_name != "night" else 22)
        for layer, (amp, speed, tone) in enumerate(((46, 0.55, 0.35), (28, 0.8, 0.0))):
            color = mix(self.theme["hill"], self.fog, tone + (0.4 if self.rain else 0))
            pts = [(0, horizon + 2)]
            for x in range(0, self.w + 21, 20):
                p = (x + turn * speed) / (210 + 90 * layer)
                pts.append((x, horizon - amp * (0.55 + 0.3 * math.sin(p + layer * 2) + 0.15 * math.sin(2.7 * p))))
            pygame.draw.polygon(self.screen, color, pts + [(self.w, horizon + 2)])

    # ---------- mặt đường ----------
    def _grid(self, world, s, offsets, z=0.0):
        """Lưới [len(s), len(offsets)]; mỗi offset là một số hoặc một mảng dài bằng s."""
        x, y, h = world.road.pose(s)
        cos, sin = np.cos(h), np.sin(h)
        pts = np.empty((len(s), len(offsets), 3))
        for k, d in enumerate(offsets):
            pts[:, k, 0], pts[:, k, 1] = x + cos * d, y - sin * d
        pts[..., 2] = z
        return Grid(self.cam, pts)

    def _quad(self, g, i, a, b, color, target=None, smooth=False):
        """Ô giữa hàng i và i+1, cột a và b của lưới."""
        z, xy = g.z, g.xy
        if min(z[i][a], z[i][b], z[i + 1][a], z[i + 1][b]) < NEAR:
            self._poly(np.array([g.cam[i, a], g.cam[i, b], g.cam[i + 1, b], g.cam[i + 1, a]]), color, target)
            return
        pts = (xy[i][a], xy[i][b], xy[i + 1][b], xy[i + 1][a])
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if max(xs) < 0 or min(xs) > self.w or max(ys) < 0 or min(ys) > self.h:
            return
        pygame.draw.polygon(target or self.screen, color, pts)
        if smooth and max(xs) < 4000 and min(xs) > -4000 and max(ys) < 4000:
            gfxdraw.aapolygon(self.screen, pts, color)

    def _poly(self, cam_points, color, target=None, smooth=False):
        """Vẽ đa giác, cắt phần nằm sau camera."""
        pts = cam_points
        if pts[:, 2].min() < NEAR:
            if pts[:, 2].max() < NEAR:
                return
            out = []
            for a, b in zip(pts, np.roll(pts, -1, 0)):
                if a[2] >= NEAR:
                    out.append(a)
                if (a[2] >= NEAR) != (b[2] >= NEAR):
                    out.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
            pts = np.array(out)
        xy = np.clip(self.cam.screen(pts), -20000, 20000)
        lo, hi = xy.min(0), xy.max(0)
        if hi[0] < 0 or lo[0] > self.w or hi[1] < 0 or lo[1] > self.h:
            return
        target = target or self.screen
        xy = xy.tolist()
        pygame.draw.polygon(target, color, xy)
        if smooth and max(map(abs, (*lo, *hi))) < 8000:
            gfxdraw.aapolygon(target, xy, color)

    def _range(self, world):
        s, back = world.ego.s, 60 if self.cam.top_down else max(10, self.cam.params[0] + 2)
        return s - back, s + (110 if self.cam.top_down else FAR)

    def _ground(self, world):
        lo, hi = self._range(world)
        near_end = math.ceil((world.ego.s + 100) / 15) * 15  # càng xa chia đoạn càng thưa
        s = np.concatenate([np.arange(math.floor(lo / 5) * 5, near_end, 5.0), np.arange(near_end, hi + 15, 15.0)])
        e = EDGE - .15
        marks = [x + w for x in (-e, e, OPP_IN - .15, OPP_OUT + .15) for w in (-.08, .08)]
        grid = self._grid(world, s, [-260, OPP_OUT - SHOULDER, OPP_OUT, OPP_IN, -EDGE, EDGE, EDGE + SHOULDER, 260, *marks])
        road, grass = self.theme["road"], self.theme["grass"]
        if self.rain:
            road = scale(road, 0.72)
        shoulder, soil = scale(road, 1.13), (118, 150, 88)
        yellow, white = (246, 196, 60), (240, 240, 240)
        for i in range(len(s) - 2, -1, -1):
            fade = max(grid.z[i][4], 0)
            g = self.shade(grass[int(s[i] // 15) % 2], fade)
            r, sh = self.shade(road, fade), self.shade(shoulder, fade)
            for a, color in enumerate((g, sh, r, self.shade(soil, fade), r, sh, g)):
                self._quad(grid, i, a, a + 1, color)
            if fade < 220:
                for a, color in ((8, yellow), (10, white), (12, yellow), (14, white)):
                    self._quad(grid, i, a, a + 1, self.shade(color, fade, 1.1), smooth=fade < 60)
        # Vạch đứt giữa các làn: 3 m vạch, 6 m hở.
        first = np.arange(math.floor(lo / 9), math.ceil(min(hi, lo + 170) / 9) + 1) * 9.0
        mids = [x + i * LANE_W for x in (-EDGE, OPP_OUT) for i in range(1, LANES)]
        dash = self._grid(world, np.stack([first, first + 3], 1).ravel(), [m + w for m in mids for w in (-.08, .08)])
        for i in range(0, 2 * len(first), 2):
            color = self.shade(white, max(dash.z[i][0], 0), 1.1)
            for a in range(0, 2 * len(mids), 2):
                self._quad(dash, i, a, a + 1, color, smooth=dash.z[i][0] < 60)
        for sign in world.signs:  # gờ giảm tốc sơn ngang đường tại biển báo
            if lo < sign.s < hi:
                bars = self._grid(world, sign.s + np.array([0, .45, 1.4, 1.85, 2.8, 3.25]), (-EDGE + .4, EDGE - .4))
                for i in (0, 2, 4):
                    self._quad(bars, i, 0, 1, self.shade((236, 206, 92), max(bars.z[i][0], 0)))

    def _ribbon(self, world, s, left, right, color):
        grid = self._grid(world, s, (left, right), 0.02)
        for i in range(len(s) - 1):
            self._quad(grid, i, 0, 1, color(i / len(s)), self.overlay)

    def _assist_overlay(self, world, adas):
        """Đường đi dự kiến, vạch làn hệ thống đang bám, điểm mù và đèn pha."""
        self.overlay.fill((0, 0, 0, 0))
        ego = world.ego
        front = ego.s + ego.length / 2
        if self.night:
            far = ((90, 9.0, 14), (65, 7.0, 16)) if adas.high_beam else ()
            for reach, half, alpha in (*far, (46, 6.5, 16), (34, 4.6, 20), (22, 3.0, 26)):
                s = front + np.linspace(0, reach, 7)
                spread = np.linspace(0.8, half, 7)
                self._ribbon(world, s, ego.d - spread, ego.d + spread, lambda t: (255, 244, 200, int(alpha * self.night)))
        lane_mid = -EDGE + LANE_W * (ego.lane + 0.5)
        if adas.lka:
            span = 18 + 1.6 * ego.v
            if adas.gap is not None:
                span = min(span, max(adas.gap - 1, 3))
            s = front + np.linspace(0.5, span, 18)
            goal = adas.change[1] if adas.change else lane_mid
            t = np.clip((s - front) / max(12.0, 2.6 * ego.v), 0, 1)
            path = ego.d + (goal - ego.d) * t * t * (3 - 2 * t)
            tone = (255, 70, 60) if adas.level == 2 else (255, 180, 40) if adas.level == 1 else (40, 210, 255)
            self._ribbon(world, s, path - 0.85, path + 0.85, lambda u: (*tone, int(120 * (1 - u) + 12)))
        s = ego.s + np.linspace(-2, 45, 16)
        for side, sign in (("left", -1), ("right", 1)):
            d = lane_mid + sign * LANE_W / 2
            if adas.departing == side:
                self._ribbon(world, s, d - .22, d + .22, lambda u: (255, 40, 40, 235 if self.blink else 110))
            elif adas.lka:
                self._ribbon(world, s, d - .1, d + .1, lambda u: (60, 220, 255, int(200 * (1 - u))))
            if adas.blind[side] and abs(lane_mid + sign * LANE_W) < EDGE:
                zone = ego.s + np.linspace(-9, 3, 5)
                alpha = 130 if adas.signal == side else 45
                self._ribbon(world, zone, lane_mid + sign * LANE_W - 1.5, lane_mid + sign * LANE_W + 1.5,
                             lambda u: (255, 80, 50, alpha))
        self.screen.blit(self.overlay, (0, 0))

    # ---------- cảnh hai bên ----------
    def _slots(self, world, spacing, seed, make, reach=FAR):
        """Vật trang trí cố định dọc đường, xa vẽ trước. Mỗi chỉ số chỉ tính một lần rồi nhớ lại."""
        lo, hi = self._range(world)
        if len(self.cache) > 1500:
            self.cache.clear()
        for i in range(math.floor(min(hi, world.ego.s + reach) / spacing), math.ceil(lo / spacing) - 1, -1):
            if (seed, i) not in self.cache:
                self.cache[seed, i] = make(world, i * spacing, random.Random(i * 7919 + seed))
            yield from self.cache[seed, i]

    def _point(self, world, s, d, z=0.0):
        x, y, _ = world.road.pose(float(s), float(d))
        return self.cam.point(x, y, z)

    def _scenery(self, world):
        for item in self._slots(world, 34, 11, self._make_buildings):
            self._building(item)
        for item in self._slots(world, 13, 23, self._make_trees, 200):
            self._tree(item)
        self._rail(world, OPP_OUT - SHOULDER)
        for b in sorted(world.oncoming, key=lambda b: -b.s):
            self._body(world, b, facing=-1)
        self._rail(world, -EDGE - MEDIAN / 2, solid=True)
        for item in self._slots(world, 42, 5, self._make_lamps, 230):
            self._lamp(item)
        self._rail(world, EDGE + SHOULDER + 0.2)

    @staticmethod
    def _make_trees(world, s, rng):
        out = []
        for side in (-1, 1):
            if rng.random() < 0.8:
                d = OPP_OUT - rng.uniform(5, 18) if side < 0 else EDGE + rng.uniform(6, 20)
                x, y, _ = world.road.pose(float(s + rng.uniform(-4, 4)), d)
                tone = rng.choice(((62, 128, 62), (78, 142, 60), (52, 112, 70), (96, 146, 62)))
                out.append((x, y, rng.uniform(4, 7.5), rng.uniform(1.7, 2.7), tone))
        return out

    @staticmethod
    def _make_lamps(world, s, rng):
        if not world.road.lit(s):
            return []
        return [[(*world.road.pose(float(s), -EDGE - MEDIAN / 2 + dx)[:2], z)
                 for dx, z in ((0, 0), (0, 8), (2.6, 8.5), (-2.6, 8.5))]]

    def _rail(self, world, d, solid=False):
        lo, hi = self._range(world)
        s = np.arange(math.floor(lo / 6), math.ceil(min(hi, lo + 170) / 6) + 1) * 6.0
        x, y, h = world.road.pose(s, d)
        pts = np.empty((len(s), 3, 3))
        for k, z in enumerate((0.0, 0.0 if solid else 0.45, 0.8)):
            pts[:, k, 0], pts[:, k, 1], pts[:, k, 2] = x, y, z
        grid = Grid(self.cam, pts)
        color = (188, 190, 192) if solid else (176, 184, 192)
        for i in range(len(s) - 2, -1, -1):
            depth = grid.z[i][0]
            if not solid and NEAR < depth < 90:
                pygame.draw.line(self.screen, self.shade((110, 116, 122), depth), grid.xy[i][0], grid.xy[i][2],
                                 max(1, int(0.12 * self.cam.f / depth)))
            self._quad(grid, i, 1, 2, self.shade(color, max(depth, 0), 0.92 if int(s[i] // 6) % 2 else 1.0))

    @staticmethod
    def _make_buildings(world, s, rng):
        out = []
        for side in (-1, 1):
            if rng.random() > 0.62:
                continue
            w, l, h = rng.uniform(10, 18), rng.uniform(12, 24), rng.choice((5, 7, 9, 13, 18, 26))
            d = EDGE + 30 + w / 2 + rng.uniform(0, 14) if side > 0 else OPP_OUT - 26 - w / 2 - rng.uniform(0, 14)
            color = rng.choice(((222, 196, 160), (196, 206, 214), (226, 174, 140), (170, 190, 200), (236, 226, 200), (190, 170, 160)))
            x, y, yaw = world.road.pose(float(s), d)
            right, fwd = np.array([math.cos(yaw), -math.sin(yaw), 0]), np.array([math.sin(yaw), math.cos(yaw), 0])
            c = lambda a, b, z: np.array([x, y, z]) + right * a + fwd * b
            near_x = -side * w / 2
            walls = [([c(near_x, -l / 2, 0), c(near_x, l / 2, 0), c(near_x, l / 2, h), c(near_x, -l / 2, h)], 0.94, l),
                     ([c(-w / 2, -l / 2, 0), c(w / 2, -l / 2, 0), c(w / 2, -l / 2, h), c(-w / 2, -l / 2, h)], 0.76, w)]
            quads, info = [], []  # đa giác 0, 1 là tường, 2 là mái, còn lại là cửa sổ
            for corners, lit, _ in walls:
                quads.append(corners)
                info.append((color, lit, False))
            quads.append([c(-w / 2, -l / 2, h), c(w / 2, -l / 2, h), c(w / 2, l / 2, h), c(-w / 2, l / 2, h)])
            info.append((color, 1.05, False))
            for (a, b, _, e), _, span in walls:
                cols, rows = int(span // 3.4), int(h // 3.2)
                for row in range(rows):
                    z0, z1 = (row + 0.32) / rows, (row + 0.74) / rows
                    for col in range(cols):
                        u0, u1 = (col + 0.22) / cols, (col + 0.78) / cols
                        quads.append([a + (b - a) * u + (e - a) * v for u, v in ((u0, z0), (u1, z0), (u1, z1), (u0, z1))])
                        info.append(((74, 98, 120), 1.0, rng.random() < 0.55))
            out.append((np.array(quads), info, (x, y)))
        return out

    def _building(self, item):
        quads, info, (x, y) = item
        (right, _, depth), _ = self.cam.point(x, y, 0.0)
        if depth < 2 or abs(right) > depth * 0.85 + 30:
            return
        far = depth > 115 or self.cam.top_down
        g = Grid(self.cam, quads[:3] if far else quads)
        for pts, z, (color, lit, lamp) in zip(g.xy, g.z, info):
            if min(z) < NEAR:
                continue
            if lamp and self.night:
                color, lit = mix(color, (255, 214, 130), self.night), 1 / self.light
            pygame.draw.polygon(self.screen, self.shade(color, depth, lit), pts)

    def _tree(self, item):
        x, y, height, spread, tone = item
        (right, _, depth), at = self.cam.point(x, y, 0.0)
        if depth < 3 or abs(right) > depth * 0.85 + 5:
            return
        crown, top = self.cam.point(x, y, height - spread * 0.8)
        if crown[2] < 3:
            return
        k = self.cam.f / crown[2]
        r = spread * k
        pygame.draw.line(self.screen, self.shade((104, 78, 56), depth), at, top, max(1, int(0.32 * k)))
        blobs = ((0.0, 0.25, 1.0, 0.72), (-0.45, 0.0, 0.78, 0.88), (0.42, -0.08, 0.76, 0.95), (-0.05, -0.45, 0.74, 1.12))
        for dx, dy, size, lit in blobs:
            pygame.draw.circle(self.screen, self.shade(tone, crown[2], lit), (top[0] + dx * r, top[1] + dy * r), max(1, size * r))

    def _lamp(self, item):
        points = [self.cam.point(*p) for p in item]
        if min(p[0][2] for p in points) < NEAR:
            return
        depth = points[0][0][2]
        color, width = self.shade((128, 134, 142), depth), max(1, int(0.14 * self.cam.f / depth))
        pygame.draw.line(self.screen, color, points[0][1], points[1][1], width)
        for cam, at in points[2:]:
            pygame.draw.line(self.screen, color, points[1][1], at, max(1, width * 2 // 3))
            if self.night:
                self._glow(at, 2.4 * self.cam.f / cam[2], (255, 206, 130), 0.75 * self.night)
                pygame.draw.circle(self.screen, (255, 240, 200), at, max(1, 0.16 * self.cam.f / cam[2]))

    def _glow(self, at, radius, color, power):
        radius = int(min(max(radius, 3), 160))
        radius -= radius % 4 if radius > 12 else 0
        if -radius < at[0] < self.w + radius and -radius < at[1] < self.h + radius:
            self.screen.blit(glow(radius, scale(color, round(power, 1))), (at[0] - radius, at[1] - radius),
                             special_flags=pygame.BLEND_RGB_ADD)

    # ---------- xe cộ ----------
    def _vehicles(self, world, adas):
        items = [(b.s, "body", b) for b in world.traffic] + [(g.s, "sign", g) for g in world.signs]
        if self.cam.params[0] > 2 or self.cam.top_down:  # góc camera hành trình thì không thấy xe mình
            items.append((world.ego.s, "body", world.ego))
        lo, hi = self._range(world)
        for s, kind, item in sorted(items, key=lambda i: -i[0]):
            if lo - 6 < s < hi:
                self._body(world, item) if kind == "body" else self._sign(world, item)

    def _sign(self, world, sign):
        d = EDGE + SHOULDER + 1.3
        foot, at = self._point(world, sign.s, d)
        head, top = self._point(world, sign.s, d, 3.0)
        if min(foot[2], head[2]) < 1:
            return
        k = self.cam.f / head[2]
        pygame.draw.line(self.screen, self.shade((150, 154, 160), foot[2]), at, top, max(1, int(0.12 * k)))
        r = 0.75 * k
        if r < 2 or r > 500:
            return
        lit = max(self.light, 0.85)  # biển phản quang
        pygame.draw.circle(self.screen, mix(scale((214, 32, 38), lit), self.fog, min(foot[2] / 500, .5)), top, r)
        pygame.draw.circle(self.screen, scale((250, 250, 250), lit), top, r * 0.76)
        if r > 5:
            size = int(r * 1.05)
            font = self.fonts.setdefault(size, pygame.font.SysFont("arial", size, bold=True))
            text = font.render(str(sign.limit), True, (24, 24, 28))
            self.screen.blit(text, text.get_rect(center=top))
        self.boxes[id(sign)] = pygame.Rect(top[0] - r, top[1] - r, 2 * r, 2 * r)

    def _body(self, world, b, facing=1):
        x, y, yaw = world.road.pose(float(b.s), float(b.d))
        if b.kind == "person":
            yaw += -math.pi / 2 if b.vd < 0 else math.pi / 2
        elif facing < 0:
            yaw += math.pi
        else:
            yaw += getattr(b, "psi", 0.0) or (math.atan2(b.vd, max(b.v, 3)) if b.vd else 0.0)
        cy, sy = math.cos(yaw), math.sin(yaw)
        turn = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])  # hàng: trục phải, trục tới, trục lên
        base = np.array([x, y, 0.0])
        (right, _, depth), _ = self.cam.point(x, y, 0.0)
        if depth < -8 or depth > 230 or abs(right) > abs(depth) * 0.85 + 9:
            return
        mesh = MESHES[b.kind]
        w, l = b.width / 2, b.length / 2
        if b.kind != "barrier":  # bóng đổ
            quad = np.array([(-w - .15, -l - .1, 0), (w + .35, -l - .1, 0), (w + .35, l + .1, 0), (-w - .15, l + .1, 0)])
            self._poly(self.cam.space(base + quad @ turn), self.shade(scale(self.theme["road"], 0.58), depth))
        verts = self.cam.space(base + mesh.verts @ turn)
        if verts[:, 2].min() < NEAR:
            return
        xy = self.cam.screen(verts)
        eye = turn @ (self.cam.pos - base)
        visible = (((eye - mesh.centers) * mesh.normals).sum(1) > 0).tolist()
        sun = turn @ np.array([-0.45, -0.5, 0.74])
        lit = 0.7 + 0.36 * np.maximum(mesh.normals @ sun, 0) + 0.1 * mesh.normals[:, 2]
        lit = lit.tolist()
        colors = self._palette(b)
        flat, smooth = depth > 90, depth < 30
        points = xy.tolist()
        far_first = sorted(range(len(mesh.parts)), key=lambda g: (mesh.parts[g][0], -abs(eye[1] - mesh.parts[g][1])))
        for g in far_first:
            for i in mesh.by_group[g]:
                if not visible[i]:
                    continue
                role = mesh.roles[i]
                if flat and role in ("rim", "plate", "cargo2", "tire", "dark"):
                    continue
                color, emits = colors[role]
                color = color if emits else self.shade(color, depth, lit[i])
                pts = [points[j] for j in mesh.faces[i]]
                pygame.draw.polygon(self.screen, color, pts)
                if smooth:
                    gfxdraw.aapolygon(self.screen, pts, color)
        lo, hi = xy.min(0), xy.max(0)
        self.boxes[id(b)] = pygame.Rect(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
        self._light_glow(b, base, turn, depth, eye)

    def _palette(self, b):
        hazard = b.stalled and self.blink
        out = {role: (color, False) for role, color in BASE.items()}
        out["body"] = out["shirt"] = (b.color, False)
        night = self.night > 0
        out["tail"] = ((255, 46, 40), True) if b.braking else ((190, 26, 30), True) if night else ((150, 28, 32), False)
        out["head"] = ((255, 250, 226), True) if night else ((226, 232, 236), False)
        for side in ("left", "right"):
            on = hazard or (b.signal == side and self.blink)
            out[f"blink_{side}"] = ((255, 176, 30), True) if on else ((170, 104, 44), False)
        out["beacon"] = ((255, 176, 30), True) if self.blink else ((190, 120, 40), False)
        return out

    def _light_glow(self, b, base, turn, depth, eye):
        if depth > 170 or b.kind == "person":
            return
        k, w, l = self.cam.f / depth, b.width / 2 * 0.82, b.length / 2
        z = 0.65 if b.kind != "bus" else 0.95
        spots = []
        if b.kind == "barrier":
            if self.blink:
                spots = [((dx, 0, 1.16), 0.8, (255, 160, 40), 0.7) for dx in (-1.1, 0, 1.1)]
        else:
            sides = (0,) if b.kind == "moto" else (-w, w)
            if eye[1] < 0 and (b.braking or self.night):
                spots += [((dx, -l, z), 1.0 if b.braking else 0.6, (255, 40, 34), 0.7 if b.braking else 0.4) for dx in sides]
            if eye[1] > 0 and self.night:
                spots += [((dx, l, z), 1.5, (255, 240, 200), 0.8) for dx in sides]
            if self.blink:
                for side, sign in (("left", -1), ("right", 1)):
                    if b.stalled or b.signal == side:
                        spots.append(((sign * b.width / 2, -l if eye[1] < 0 else l, z), 0.75, (255, 150, 20), 0.75))
        for local, size, color, power in spots:
            cam, at = self.cam.point(*(base + np.array(local) @ turn).tolist())
            if cam[2] > NEAR:
                self._glow(at, size * k, color, power)

    def _rain(self, speed, dt):
        cx, cy = self.w / 2, self.h * 0.35
        for drop in self.drops:
            drop[1] += 900 * drop[2] * dt
            if drop[1] > self.h:
                drop[0], drop[1] = random.random() * self.w, -20
            lean = (drop[0] - cx) / cx * speed * 0.5
            pygame.draw.line(self.screen, mix(self.fog, (210, 222, 236), 0.45), drop[:2],
                             (drop[0] + lean, drop[1] + 13 * drop[2] + abs(drop[1] - cy) * 0.01), 1)
