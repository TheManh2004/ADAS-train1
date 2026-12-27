"""Bảng điều khiển: đồng hồ tốc độ, trạng thái ADAS, radar, nhật ký quyết định và đồ thị PID."""
import math
from collections import deque
from functools import lru_cache

import pygame
from pygame import gfxdraw

from .control import DANGER, SAFE
from .render import VIEWS, mix
from .world import EDGE, KMH, LANE_W, LANES

CYAN, GREEN, AMBER, RED = (56, 214, 255), (70, 224, 130), (255, 184, 46), (255, 72, 66)
WHITE, GREY, DIM = (244, 248, 252), (176, 188, 204), (112, 124, 142)
PANEL = (12, 18, 30, 212)
MODES = {1: "LÁI TAY", 2: "HỖ TRỢ LÁI", 3: "TỰ LÁI"}
HELP = [
    ("1 / 2 / 3", "Lái tay / Hỗ trợ lái / Tự lái"),
    ("↑ / ↓", "Ga, phanh (ACC bật: đổi tốc độ đặt)"),
    ("← / →", "Đánh lái"),
    ("Q / E", "Xi-nhan trái / phải (LKA bật: tự chuyển làn)"),
    ("Space", "Phanh gấp, tắt ACC"),
    ("C  L  T  B", "Bật tắt ACC, giữ làn, chuyển làn, AEB"),
    ("O  X  N", "Thêm vật cản, xe trước phanh, người qua đường"),
    ("V", "Đổi góc nhìn"),
    ("G", "Đèn pha thích ứng (ban đêm)"),
    ("F  R", "Ngày/hoàng hôn/đêm, mưa"),
    ("P  M", "Chụp ảnh, tắt tiếng"),
    ("Esc  Z", "Tạm dừng, màn hình chính"),
    ("H", "Ẩn hiện bảng này"),
]


@lru_cache(maxsize=16)
def font(size, bold=False):
    return pygame.font.SysFont("segoeui,dejavusans,arial", size, bold=bold)


@lru_cache(maxsize=600)
def label(text, size, color, bold=False):
    return font(size, bold).render(text, True, color)


class SimHud:
    def __init__(self, screen):
        self.screen = screen
        self.w, self.h = screen.get_size()
        self.layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self.show_help = True
        self.buttons = {}
        self.trace = deque(maxlen=300)   # (độ lệch thật, độ lệch mong muốn)
        self.toast, self.toast_time = "", 0.0
        self.menu = self.trial = None    # màn hình bắt đầu, kịch bản đang chạy

    def say(self, text):
        self.toast, self.toast_time = text, 2.5

    def button_at(self, pos):
        return next((name for name, rect in self.buttons.items() if rect.collidepoint(pos)), None)

    # ---------- công cụ vẽ ----------
    def text(self, text, x, y, size=16, color=WHITE, bold=False, anchor="topleft"):
        surf = label(text, size, color, bold)
        rect = surf.get_rect(**{anchor: (x, y)})
        self.layer.blit(surf, rect)
        return rect

    def panel(self, x, y, w, h, color=PANEL, border=(90, 120, 150, 90), radius=14):
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.layer, color, rect, border_radius=radius)
        if border:
            pygame.draw.rect(self.layer, border, rect, 1, border_radius=radius)
        return rect

    def ring(self, cx, cy, r0, r1, a0, a1, color):
        """Cung tròn dày; góc tính bằng độ, 0 là hướng lên, tăng theo chiều kim đồng hồ."""
        n = max(2, int(abs(a1 - a0) / 4))
        angles = [math.radians(a0 + (a1 - a0) * i / n) for i in range(n + 1)]
        pts = [(cx + r1 * math.sin(a), cy - r1 * math.cos(a)) for a in angles]
        pts += [(cx + r0 * math.sin(a), cy - r0 * math.cos(a)) for a in reversed(angles)]
        gfxdraw.filled_polygon(self.layer, pts, color)
        gfxdraw.aapolygon(self.layer, pts, color)

    def disc(self, x, y, r, color):
        gfxdraw.filled_circle(self.layer, int(x), int(y), int(r), color)
        gfxdraw.aacircle(self.layer, int(x), int(y), int(r), color)

    # ---------- khung chính ----------
    def draw(self, world, adas, renderer, dt, fps, paused, muted):
        from .menu import draw_trial
        self.layer.fill((0, 0, 0, 0))
        self.buttons.clear()
        if self.menu:
            self.menu.draw(self, renderer.theme_name, renderer.rain)
            self.screen.blit(self.layer, (0, 0))
            return
        self.blink = int(world.time * 2.8) % 2 == 0
        self.toast_time = max(0.0, self.toast_time - dt)
        if world.crash_time > 0 or adas.level == DANGER:
            for i in range(5):
                pygame.draw.rect(self.layer, (*RED, 130 - i * 24), (i * 5, i * 5, self.w - i * 10, self.h - i * 10), 5)
        self._markers(world, adas, renderer)
        self._cluster(world, adas)
        self._status(world, adas)
        self._beam(adas)
        self._radar(world, adas)
        self._plot(world, adas, paused)
        if not (self.trial and self.trial.done):
            self._alerts(world, adas)
        self._footer(world, renderer, fps, muted)
        if self.show_help:
            self._help()
        if self.trial:
            draw_trial(self, self.trial, world, adas)
        if paused:
            x, y = self.w / 2 - 230, self.h / 2 - 90
            self.panel(x, y, 460, 142, (12, 18, 30, 244))
            self.text("TẠM DỪNG", self.w / 2, y + 40, 28, WHITE, True, "center")
            self.row([("pause", "Tiếp tục (Esc)"), ("again", "Chạy lại (Enter)"), ("home", "Màn hình chính (Z)")], x + 18, y + 82, 424)
        self.screen.blit(self.layer, (0, 0))

    def _bracket(self, rect, color, width=3):
        rect = rect.inflate(12, 10).clip(self.screen.get_rect())
        n = max(8, min(rect.w, rect.h) // 4)
        for x, y, dx, dy in ((rect.left, rect.top, 1, 1), (rect.right, rect.top, -1, 1),
                             (rect.left, rect.bottom, 1, -1), (rect.right, rect.bottom, -1, -1)):
            pygame.draw.lines(self.layer, color, False, [(x + dx * n, y), (x, y), (x, y + dy * n)], width)
        return rect

    def _tag(self, rect, text, color):
        w = label(text, 15, WHITE, True).get_width() + 16
        x = min(max(rect.centerx - w / 2, 4), self.w - w - 4)
        y = max(rect.top - 28, 4)
        pygame.draw.rect(self.layer, (*color, 225), (x, y, w, 23), border_radius=6)
        self.text(text, x + w / 2, y + 11, 15, (10, 16, 26), True, "center")

    def _markers(self, world, adas, renderer):
        """Khung ngắm quanh vật mà ADAS đang để ý, giống khung bao của YOLO trong bản video."""
        boxes = renderer.boxes
        if adas.threat and adas.level > SAFE and id(adas.threat) in boxes:
            color = RED if adas.level == DANGER else AMBER
            self._tag(self._bracket(boxes[id(adas.threat)], color, 4), f"TTC {adas.ttc:.1f} s", color)
        elif adas.lead and adas.gap < 90 and id(adas.lead) in boxes:
            self._tag(self._bracket(boxes[id(adas.lead)], CYAN), f"{adas.gap:.0f} m · {adas.lead.v * KMH:.0f} km/h", CYAN)
        for sign in world.signs:
            if sign.read and sign.s > world.ego.s and id(sign) in boxes:
                self._tag(self._bracket(boxes[id(sign)], GREEN), f"Biển {sign.limit}", GREEN)

    def _cluster(self, world, adas):
        """Bảng đồng hồ: tốc độ bên trái, hình làn đường ở giữa, nút ADAS bên phải."""
        ego, left, top = world.ego, 300, self.h - 134
        self.panel(left, top, 680, 122, (10, 16, 28, 232), radius=20)
        cx, cy = left + 82, self.h - 78
        angle = lambda v: -130 + 260 * min(max(v, 0), 120) / 120
        speed = ego.v * KMH
        over = adas.limit is not None and speed > adas.limit + 3
        self.disc(cx, cy, 79, (10, 16, 28, 255))
        self.ring(cx, cy, 65, 73, -130, 130, (38, 50, 68, 255))
        if speed > 1:
            tone, full = (RED if over else CYAN), angle(speed)
            steps = max(1, int((full + 130) / 14))
            for i in range(steps):  # vệt sáng dần về phía kim
                a0, a1 = (-130 + (full + 130) * k / steps for k in (i, i + 1))
                self.ring(cx, cy, 65, 73, a0, a1, (*mix((24, 60, 84), tone, 0.35 + 0.65 * (i + 1) / steps), 255))
        for v in range(0, 121, 20):
            a = math.radians(angle(v))
            pygame.draw.aaline(self.layer, GREY, (cx + 58 * math.sin(a), cy - 58 * math.cos(a)),
                               (cx + 62 * math.sin(a), cy - 62 * math.cos(a)))
        if adas.limit:
            self.ring(cx, cy, 61, 77, angle(adas.limit) - 1.8, angle(adas.limit) + 1.8, (*RED, 255))
        if adas.acc:
            self.ring(cx, cy, 61, 77, angle(adas.set_speed) - 1.8, angle(adas.set_speed) + 1.8, (*GREEN, 255))
        self.text(f"{speed:.0f}", cx, cy - 8, 46, RED if over else WHITE, True, "center")
        self.text("km/h", cx, cy + 24, 13, GREY, anchor="center")
        self.text(f"Đặt {adas.set_speed:.0f}" if adas.acc else "ACC tắt", cx, cy + 45, 14, GREEN if adas.acc else DIM, True, "center")

        x, y = left + 196, top + 48  # biển giới hạn hiện hành
        r = 28 + (4 if adas.sign_flash and self.blink else 0)
        if adas.limit:
            self.disc(x, y, r, (*RED, 255))
            self.disc(x, y, r - 6, (*WHITE, 255))
            self.text(str(adas.limit), x, y, 23, (18, 22, 30), True, "center")
        else:
            self.disc(x, y, r, (40, 52, 70, 255))
            self.text("--", x, y, 20, GREY, True, "center")
        self.text("Giới hạn", x, top + 96, 12, GREY, anchor="center")

        self._lane_view(world, adas, pygame.Rect(left + 246, top + 8, 196, 106))
        for side, sign in (("left", -1), ("right", 1)):
            x, y = left + 344 + sign * 82, top + 26
            on = ego.signal == side
            color = GREEN if on and self.blink else (66, 80, 100)
            pts = [(x + sign * 14, y), (x, y - 12), (x, y - 5), (x - sign * 11, y - 5), (x - sign * 11, y + 5), (x, y + 5), (x, y + 12)]
            pygame.draw.polygon(self.layer, color, pts)
            self.buttons[side] = pygame.Rect(x - 20, y - 18, 40, 36)
        self._pedals(ego, left + 478, top)

        tiles = [("acc", "ACC", "Tự ga"), ("lka", "LKA", "Giữ làn"), ("auto", "AUTO", "Tự vượt"), ("aeb", "AEB", "Tự phanh")]
        for i, (name, title, hint) in enumerate(tiles):
            rect = pygame.Rect(left + 514 + (i % 2) * 78, top + 10 + (i // 2) * 53, 72, 48)
            on = getattr(adas, name)
            color = RED if name == "aeb" and adas.aeb_active else GREEN if on else DIM
            pygame.draw.rect(self.layer, mix((16, 24, 38), color, 0.28 if on else 0.06), rect, border_radius=10)
            pygame.draw.rect(self.layer, mix((16, 24, 38), color, 0.9 if on else 0.4), rect, 2 if on else 1, border_radius=10)
            self.text(title, rect.centerx, rect.y + 17, 15, WHITE if on else GREY, True, "center")
            self.text(hint, rect.centerx, rect.y + 35, 11, WHITE if on else GREY, anchor="center")
            self.buttons[name] = rect

    def _lane_view(self, world, adas, box):
        """Xe mình trong làn, xe xung quanh và các vạch khoảng cách tới xe trước."""
        ego, layer = world.ego, self.layer
        shrink = lambda z: 15 / (z + 15)
        at = lambda d, z: (box.centerx + (d - ego.d) * 17 * shrink(z), box.y + 8 + (box.h - 20) * shrink(z))
        layer.set_clip(box)
        pygame.draw.polygon(layer, (24, 33, 48), [at(-EDGE, 0), at(-EDGE, 90), at(EDGE, 90), at(EDGE, 0)])
        for i in range(LANES + 1):
            d = -EDGE + i * LANE_W
            mine = i in (ego.lane, ego.lane + 1)
            side = "left" if i == ego.lane else "right"
            color = (RED if mine and adas.departing == side else AMBER if mine and adas.blind[side]
                     else CYAN if mine and adas.lka else (92, 108, 130))
            pygame.draw.line(layer, color, at(d, 0), at(d, 90), 3 if mine else 1)
        others = [b for b in world.traffic if -4 < b.s - ego.s < 90]
        for b in sorted(others, key=lambda b: -b.s):
            z = max(b.s - ego.s - (b.length + ego.length) / 2, 0)
            (x, y), k = at(b.d, z), shrink(z)
            w, h = max(b.width * 15 * k, 4), max(b.height * 13 * k, 4)
            color = RED if b is adas.threat and adas.level else CYAN if b is adas.lead else (150, 164, 184)
            pygame.draw.rect(layer, color, (x - w / 2, y - h, w, h), border_radius=max(1, int(4 * k)))
        if adas.acc:  # 1 đến 3 vạch theo số giây cách xe trước
            seconds = adas.gap / max(ego.v, 1) if adas.gap is not None else 9
            for i, z in enumerate((3.5, 8, 15)):
                lit = seconds > 0.5 + 0.6 * i
                pygame.draw.line(layer, GREEN if lit else (60, 74, 94), at(ego.d - 1.0, z), at(ego.d + 1.0, z), 3)
        x, y = at(ego.d, 0)
        pygame.draw.polygon(layer, GREEN, [(x - 14, y), (x - 11, y - 13), (x - 8, y - 20), (x + 8, y - 20), (x + 11, y - 13), (x + 14, y)])
        pygame.draw.polygon(layer, (16, 40, 34), [(x - 9, y - 12), (x - 7, y - 18), (x + 7, y - 18), (x + 9, y - 12)])
        layer.set_clip(None)

    def _pedals(self, ego, x, top):
        for dx, value, color, name in ((-12, max(ego.accel, 0) / 3, GREEN, "Ga"), (12, max(-ego.accel, 0) / 8.5, RED, "Phanh")):
            pygame.draw.rect(self.layer, (38, 50, 68), (x + dx - 6, top + 14, 12, 72), border_radius=4)
            h = int(72 * min(value, 1))
            if h > 1:
                pygame.draw.rect(self.layer, color, (x + dx - 6, top + 86 - h, 12, h), border_radius=4)
            self.text(name, x + dx * 1.25, top + 98, 11, GREY, anchor="center")

    def row(self, buttons, x, y, w, h=42):
        """Hàng nút bấm chia đều chiều ngang: [(tên, chữ)]."""
        each = (w - 10 * (len(buttons) - 1)) / len(buttons)
        for i, (name, title) in enumerate(buttons):
            rect = pygame.Rect(x + i * (each + 10), y, each, h)
            pygame.draw.rect(self.layer, (24, 62, 84, 255) if i == 0 else (28, 38, 56, 255), rect, border_radius=9)
            pygame.draw.rect(self.layer, CYAN if i == 0 else (84, 102, 128), rect, 1, border_radius=9)
            self.text(title, rect.centerx, rect.centery - 1, 14, WHITE, True, "center")
            self.buttons[name] = rect

    def _status(self, world, adas):
        self.panel(14, 14, 318, 226)
        color = {1: AMBER, 2: CYAN, 3: GREEN}[adas.mode]
        self.text(MODES[adas.mode], 28, 22, 21, color, True)
        for i in (1, 2, 3):
            rect = pygame.Rect(210 + i * 28, 24, 24, 24)
            on = adas.mode == i
            pygame.draw.rect(self.layer, (*color, 255) if on else (46, 58, 76, 255), rect, border_radius=6)
            self.text(str(i), rect.centerx, rect.centery, 14, (10, 16, 26) if on else GREY, True, "center")
            self.buttons[f"mode{i}"] = rect
        self.text(adas.reason, 28, 54, 15, WHITE)
        rows = [("Xe trước", f"{adas.gap:.0f} m" if adas.lead else "trống"),
                ("TTC", f"{adas.ttc:.1f} s" if adas.ttc < 10 else "an toàn"),
                ("Lệch tâm làn", f"{adas.offset * 100:+.0f} cm")]
        tone = (WHITE, (GREEN, AMBER, RED)[adas.level], RED if adas.departing else WHITE)
        for i, (name, value) in enumerate(rows):
            self.text(name, 28 + i * 100, 80, 12, GREY)
            self.text(value, 28 + i * 100, 95, 16, tone[i], True)
        pygame.draw.line(self.layer, (90, 120, 150, 90), (28, 124), (318, 124))
        entries = list(adas.log)[-5:]
        if not entries:
            self.text("Nhật ký quyết định sẽ hiện ở đây", 28, 132, 13, DIM)
        for i, (t, line) in enumerate(entries):
            latest = i == len(entries) - 1
            self.text(f"{int(t // 60)}:{int(t % 60):02d}", 28, 131 + i * 21, 13, CYAN if latest else DIM)
            self.text(line, 66, 131 + i * 21, 13, WHITE if latest else GREY)

    def _beam(self, adas):
        """Trạng thái đèn pha, chỉ hiện khi trời tối."""
        if not adas.dark:
            return
        rect = self.buttons["ahb"] = self.panel(14, 248, 318, 34, radius=10)
        color, x, y = CYAN if adas.high_beam else GREEN, 42, rect.centery
        pygame.draw.circle(self.layer, color, (x, y), 9, 2, draw_top_right=True, draw_bottom_right=True)
        pygame.draw.line(self.layer, color, (x, y - 9), (x, y + 8), 2)
        for i in (-6, -1, 4):  # tia ngang là chiếu xa, tia chúc xuống là chiếu gần
            pygame.draw.line(self.layer, color, (x - 4, y + i), (x - 14, y + i + (0 if adas.high_beam else 4)), 2)
        text = "Chiếu xa" + (f", che {adas.masked} xe" if adas.masked else "") if adas.high_beam else f"Chiếu gần: {adas.beam_reason}"
        self.text(text, 62, y - 10, 15, WHITE, True)
        self.text("AHB", rect.right - 12, y - 8, 12, GREEN if adas.ahb else DIM, True, "topright")

    def _radar(self, world, adas):
        x0, y0, w, h = self.w - 184, self.h - 334, 170, 320
        self.panel(x0, y0, w, h)
        self.text("RADAR", x0 + 14, y0 + 8, 12, GREY, True)
        cx, base, sx, sy = x0 + w / 2, y0 + h - 78, 11.0, 2.35
        clip = pygame.Rect(x0 + 4, y0 + 28, w - 8, h - 34)
        self.layer.set_clip(clip)
        ego = world.ego
        pygame.draw.rect(self.layer, (34, 42, 56, 255), (cx - EDGE * sx, clip.y, 2 * EDGE * sx, clip.h))
        for ring in (25, 50, 75):
            pygame.draw.arc(self.layer, (60, 84, 106), (cx - ring * sy, base - ring * sy, 2 * ring * sy, 2 * ring * sy), math.radians(50), math.radians(130), 1)
            self.text(f"{ring}", clip.right - 4, base - ring * sy, 10, GREY, anchor="midright")
        for i in range(LANES + 1):
            lx = cx + (-EDGE + i * LANE_W) * sx
            if i in (0, LANES):
                pygame.draw.line(self.layer, (190, 200, 210), (lx, clip.top), (lx, clip.bottom), 2)
            else:
                start = int(clip.top + (ego.s * sy) % 14) - 14
                for y in range(start, clip.bottom, 14):
                    pygame.draw.line(self.layer, (120, 134, 150), (lx, y), (lx, y + 6))
        if adas.change:
            gx = cx + adas.change[1] * sx
            pygame.draw.rect(self.layer, (56, 214, 255, 60), (gx - 16, base - 110, 32, 120), border_radius=8)
        for b in world.traffic:
            y = base - (b.s - ego.s) * sy
            if not clip.top - 20 < y < clip.bottom + 20:
                continue
            color = RED if b is adas.threat and adas.level else CYAN if b is adas.lead else AMBER if b.fixed or b.kind == "person" else (168, 180, 196)
            bw, bl = max(5, b.width * sx * 0.85), max(5, b.length * sy)
            pygame.draw.rect(self.layer, color, (cx + b.d * sx - bw / 2, y - bl / 2, bw, bl), border_radius=3)
        ex = cx + ego.d * sx
        pygame.draw.polygon(self.layer, GREEN, [(ex, base - 9), (ex - 8, base + 8), (ex, base + 4), (ex + 8, base + 8)])
        self.layer.set_clip(None)

    def _plot(self, world, adas, paused):
        """Độ lệch ngang theo thời gian: thấy được PID kéo xe về quỹ đạo thế nào."""
        x0, y0, w, h = 14, self.h - 144, 262, 130
        if not paused:
            self.trace.append((world.ego.d, adas.target_d if adas.lka else None))
        self.panel(x0, y0, w, h)
        self.text("VỊ TRÍ NGANG (PID)", x0 + 12, y0 + 7, 12, GREY, True)
        top, height = y0 + 28, h - 38
        at = lambda d: top + height * (d + EDGE) / (2 * EDGE)
        for i in range(LANES + 1):
            pygame.draw.line(self.layer, (70, 84, 104), (x0 + 12, at(-EDGE + i * LANE_W)), (x0 + w - 12, at(-EDGE + i * LANE_W)))
        step = (w - 24) / self.trace.maxlen
        goal = [(x0 + 12 + i * step, at(t)) for i, (_, t) in enumerate(self.trace) if t is not None]
        real = [(x0 + 12 + i * step, at(min(max(d, -EDGE), EDGE))) for i, (d, _) in enumerate(self.trace)]
        if len(goal) > 1:
            pygame.draw.aalines(self.layer, AMBER, False, goal)
        if len(real) > 1:
            pygame.draw.lines(self.layer, CYAN, False, real, 2)
        self.text("xe", x0 + w - 86, y0 + 7, 12, CYAN, True)
        self.text("quỹ đạo", x0 + w - 64, y0 + 7, 12, AMBER, True)

    def _alerts(self, world, adas):
        ego, items = world.ego, []
        if world.crash_time > 0:
            items.append((RED, "VA CHẠM! Đang đặt lại xe..."))
        elif adas.aeb_active:
            items.append((RED, "PHANH KHẨN CẤP TỰ ĐỘNG"))
        elif adas.level == DANGER:
            items.append((RED, "PHANH! NGUY CƠ VA CHẠM"))
        elif adas.level:
            items.append((AMBER, "Chú ý phía trước"))
        if adas.departing:
            items.append((RED, f"LỆCH LÀN {'TRÁI' if adas.departing == 'left' else 'PHẢI'}, chưa bật xi-nhan"))
        if world.scraping:
            items.append((RED, "QUỆT HỘ LAN"))
        if adas.blocked:
            items.append((AMBER, "Chưa chuyển làn được, làn bên có xe"))
        if adas.limit and ego.v * KMH > adas.limit + 3 and not adas.acc:
            items.append((AMBER, f"Quá tốc độ, giới hạn {adas.limit} km/h"))
        if self.toast_time:
            items.append((CYAN, self.toast))
        for i, (color, text) in enumerate(items[:2 if self.trial else 3]):
            w = label(text, 22, WHITE, True).get_width() + 48
            rect = pygame.Rect(self.w / 2 - w / 2, 62 + i * 54, w, 44)
            alpha = 235 if color != RED or self.blink else 150
            pygame.draw.rect(self.layer, (*color, alpha), rect, border_radius=12)
            self.text(text, rect.centerx, rect.centery - 1, 22, WHITE if color == RED else (12, 18, 30), True, "center")

    def _footer(self, world, renderer, fps, muted):
        info = (f"{VIEWS[renderer.cam.view][0]}  ·  {renderer.theme['name']}{', mưa' if renderer.rain else ''}"
                f"  ·  {world.ego.s / 1000:.1f} km  ·  {world.collisions} va chạm  ·  {fps:.0f} FPS{'  ·  tắt tiếng' if muted else ''}")
        w = label(info, 13, WHITE).get_width() + 24
        self.panel(self.w - w - 14, 14, w, 28, radius=9)
        self.text(info, self.w - w - 2, 19, 13, WHITE)
        if not self.show_help:
            self.text("H: hướng dẫn phím", self.w - 18, 48, 12, GREY, anchor="topright")

    def _help(self):
        w, h = 424, 30 + 22 * len(HELP)
        x0, y0 = self.w - w - 14, 50
        self.panel(x0, y0, w, h, (12, 18, 30, 222))
        for i, (keys, what) in enumerate(HELP):
            self.text(keys, x0 + 16, y0 + 14 + i * 22, 14, CYAN, True)
            self.text(what, x0 + 108, y0 + 14 + i * 22, 14, WHITE)
