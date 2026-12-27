"""Màn hình bắt đầu và bảng kết quả kịch bản, vẽ đè lên cảnh đang chạy."""
import pygame

from .hud import AMBER, CYAN, DIM, GREEN, GREY, RED, WHITE
from .scenarios import SCENARIOS

SOFT = (206, 216, 228)
THEME_NAMES = {"day": "Ban ngày", "sunset": "Hoàng hôn", "night": "Ban đêm"}
MODE_TEXT = {1: ("Lái tay", "Tự ga, phanh, lái; ADAS chỉ cảnh báo"), 2: ("Hỗ trợ lái", "Giữ khoảng cách và giữ làn"),
             3: ("Tự lái", "Thêm tự vượt và tự né vật cản")}
CARDS = [("free", "Lái tự do", "Đường đông xe, sự kiện ngẫu nhiên, không giới hạn thời gian")]
CARDS += [(name, c.title, c.hint) for name, c in SCENARIOS.items()]
CARD_MODE = {1: "lái tay", 2: "hỗ trợ lái", 3: "tự lái"}


def wrap(text, limit):
    lines = [""]
    for word in text.split():
        if len(lines[-1]) + len(word) + 1 > limit and lines[-1]:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


class Menu:
    def __init__(self, mode=3, card="free"):
        self.mode = mode
        self.index = next(i for i, c in enumerate(CARDS) if c[0] == card)

    @property
    def card(self):
        return CARDS[self.index][0]

    def move(self, dx, dy):
        column, row = (self.index % 2 + dx) % 2, (self.index // 2 + dy) % ((len(CARDS) + 1) // 2)
        self.index = min(row * 2 + column, len(CARDS) - 1)

    def draw(self, hud, theme, rain):
        layer = hud.layer
        layer.fill((8, 13, 24, 165))
        pygame.draw.rect(layer, (8, 13, 24, 226), (0, 0, 430, hud.h))
        hud.text("ADAS", 56, 40, 54, WHITE, True)
        hud.text("Mô phỏng hệ thống hỗ trợ lái xe", 58, 108, 17, SOFT)

        def chip(name, rect, title, on, hint=None, dim=False):
            rect = pygame.Rect(rect)
            tone = DIM if dim else CYAN
            pygame.draw.rect(layer, (22, 60, 82, 235) if on and not dim else (18, 27, 44, 225), rect, border_radius=9)
            pygame.draw.rect(layer, (*tone, 255) if on else (74, 92, 118, 160), rect, 2 if on else 1, border_radius=9)
            y = rect.centery - (10 if hint else 1)
            if hint:
                hud.text(title, rect.x + 16, y, 16, DIM if dim else WHITE, True, "midleft")
                hud.text(hint, rect.x + 16, y + 20, 13, DIM if dim else SOFT, anchor="midleft")
            else:
                hud.text(title, rect.centerx, y, 14, WHITE, True, "center")
            hud.buttons[name] = rect

        hud.text("THỜI TIẾT  (F, R)", 58, 158, 12, GREY, True)
        for i, (name, title) in enumerate(THEME_NAMES.items()):
            chip(f"theme:{name}", (56 + i * 108, 180, 100, 40), title, theme == name)
        chip("rain", (56, 228, 316, 36), "Mưa: có" if rain else "Mưa: không", rain)

        fixed = self.card != "free"
        hud.text("CHẾ ĐỘ LÁI  " + ("(kịch bản tự chọn)" if fixed else "(1, 2, 3)"), 58, 292, 12, GREY, True)
        mode = SCENARIOS[self.card].mode if fixed else self.mode
        for i, (n, (title, hint)) in enumerate(MODE_TEXT.items()):
            chip(f"mode{n}", (56, 314 + i * 66, 316, 58), title, mode == n, hint, dim=fixed)

        start = pygame.Rect(56, 556, 316, 62)
        pygame.draw.rect(layer, (*GREEN, 255), start, border_radius=12)
        hud.text("BẮT ĐẦU", start.centerx, start.centery - 2, 24, (8, 20, 14), True, "center")
        hud.buttons["start"] = start
        hud.text("Enter: bắt đầu    Mũi tên: chọn kịch bản", start.centerx, 640, 13, SOFT, anchor="center")

        hud.text("KỊCH BẢN", 470, 40, 12, GREY, True)
        for i, (name, title, hint) in enumerate(CARDS):
            rect = pygame.Rect(470 + (i % 2) * 382, 64 + (i // 2) * 154, 368, 140)
            on = i == self.index
            pygame.draw.rect(layer, (20, 52, 74, 240) if on else (14, 22, 37, 240), rect, border_radius=14)
            pygame.draw.rect(layer, (*CYAN, 255) if on else (74, 92, 118, 150), rect, 2 if on else 1, border_radius=14)
            self._icon(layer, name, rect.x + 48, rect.centery, CYAN if on else GREY)
            hud.text(title, rect.x + 98, rect.y + 24, 18, WHITE, True)
            for k, line in enumerate(wrap(hint, 34)):
                hud.text(line, rect.x + 98, rect.y + 54 + k * 20, 14, SOFT)
            if name != "free":
                hud.text(CARD_MODE[SCENARIOS[name].mode], rect.right - 14, rect.bottom - 24, 12, CYAN if on else DIM, True, "topright")
            hud.buttons[f"card:{i}"] = rect

    @staticmethod
    def _icon(layer, name, x, y, color):
        """Hình nhìn từ trên xuống: xe mình màu lục ở dưới, tình huống ở trên."""
        box = pygame.Rect(x - 32, y - 52, 64, 104)
        pygame.draw.rect(layer, (30, 40, 56, 255), box, border_radius=8)
        for lx in (box.x + 21, box.x + 43):
            for ly in range(box.y + 6, box.bottom - 6, 16):
                pygame.draw.line(layer, (92, 106, 126), (lx, ly), (lx, ly + 7))

        def body(lane, dy, tone, h=20):
            pygame.draw.rect(layer, tone, (x + lane * 21 - 6, y + dy - h // 2, 12, h), border_radius=3)

        def arrow(a, b, tone=AMBER):
            a, b = pygame.Vector2(a), pygame.Vector2(b)
            pygame.draw.line(layer, tone, a, b, 2)
            back = (a - b).normalize() * 7
            pygame.draw.polygon(layer, tone, [b, b + back.rotate(32), b + back.rotate(-32)])
        body(0, 32, GREEN)
        if name == "free":
            for lane, dy in ((-1, -30), (0, -24), (1, 4), (1, -36)):
                body(lane, dy, color)
        elif name == "lead":
            body(0, -18, color)
            pygame.draw.line(layer, RED, (x - 6, y - 6), (x + 6, y - 6), 3)
        elif name == "person":
            pygame.draw.circle(layer, color, (x + 25, y - 16), 5)
            arrow((x + 18, y - 16), (x - 14, y - 16))
        elif name == "cut_in":
            body(-1, -6, color)
            arrow((x - 21, y - 18), (x, y - 34))
        elif name == "cut_out":
            body(0, -34, RED)
            body(0, 0, color, 26)
            arrow((x - 4, y - 14), (x - 22, y - 30))
        elif name == "drift":
            arrow((x, y + 20), (x + 20, y - 30))
        elif name == "sign":
            pygame.draw.circle(layer, RED, (x + 20, y - 26), 13)
            pygame.draw.circle(layer, WHITE, (x + 20, y - 26), 9)
            arrow((x, y + 18), (x, y - 6))
        elif name == "overtake":
            body(0, -14, color, 30)
            arrow((x - 4, y + 20), (x - 21, y + 2))
            arrow((x - 21, y + 2), (x - 21, y - 40))


def draw_trial(hud, trial, world, adas):
    """Tên kịch bản khi đang chạy; bảng kết quả khi đã xong."""
    if not trial.done:
        text = f"{trial.title}{' (không có ADAS)' if trial.no_adas else ''}  ·  {trial.time:.0f} giây"
        from .hud import label
        w = label(text, 16, WHITE, True).get_width() + 36
        hud.panel(hud.w / 2 - w / 2, 14, w, 34, radius=10)
        hud.text(text, hud.w / 2, 30, 16, AMBER if trial.no_adas else WHITE, True, "center")
        return
    rows = trial.rows(world, adas)
    w, h = 520, 172 + 32 * len(rows)
    x, y = hud.w / 2 - w / 2, 120
    tone = GREEN if trial.passed else RED
    hud.panel(x, y, w, h, (12, 18, 30, 244), (*tone, 255), 16)
    hud.text(trial.title, x + 26, y + 20, 22, WHITE, True)
    hud.text("Không có ADAS, người lái không phản ứng" if trial.no_adas else "Có ADAS", x + 26, y + 52, 14, AMBER if trial.no_adas else GREY)
    hud.text("AN TOÀN" if trial.passed else "KHÔNG AN TOÀN", x + w - 26, y + 24, 20, tone, True, "topright")
    for i, (name, value) in enumerate(rows):
        hud.text(name, x + 26, y + 90 + i * 32, 16, GREY)
        hud.text(value, x + w - 26, y + 90 + i * 32, 16, WHITE, True, "topright")
    buttons = [("again", "Chạy lại (Enter)"), ("compare", "Có ADAS (K)" if trial.no_adas else "Không ADAS (K)"), ("home", "Màn hình chính (Esc)")]
    hud.row(buttons, x + 20, y + h - 60, w - 40)
