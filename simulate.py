"""Mô phỏng lái xe có ADAS bằng Pygame.

    python simulate.py                    # bắt đầu ở chế độ tự lái
    python simulate.py --mode 1           # tự lái bằng tay
    python simulate.py --theme night --rain --view 1
"""
import argparse
import time
from pathlib import Path

import pygame
import yaml

from adas.hud import Beeper
from sim.control import Adas, Driver
from sim.hud import SimHud
from sim.render import THEMES, VIEWS, Renderer
from sim.menu import Menu
from sim.scenarios import SCENARIOS
from sim.world import World

ROOT = Path(__file__).resolve().parent
SIZE = (1280, 720)
STEP = 1 / 60


class App:
    def __init__(self, args):
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        pygame.init()
        pygame.display.set_caption("ADAS - Mô phỏng")
        flags = pygame.SCALED | (pygame.FULLSCREEN if args.fullscreen else pygame.RESIZABLE)
        self.screen = pygame.display.set_mode(SIZE, flags)
        pygame.key.stop_text_input()  # để bộ gõ tiếng Việt không giữ phím
        self.renderer, self.hud = Renderer(self.screen), SimHud(self.screen)
        self.renderer.theme_name, self.renderer.rain = args.theme, args.rain
        self.renderer.cam.view = args.view - 1
        self.beeper = Beeper(not args.mute)
        self._setup(cfg, args)

    def _setup(self, cfg, args):
        self.cfg, self.args = cfg, args
        self.menu_mode, self.playing = args.mode, None
        self.begin(args.scenario)

    # ---------- màn hình bắt đầu và kịch bản ----------
    def begin(self, scenario=None, no_adas=False):
        """Bắt đầu lại từ đầu: lái tự do, hoặc một kịch bản dựng sẵn."""
        self.playing, self.paused = scenario, False
        self.adas = Adas(self.cfg)
        self.hud.menu = self.hud.trial = None
        self.hud.trace.clear()
        if scenario:
            self.hud.trial = SCENARIOS[scenario](no_adas=no_adas)
            self.world = self.hud.trial.start()
            self.hud.trial.prepare(self.adas)
            self.hud.show_help = False
        else:
            seed = self.args.seed if self.args.seed is not None else int(time.time())
            self.world = World(seed=seed, density=self.args.traffic)
            self.adas.set_mode(self.menu_mode)
        self._apply_weather()

    def open_menu(self):
        """Màn hình bắt đầu, phía sau là xe tự lái."""
        card = self.playing or "free"
        self.begin()
        self.adas.set_mode(3)
        self.hud.menu = Menu(self.menu_mode, card)

    def _menu_action(self, name):
        menu = self.hud.menu
        if name.startswith("theme:"):
            self.renderer.theme_name = name[6:]
        elif name in ("theme", "rain"):
            self.action(name, menu=False)
        elif name.startswith("mode"):
            menu.mode = self.menu_mode = int(name[-1])
        elif name.startswith("card:"):
            menu.index = int(name[5:])
        elif name == "start":
            self.begin(None if menu.card == "free" else menu.card)

    def _menu_key(self, key):
        moves = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_UP: (0, -1), pygame.K_DOWN: (0, 1)}
        if key in moves:
            self.hud.menu.move(*moves[key])
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._menu_action("start")
        elif key in self.KEYS:
            self._menu_action(self.KEYS[key])

    def _apply_weather(self):
        self.adas.time_gap = self.cfg["vehicle"]["time_gap"] * (1.4 if self.renderer.rain else 1.0)

    def action(self, name, menu=True):
        if self.hud.menu and menu:
            return self._menu_action(name)
        world, adas, say, trial = self.world, self.adas, self.hud.say, self.hud.trial
        over = trial is not None and trial.done
        if name == "home" or name == "pause" and over:
            self.open_menu()
        elif name == "again" and (self.paused or over):
            self.begin(self.playing, trial.no_adas if trial else False)
        elif name == "compare" and over:
            self.begin(self.playing, not trial.no_adas)
        elif name in ("left", "right"):
            adas.toggle_signal(name)
        elif name in ("acc", "lka", "auto", "aeb"):
            adas.toggle(name)
        elif name == "ahb":
            adas.toggle(name)
            say(f"Đèn pha thích ứng: {'bật' if adas.ahb else 'tắt'}")
        elif name.startswith("mode"):
            adas.set_mode(int(name[-1]))
        elif name == "obstacle":
            world.add_obstacle()
            say("Đã thêm vật cản phía trước")
        elif name == "lead":
            say("Xe trước phanh gấp" if world.brake_lead() else "Không có xe phía trước")
        elif name == "person":
            world.add_pedestrian()
            say("Có người qua đường")
        elif name == "view":
            self.renderer.cam.view = (self.renderer.cam.view + 1) % len(VIEWS)
        elif name == "theme":
            names = list(THEMES)
            self.renderer.theme_name = names[(names.index(self.renderer.theme_name) + 1) % len(names)]
        elif name == "rain":
            self.renderer.rain = not self.renderer.rain
            self._apply_weather()
            say("Trời mưa: ACC giữ khoảng cách xa hơn" if self.renderer.rain else "Tạnh mưa")
        elif name == "mute":
            self.beeper.enabled = not self.beeper.enabled
        elif name == "help":
            self.hud.show_help = not self.hud.show_help
        elif name == "pause":
            self.paused = not self.paused
        elif name == "shot":
            path = ROOT / "output" / "sim" / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(self.screen, str(path))
            say(f"Đã lưu output/sim/{path.name}")

    KEYS = {
        pygame.K_1: "mode1", pygame.K_2: "mode2", pygame.K_3: "mode3", pygame.K_q: "left", pygame.K_e: "right",
        pygame.K_c: "acc", pygame.K_l: "lka", pygame.K_t: "auto", pygame.K_b: "aeb", pygame.K_o: "obstacle",
        pygame.K_x: "lead", pygame.K_n: "person", pygame.K_v: "view", pygame.K_f: "theme", pygame.K_r: "rain",
        pygame.K_g: "ahb", pygame.K_m: "mute", pygame.K_h: "help", pygame.K_ESCAPE: "pause", pygame.K_p: "shot",
        pygame.K_z: "home", pygame.K_k: "compare", pygame.K_RETURN: "again",
    }

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if self.hud.menu:
                self._menu_key(event.key)
            elif event.key in self.KEYS:
                self.action(self.KEYS[event.key])
            elif self.adas.acc and event.key in (pygame.K_UP, pygame.K_w, pygame.K_DOWN, pygame.K_s):
                self.adas.change_set_speed(5 if event.key in (pygame.K_UP, pygame.K_w) else -5)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            name = self.hud.button_at(event.pos)
            if name:
                self.action(name)
        return event.type != pygame.QUIT

    def driver(self):
        keys = pygame.key.get_pressed()
        pressed = lambda *names: any(keys[k] for k in names)
        manual = not self.adas.acc  # ACC bật thì ↑ ↓ dùng để đổi tốc độ đặt
        return Driver(
            throttle=float(manual and pressed(pygame.K_UP, pygame.K_w)),
            brake=1.0 if pressed(pygame.K_SPACE) else 0.6 * (manual and pressed(pygame.K_DOWN, pygame.K_s)),
            steer=float(pressed(pygame.K_RIGHT, pygame.K_d)) - float(pressed(pygame.K_LEFT, pygame.K_a)))

    def advance(self, dt, driver):
        self.adas.dark = self.renderer.theme_name == "night"
        trial = self.hud.trial
        if trial and trial.done:
            return  # đứng hình để xem kết quả
        if trial:
            driver = trial.driver(self.world, self.adas) or driver
        self.world.step(*self.adas.update(self.world, driver, dt), dt)
        if trial:
            trial.step(self.world, self.adas, dt)

    def _beep(self):
        trial = self.hud.trial
        silent = self.hud.menu or trial and (trial.done or trial.no_adas)
        self.beeper.play(0 if silent else 2 if self.adas.level == 2 or self.adas.departing else self.adas.level)

    def _pilot(self):
        """Người lái hiện tại; ở màn hình bắt đầu thì phím bấm không điều khiển xe."""
        return Driver() if self.hud.menu else self.driver()

    def frame(self, dt, fps):
        self.renderer.draw(self.world, self.adas, dt)
        self.hud.draw(self.world, self.adas, self.renderer, dt, fps, self.paused, not self.beeper.enabled)

    def run(self, seconds=None):
        clock, lag, frames, start = pygame.time.Clock(), 0.0, 0, time.perf_counter()
        while seconds is None or time.perf_counter() - start < seconds:
            dt = min(clock.tick(60) / 1000, 0.1)
            if not all([self.handle(e) for e in pygame.event.get()]):
                break
            if not self.paused:
                lag += dt
                driver = self._pilot()
                while lag >= STEP:
                    self.advance(STEP, driver)
                    lag -= STEP
                self._beep()
            self.frame(dt, clock.get_fps())
            pygame.display.flip()
            frames += 1
        spent = time.perf_counter() - start
        pygame.quit()
        print(f"Trung bình {frames / spent:.0f} FPS, {self.world.ego.s:.0f} m, {self.world.collisions} va chạm")


def parser(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", type=int, choices=(1, 2, 3), default=3, help="1 lái tay, 2 hỗ trợ lái, 3 tự lái")
    ap.add_argument("--theme", choices=THEMES, default="day")
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--view", type=int, choices=(1, 2, 3), default=1, help="1 sau xe, 2 camera hành trình, 3 từ trên xuống")
    ap.add_argument("--traffic", type=int, default=16, help="số xe xung quanh")
    ap.add_argument("--seed", type=int, help="cố định kịch bản để chạy lại y hệt")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--scenario", choices=SCENARIOS, help="chạy thẳng một kịch bản dựng sẵn")
    ap.add_argument("--no-menu", action="store_true", help="bỏ qua màn hình bắt đầu, vào lái tự do ngay")
    ap.add_argument("--seconds", type=float, help="tự thoát sau bấy nhiêu giây")
    return ap


def wants_menu(args):
    return not (args.no_menu or args.scenario or args.seconds)


def parse(argv=None):
    return parser(__doc__).parse_args(argv)


if __name__ == "__main__":
    options = parse()
    app = App(options)
    if wants_menu(options):
        app.open_menu()
    app.run(options.seconds)
