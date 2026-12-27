"""Mô phỏng ADAS với hình 3D chạy bằng card đồ họa.

    python simulate3d.py                          # tự lái, ban ngày
    python simulate3d.py --theme night --rain     # đêm mưa
    python simulate3d.py --mode 1 --view 2        # lái tay, nhìn từ camera hành trình

Phím bấm giống simulate.py. Lần đầu cần chạy: python tools/fetch_assets.py
"""
import os
import sys
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
from panda3d.core import (CardMaker, Filename, SamplerState, Texture, TransparencyAttrib, WindowProperties, loadPrcFileData)

import simulate
from adas.hud import Beeper
from sim.control import Driver
from sim.hud import SimHud

ROOT, SIZE, STEP = simulate.ROOT, simulate.SIZE, simulate.STEP


def configure(options, offscreen=False):
    loadPrcFileData("", f"""
        window-title ADAS - Mô phỏng 3D
        win-size {options.size.replace('x', ' ')}
        window-type {'offscreen' if offscreen else 'onscreen'}
        fullscreen {int(options.fullscreen)}
        gl-version 3 3
        sync-video 1
        audio-library-name null
        textures-power-2 none
        notify-level-display error
        notify-level-gltf error
        gl-coordinate-system default
        support-threads 0
    """)


class App3D(simulate.App):
    """Dùng lại toàn bộ xử lý phím, ADAS và HUD của bản Pygame, chỉ thay phần vẽ."""

    def __init__(self, args):
        from direct.showbase.ShowBase import ShowBase

        from sim3d.scene import VIEWS, Scene
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        pygame.font.init()
        self.base = ShowBase()
        self.base.disableMouse()
        self.views = VIEWS
        self.screen = pygame.Surface(SIZE, pygame.SRCALPHA)
        self.hud = SimHud(self.screen)
        self.renderer = Scene(self.base, SIZE, SIZE)
        self.renderer.theme_name, self.renderer.rain, self.renderer.view = args.theme, args.rain, args.view - 1
        self.renderer.wet = float(args.rain)
        self.beeper = Beeper(not args.mute)
        self.held, self.lag = set(), 0.0
        self.hud_age = 1.0
        self._setup(cfg, args)
        self._hud_card()
        self._bind()

    def _hud_card(self):
        self.hud_tex = Texture("hud")
        self.hud_tex.setup2dTexture(*SIZE, Texture.TUnsignedByte, Texture.FRgba)
        self.hud_tex.setMinfilter(SamplerState.FT_linear)
        self.hud_tex.setMagfilter(SamplerState.FT_linear)
        card = CardMaker("hud")
        card.setFrameFullscreenQuad()
        node = self.base.render2d.attachNewNode(card.generate())
        node.setTexture(self.hud_tex)
        node.setTransparency(TransparencyAttrib.M_alpha)
        node.setTexScale(self.hud_tex_stage(), 1, -1)

    @staticmethod
    def hud_tex_stage():
        from panda3d.core import TextureStage
        return TextureStage.getDefault()

    def _bind(self):
        special = {pygame.K_UP: "arrow_up", pygame.K_DOWN: "arrow_down", pygame.K_LEFT: "arrow_left",
                   pygame.K_RIGHT: "arrow_right", pygame.K_SPACE: "space", pygame.K_ESCAPE: "escape", pygame.K_RETURN: "enter"}
        keys = [*self.KEYS, *special, pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d]
        for key in set(keys):
            name = special.get(key) or chr(key)
            self.base.accept(name, self._press, [key])
            self.base.accept(f"{name}-up", self.held.discard, [key])
        self.base.accept("mouse1", self._click)

    def _press(self, key):
        self.held.add(key)
        self.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

    def _click(self):
        mouse = self.base.mouseWatcherNode
        if mouse.hasMouse():
            pos = ((mouse.getMouseX() + 1) / 2 * SIZE[0], (1 - mouse.getMouseY()) / 2 * SIZE[1])
            self.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))

    def driver(self):
        down = lambda *keys: any(k in self.held for k in keys)
        manual = not self.adas.acc
        return Driver(
            throttle=float(manual and down(pygame.K_UP, pygame.K_w)),
            brake=1.0 if down(pygame.K_SPACE) else 0.6 * (manual and down(pygame.K_DOWN, pygame.K_s)),
            steer=float(down(pygame.K_RIGHT, pygame.K_d)) - float(down(pygame.K_LEFT, pygame.K_a)))

    def action(self, name, menu=True):
        if self.hud.menu and menu:
            self._menu_action(name)
        elif name == "view":
            self.renderer.view = (self.renderer.view + 1) % len(self.views)
        elif name == "shot":
            path = ROOT / "output" / "sim" / f"3d-{time.strftime('%Y%m%d-%H%M%S')}.png"
            self.save(path)
            self.hud.say(f"Đã lưu output/sim/{path.name}")
        else:
            super().action(name, menu)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.base.win.saveScreenshot(Filename.fromOsSpecific(str(path)))

    def frame(self, dt, fps):
        self.renderer.update(self.world, self.adas, dt)
        self.hud_age += dt
        if self.hud_age >= 0.03:  # bảng điều khiển cập nhật 30 lần/giây là đủ mượt
            self.hud.draw(self.world, self.adas, self.renderer, self.hud_age, fps, self.paused, not self.beeper.enabled)
            memoryview(self.hud_tex.modifyRamImage()).cast("B")[:] = self.hud.layer.get_buffer().raw  # cùng thứ tự BGRA
            self.hud_age = 0.0

    def tick(self, dt, fps):
        if not self.paused:
            self.lag += dt
            driver = self._pilot()
            while self.lag >= STEP:
                self.advance(STEP, driver)
                self.lag -= STEP
            self._beep()
        self.frame(dt, fps)
        self.base.graphicsEngine.renderFrame()

    def run(self, seconds=None):
        from direct.task.TaskManagerGlobal import taskMgr
        taskMgr.remove("igLoop")  # tự gọi renderFrame để đo và giữ nhịp
        begin = last = time.perf_counter()
        fps, frames, slow = 60.0, 0, 0.0
        while not self.base.win.isClosed() and (seconds is None or last - begin < seconds):
            now = time.perf_counter()
            dt, last = min(now - last, 0.1), now
            taskMgr.step()
            self.tick(dt, fps)
            if dt > 0:
                fps += (1 / max(dt, 1e-3) - fps) * 0.05
            frames += 1
            slow = max(slow, dt if frames > 30 else 0)
        spent = time.perf_counter() - begin
        print(f"Trung bình {frames / spent:.0f} FPS, khung chậm nhất {slow * 1000:.0f} ms, "
              f"{self.world.ego.s:.0f} m, {self.world.collisions} va chạm")


def parse(argv=None):
    ap = simulate.parser(__doc__)
    ap.add_argument("--size", default="1280x720", help="kích thước cửa sổ, ví dụ 1920x1080")
    return ap.parse_args(argv)


if __name__ == "__main__":
    options = parse()
    if not (ROOT / "assets/3d/vehicles/ego.glb").exists():
        sys.exit("Chưa có mô hình 3D. Hãy chạy: python tools/fetch_assets.py")
    configure(options)
    app = App3D(options)
    if simulate.wants_menu(options):
        app.open_menu()
    app.run(options.seconds)
