"""Chạy ứng dụng Pygame không cần màn hình: mọi phím, nút bấm, góc nhìn và chủ đề."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame
import pytest

import simulate
from sim.control import Driver
from sim.render import THEMES


@pytest.fixture
def app():
    app = simulate.App(simulate.parse(["--seed", "8", "--mute", "--mode", "2"]))
    app.frame(1 / 60, 60)
    return app


def press(app, key):
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


@pytest.mark.parametrize("theme", THEMES)
def test_every_view_draws(app, theme):
    app.renderer.theme_name = theme
    app.world.add_obstacle()
    app.world.add_pedestrian()
    for rain in (False, True):
        app.renderer.rain = rain
        for view in range(3):
            app.renderer.cam.view = view
            for _ in range(25):
                app.advance(1 / 60, Driver())
                app.frame(1 / 20, 60)
    pixels = pygame.surfarray.array3d(app.screen)
    assert pixels.std() > 15  # có hình thật, không phải một màu


def test_keys(app, tmp_path, monkeypatch):
    monkeypatch.setattr(simulate, "ROOT", tmp_path)
    for key in app.KEYS:
        press(app, key)
        press(app, pygame.K_ESCAPE) if app.paused else None
        app.advance(1 / 60, Driver())
        app.frame(1 / 60, 60)
    assert len(list((tmp_path / "output/sim").glob("*.png"))) == 1


def test_mouse_buttons_and_set_speed(app):
    def click(name):
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.hud.buttons[name].center))
    click("mode3")
    assert app.adas.mode == 3
    click("acc")
    assert not app.adas.acc and not app.adas.auto
    click("left")
    assert app.adas.signal == "left"
    click("mode2")
    before = app.adas.set_speed
    press(app, pygame.K_UP)
    assert app.adas.set_speed == before + 5


def test_real_loop_starts_before_first_draw(monkeypatch):
    """Vòng lặp thật tính vật lý trước rồi mới vẽ khung đầu tiên."""
    monkeypatch.setattr(pygame, "quit", lambda: None)  # các bài sau còn dùng phông chữ đã nạp
    app = simulate.App(simulate.parse(["--seed", "8", "--mute", "--theme", "night"]))
    app.run(seconds=0.5)
    assert app.world.time > 0.2 and app.adas.dark


def test_menu_to_scenario_and_back(app):
    def click(name):
        app.frame(1 / 60, 60)
        app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.hud.buttons[name].center))
    app.open_menu()
    click("theme:night")
    click("mode1")
    assert app.renderer.theme_name == "night"
    press(app, pygame.K_o)          # phím lái xe không được có tác dụng ở màn hình bắt đầu
    assert app._pilot() == Driver() and not any(b.fixed for b in app.world.traffic)
    press(app, pygame.K_DOWN)       # sang "Người băng qua đường"
    press(app, pygame.K_RETURN)
    assert app.hud.menu is None and app.playing == "person"
    while not app.hud.trial.done:
        app.advance(1 / 60, Driver())
    assert app.hud.trial.passed
    before = app.world.time
    app.advance(1 / 60, Driver())
    assert app.world.time == before  # đứng hình khi hiện kết quả
    click("compare")
    assert app.hud.trial.no_adas and not app.hud.trial.done
    while not app.hud.trial.done:
        app.advance(1 / 60, Driver())
    assert not app.hud.trial.passed and app.world.collisions == 1
    click("home")
    assert app.hud.menu.card == "person"
    click("card:0")
    click("start")
    assert app.playing is None and app.adas.mode == 1 and app.world.traffic


def test_pause_buttons(app):
    first = app.world
    press(app, pygame.K_RETURN)      # đang chạy thì Enter không làm mất ván
    assert app.world is first
    press(app, pygame.K_ESCAPE)
    app.frame(1 / 60, 60)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.hud.buttons["again"].center))
    assert app.world is not first and not app.paused


def test_menu_shows_only_when_expected():
    wants = lambda *argv: bool(simulate.wants_menu(simulate.parse(list(argv))))
    assert wants() and wants("--theme", "night")
    assert not wants("--no-menu") and not wants("--scenario", "lead") and not wants("--seconds", "5")
