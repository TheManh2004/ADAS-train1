"""Bản 3D chạy không cần cửa sổ. Bỏ qua nếu máy chưa tải mô hình hoặc không có OpenGL 3.3."""
import numpy as np
import pygame
import pytest

pytest.importorskip("panda3d")
import simulate3d
from sim.control import Driver
from sim.world import KINDS

if not (simulate3d.ROOT / "assets/3d/vehicles/ego.glb").exists():
    pytest.skip("chưa chạy tools/fetch_assets.py", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    options = simulate3d.parse(["--seed", "8", "--mute", "--mode", "2"])
    simulate3d.configure(options, offscreen=True)
    try:
        app = simulate3d.App3D(options)
    except Exception as error:
        pytest.skip(f"không mở được OpenGL: {error}")
    yield app
    app.base.destroy()


def picture(app, frames=4):
    for _ in range(frames):
        app.advance(1 / 60, Driver())
        app.frame(1 / 20, 60)
        app.base.graphicsEngine.renderFrame()
    tex = app.base.win.getScreenshot()
    return np.frombuffer(bytes(tex.getRamImageAs("RGB")), np.uint8).reshape(tex.getYSize(), tex.getXSize(), 3)[::-1]


def test_vehicles_match_the_physics(app):
    """Xe vẽ ra phải đúng kích thước mà bộ kiểm tra va chạm dùng."""
    for kind in ("car", "suv", "truck", "bus"):
        length, width, height = KINDS[kind][:3]
        for node in app.renderer.models.kinds[kind]:
            low, high = node.getTightBounds()
            assert high.y - low.y == pytest.approx(length, rel=0.02)
            assert high.x - low.x == pytest.approx(width, rel=0.08)
            assert high.z - low.z == pytest.approx(height, rel=0.02) and abs(low.z) < 0.02


@pytest.mark.parametrize("view", range(3))
def test_every_theme_draws(app, view):
    app.world.add_obstacle()
    app.world.add_pedestrian()
    app.renderer.view = view
    app.hud.show_help = False
    light = {}
    for theme in ("day", "sunset", "night"):
        for rain in (False, True):
            app.renderer.theme_name, app.renderer.rain = theme, rain
            image = picture(app)
            assert image.std() > 12
            light[theme, rain] = image.mean()
    assert light["night", False] < 0.7 * light["day", False]


def test_target_box_sits_on_the_car(app):
    """Khung ngắm trên HUD phải trùng với xe vừa vẽ: ẩn xe đi thì ảnh trong khung đổi, ngoài khung thì không."""
    app.renderer.theme_name, app.renderer.rain, app.renderer.view = "day", False, 1
    picture(app, 30)
    ahead = [b for b in app.world.traffic if 12 < b.s - app.world.ego.s < 90 and b.kind in ("car", "suv", "bus", "truck")
             and app.renderer.boxes.get(id(b)) and pygame.Rect(0, 0, 1280, 560).contains(app.renderer.boxes[id(b)])]
    assert ahead
    app.base.render2d.hide()
    draw = lambda: picture_still(app).astype(int)
    for body in ahead:
        before = draw()
        node = app.renderer.nodes[id(body)][1]
        node.hide()
        changed = np.abs(draw() - before).sum(2) > 60
        node.show()
        box = app.renderer.boxes[id(body)]
        ys, xs = np.nonzero(changed)
        if len(xs) < 30:  # bị xe khác che
            continue
        inside = box.inflate(8, 8)
        # Phần đổi bên ngoài khung chỉ có thể là bóng đổ, nằm từ nửa dưới xe trở xuống.
        outside = [(x, y) for x, y in zip(xs, ys) if not inside.collidepoint(x, y) and y < box.top + box.height * 0.3]
        assert len(outside) < 0.05 * len(xs)
        assert changed[box.top:box.bottom, box.left:box.right].mean() > 0.3
    app.base.render2d.show()


def test_high_beam_lights_the_roadside_but_not_the_lead_car(app):
    r, adas, ego = app.renderer, app.adas, app.world.ego
    r.theme_name, r.rain, r.wet, r.view = "night", False, 0.0, 1
    app.action("mode2")
    app.world.traffic.clear()  # bỏ vật cản của các bài trước, rồi đặt xe vào đoạn không đèn
    while app.world.road.lit(ego.s) or app.world.road.lit(ego.s + 60):
        ego.s += 20
    lead = app.world._new_vehicle(ego.lane)
    lead.s, lead.d, lead.v, ego.v = ego.s + 22, ego.d, 15.0, 15.0
    app.world.traffic.append(lead)
    app.base.render2d.hide()

    def shot(on):
        adas.ahb = on
        app.advance(1 / 60, Driver())
        for _ in range(20):
            r.update(app.world, adas, 0.1)
        return picture_still(app).astype(float).mean(2)
    low, high = shot(False), shot(True)
    app.base.render2d.show()
    adas.ahb = True
    assert adas.high_beam and adas.masked >= 1
    box = r.boxes[id(lead)].inflate(-10, -10)
    on_car = high[box.top:box.bottom, box.left:box.right].mean() - low[box.top:box.bottom, box.left:box.right].mean()
    roadside = (high - low)[200:420, 950:].mean()
    assert roadside > 5
    assert abs(on_car) < 0.35 * roadside


def test_wet_road_mirrors_the_scene(app):
    r = app.renderer
    r.theme_name, r.rain, r.view = "night", True, 0
    picture(app, 30)
    assert r.mirror.isActive()
    app.base.render2d.hide()
    with_mirror = picture_still(app).astype(int)
    r.live["mirror_on"][0] = 0.0
    without = picture_still(app).astype(int)
    app.base.render2d.show()
    changed = np.abs(with_mirror - without).sum(2) > 24
    assert changed[330:].mean() > 0.03       # mặt đường có hình phản chiếu
    assert changed[:150].mean() < 0.01       # bầu trời thì không đổi
    r.rain = False
    picture(app, 120)
    assert not r.mirror.isActive()           # đường khô thì không tốn thêm GPU


def picture_still(app):
    for _ in range(2):
        app.base.graphicsEngine.renderFrame()
    tex = app.base.win.getScreenshot()
    return np.frombuffer(bytes(tex.getRamImageAs("RGB")), np.uint8).reshape(tex.getYSize(), tex.getXSize(), 3)[::-1]


def test_keys_and_mouse(app, tmp_path, monkeypatch):
    monkeypatch.setattr(simulate3d, "ROOT", tmp_path)
    send = app.base.messenger.send
    app.renderer.view = 1
    send("v")
    assert app.renderer.view == 2
    send("3")
    assert app.adas.mode == 3
    send("p")
    assert len(list((tmp_path / "output/sim").glob("3d-*.png"))) == 1
    send("1")
    send("arrow_left")
    assert app.driver().steer == -1
    send("arrow_left-up")
    assert app.driver().steer == 0
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.hud.buttons["mode2"].center))
    assert app.adas.mode == 2


def test_long_drive_keeps_the_scene_small(app):
    app.action("mode3")
    app.renderer.view = 0
    for _ in range(60 * 60):
        app.advance(1 / 60, Driver())
        if _ % 6 == 0:
            app.renderer.update(app.world, app.adas, 0.1)
    s = app.world.ego.s
    assert s > 600
    assert len(app.renderer.chunks) <= 12
    assert min(app.renderer.chunks) * 60 <= s and max(app.renderer.chunks) * 60 > s + 350
    assert len(app.renderer.nodes) <= 1 + len(app.world.traffic) + len(app.world.oncoming)


def test_new_game_replaces_the_old_scene(app):
    """Chuyển ván nhiều lần: cảnh phải theo thế giới mới, không còn xe hay đoạn đường cũ."""
    send = app.base.messenger.send
    app.open_menu()
    picture(app)
    send("arrow_down")
    send("enter")
    assert app.playing == "person"
    for _ in range(3):
        app.begin("cut_out")
        image = picture(app)
        assert image.std() > 12
        assert app.renderer.cars_root.getNumChildren() == len(app.renderer.nodes)
        assert app.renderer.static_root.getNumChildren() == len(app.renderer.chunks) + len(app.renderer.sign_nodes)
        assert {id(app.world.ego), *(id(b) for b in app.world.traffic)} <= set(app.renderer.nodes)
    app.begin()
