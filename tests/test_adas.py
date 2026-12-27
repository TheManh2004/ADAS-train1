import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from adas.detector import Track
from adas.fcw import DANGER, SAFE, WARNING, ForwardCollisionWarning
from adas.ldw import LaneDepartureWarning
from adas.tsr import SpeedLimitMemory, speed_from_name
from adas.vehicle import SimulatedVehicle
from prepare_dataset import check_label, split_groups

CFG = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8"))
SIZE = (1280, 720)


def drive(start, closing, seconds, lateral=0.0, vanish=640, fps=30):
    """Ô tô 1.8 x 1.5 m, lệch ngang lateral mét, tiến lại gần với tốc độ closing (m/s)."""
    fcw = ForwardCollisionWarning(CFG["fcw"], CFG["camera"])
    focal = 640 / math.tan(math.radians(35))
    for i in range(int(seconds * fps)):
        dist = start - closing * i / fps
        h = focal * 1.5 / dist
        x = vanish + focal * lateral / dist
        box = (x - h * 0.6, 420 - h / 2, x + h * 0.6, 420 + h / 2)
        result = fcw.update([Track(1, 2, 0.9, box)], i / fps, SIZE, lambda y: (440, 840))
    return result, dist


def test_ttc_and_distance_match_physics():
    (_, lead, ttc, level), dist = drive(40, 10, 2.0)
    assert lead.distance == pytest.approx(dist, rel=0.02)
    # Khớp đường thẳng nên đo TTC ở giữa cửa sổ, trễ tối đa nửa cửa sổ.
    assert dist / 10 <= ttc <= dist / 10 + 0.5
    assert level == WARNING


def test_fcw_danger_when_close():
    assert drive(40, 10, 3.0)[0][3] == DANGER


@pytest.mark.parametrize("closing,lateral", [(0, 0), (-5, 0), (10, 3), (10, -3)])
def test_fcw_silent_when_steady_receding_or_passing(closing, lateral):
    for seconds in (1.0, 1.5, 2.0, 2.4):
        assert drive(30, closing, seconds, lateral)[0][3] == SAFE


def test_fcw_tolerates_misaligned_camera():
    assert drive(40, 10, 3.0, lateral=0, vanish=720)[0][3] == DANGER
    assert drive(30, 10, 2.0, lateral=-3, vanish=720)[0][3] == SAFE


def road(shift):
    """Ảnh đường hai vạch; shift là độ dịch vạch ở mép dưới (pixel)."""
    img = np.full((720, 1280, 3), 70, np.uint8)
    for xb in (240 + shift, 1040 + shift):
        cv2.line(img, (xb, 670), (640, 418), (255, 255, 255), 10)
    return img


def run_ldw(shift, speed=60, signal=None):
    ldw = LaneDepartureWarning(CFG["ldw"], CFG["camera"])
    for _ in range(10):
        state = ldw.update(road(shift), speed, signal)
    return state


def test_ldw_centered():
    state = run_ldw(0)
    assert state.offset == pytest.approx(0, abs=0.03) and state.departing is None


@pytest.mark.parametrize("shift,side", [(260, "left"), (-260, "right")])
def test_ldw_departure_and_signal(shift, side):
    assert run_ldw(shift).departing == side
    assert run_ldw(shift, signal=side).departing is None
    assert run_ldw(shift, signal="right" if side == "left" else "left").departing == side
    assert run_ldw(shift, speed=10).departing is None


def test_ldw_blank_road():
    ldw = LaneDepartureWarning(CFG["ldw"], CFG["camera"])
    assert ldw.update(np.zeros((720, 1280, 3), np.uint8), 60, None).offset is None


@pytest.mark.parametrize("name,speed", [("speed_limit_50", 50), ("Speed Limit 80", 80), ("60", 60),
                                        ("stop", None), ("no_entry", None), ("end_speed_limit_50", None)])
def test_speed_names(name, speed):
    assert speed_from_name(name) == speed


def test_speed_limit_needs_confirmation_and_expires():
    mem = SpeedLimitMemory(3, 6, 60)
    mem.observe([50], 0), mem.observe([50], 1)
    assert mem.current(1) is None
    mem.observe([50], 2)
    assert mem.current(2) == 50
    mem.observe([80], 3)  # một lần nhận nhầm không được đổi giới hạn
    assert mem.current(3) == 50 and mem.current(63) is None


def test_acc():
    car = SimulatedVehicle(CFG["vehicle"])
    car.step(1, 40, None, True)
    assert car.speed == 50  # ACC tắt thì không can thiệp
    car.acc = True
    for _ in range(300):
        car.step(1 / 30, None, None, False)
    assert car.speed == 70
    for _ in range(300):
        car.step(1 / 30, 50, None, False)
    assert car.speed == 50 and not car.overspeed(50)
    assert car.target_speed(None, 21) == pytest.approx(36)
    for _ in range(100):
        car.step(1 / 30, None, 5, True)
    assert car.speed == 0


def test_split_keeps_videos_whole():
    groups = {f"v{i}": [f"v{i}__{j}" for j in range(10)] for i in range(10)}
    parts = split_groups(groups, 0.15, 0.1)
    owners = [{n.split("__")[0] for n in p} for p in parts.values()]
    assert all(owners) and sum(map(len, owners)) == 10 == len(set.union(*owners))


def test_check_label(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.1 0.1\n9 0.5 0.5 0.1 0.1\n0 50 0.5 0.1 0.1\nxx\n")
    ids, errors = check_label(f, 4)
    assert ids == [0] and len(errors) == 3


def test_snapshot_files(tmp_path):
    from main import save_snapshot
    raw = np.zeros((1080, 1920, 3), np.uint8)
    save_snapshot("hà nội", 1.5, raw, raw[::2, ::2], root=tmp_path)
    assert len(list((tmp_path / "data/raw/images").glob("hà nội__00001500.jpg"))) == 1
    saved = np.frombuffer((tmp_path / "data/raw/images/hà nội__00001500.jpg").read_bytes(), np.uint8)
    assert cv2.imdecode(saved, 1).shape == raw.shape
    assert (tmp_path / "output/snapshots/hà nội__00001500.jpg").exists()


def test_ldw_ignores_cracks_and_pavement_seams():
    crack = np.full((720, 1280, 3), 150, np.uint8)
    cv2.line(crack, (700, 670), (640, 418), (30, 30, 30), 10)
    seam = np.full((720, 1280, 3), 80, np.uint8)
    cv2.fillPoly(seam, [np.array([(700, 720), (640, 418), (1280, 418), (1280, 720)])], (170, 170, 170))
    for img in (crack, seam):
        ldw = LaneDepartureWarning(CFG["ldw"], CFG["camera"])
        state = ldw.update(img, 60, None)
        assert state.left is None and state.right is None


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="cần màn hình Windows")
def test_region_picker_drag_on_screen():
    import mss
    from adas.screen import RegionPicker
    with mss.MSS() as sct:
        desk = sct.monitors[0]
        picker = RegionPicker(desk)

        def drag(*points):
            (xa, ya), (xb, yb) = points
            picker.canvas.event_generate("<ButtonPress-1>", x=xa, y=ya)
            picker.canvas.event_generate("<B1-Motion>", x=xb, y=yb)
            picker.canvas.event_generate("<ButtonRelease-1>", x=xb, y=yb)

        seen = {}

        def act():
            seen["size"] = (picker.root.winfo_width(), picker.root.winfo_height())
            drag((300, 300), (303, 302))  # bấm nhầm thì không nhận
            seen["after_click"] = picker.region
            drag((700, 500), (200, 150))  # kéo ngược từ dưới lên
        picker.root.after(200, act)
        picker.root.after(5000, picker.root.quit)
        region = picker.run()
    assert seen == {"size": (desk["width"], desk["height"]), "after_click": None}
    assert region == (200 + desk["left"], 150 + desk["top"], 500, 350)


def test_hud_buttons_and_actions():
    from adas.hud import Hud
    from main import handle_action
    # Tâm các nút theo tọa độ vẽ trong Hud.draw, với khung 1280x680.
    spots = {"left": (545, 618), "right": (735, 618), "acc": (840, 616), None: (640, 616)}
    for action, (x, y) in spots.items():
        assert Hud.button_at(x, y, (1280, 680)) == action
    assert Hud.button_at(545, 300, (1280, 680)) is None
    car = SimulatedVehicle(CFG["vehicle"])
    handle_action("left", car, None)
    assert car.signal == "left"
    handle_action("right", car, None)
    assert car.signal == "right"
    handle_action("right", car, None)
    assert car.signal is None


def test_overlap_picks_other_monitor():
    from adas.screen import overlap
    left, right = ({"left": x, "top": 0, "width": 1920, "height": 1080} for x in (-1920, 0))
    assert overlap((-1920, 0, 1914, 1018), right) == 0 < overlap((-1920, 0, 1914, 1018), left)
