import math
from pathlib import Path

import pytest
import yaml

from sim.control import Adas, Driver
from sim.scenarios import SCENARIOS
from sim.world import EDGE, KMH, LANE_W, Body, World, idm, lane_center

CFG = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8"))
DT = 1 / 30


def make(mode, density=0, events=False, seed=1):
    world, adas = World(seed=seed, density=density, events=events), Adas(CFG)
    adas.set_mode(mode)
    return world, adas


def run(world, adas, seconds, driver=None, each=None):
    for _ in range(int(seconds / DT)):
        world.step(*adas.update(world, driver or Driver(), DT), DT)
        if each:
            each()


def test_road_pose_matches_curvature():
    road = make(1)[0].road
    road.ensure(3000)
    x0, y0, h0 = road.pose(1000.0)
    x1, y1, h1 = road.pose(1010.0)
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(10, abs=0.02)
    xr, yr, _ = road.pose(1000.0, 3.0)  # d dương phải nằm bên phải hướng đi
    assert (xr - x0) * math.cos(h0) - (yr - y0) * math.sin(h0) == pytest.approx(3)


def test_lane_keeping_through_curves():
    world, adas = make(2)
    worst = []
    run(world, adas, 90, each=lambda: worst.append(abs(world.ego.d - lane_center(1))))
    assert world.ego.s > 900 and max(abs(world.road.k)) > 1 / 700
    assert max(worst) < 0.25 and adas.stats["ldw"] == 0


def test_acc_obeys_sign_and_follows_lead():
    world, adas = make(2)
    world.next_sign = 1e9
    from sim.world import Sign
    world.signs = [Sign(120, 40)]
    run(world, adas, 25)
    assert adas.limit == 40 and world.ego.v * KMH == pytest.approx(40, abs=1.5)
    world.traffic.append(Body("car", world.ego.s + 60, 0.0, v=25 / KMH, v0=25 / KMH, lane=1, cooldown=1e9))
    run(world, adas, 30)
    lead, gap = world.ahead(world.ego)
    assert world.ego.v * KMH == pytest.approx(25, abs=1.5) and 8 < gap < 25 and world.collisions == 0


def test_signal_with_lane_assist_changes_lane_only_when_free():
    world, adas = make(2)
    beside = Body("car", world.ego.s, lane_center(0), v=world.ego.v, v0=1e9, lane=0)
    world.traffic.append(beside)
    adas.toggle_signal("left")

    def pin():
        beside.s, beside.v = world.ego.s, world.ego.v
    run(world, adas, 4, each=pin)
    assert adas.blocked and world.ego.lane == 1
    world.traffic.clear()
    run(world, adas, 7)
    assert world.ego.lane == 0 and abs(world.ego.d - lane_center(0)) < 0.2
    assert adas.signal is None and adas.stats["ldw"] == 0


@pytest.mark.parametrize("signal,warnings", [(None, True), ("right", False)])
def test_manual_departure_warns_unless_signalling(signal, warnings):
    world, adas = make(1)
    if signal:
        adas.toggle_signal(signal)
    run(world, adas, 3.0, Driver(throttle=0.3, steer=0.12))
    assert world.ego.d > LANE_W / 2 - world.ego.width / 2
    assert (adas.stats["ldw"] > 0) == warnings


@pytest.mark.parametrize("speed", [40, 60, 75])
def test_aeb_stops_for_obstacle_and_pedestrian(speed):
    for event in ("add_obstacle", "add_pedestrian"):
        world, adas = make(1)
        world.ego.v = speed / KMH
        getattr(world, event)()
        run(world, adas, 9, Driver(throttle=0.25))
        assert world.collisions == 0 and adas.stats["aeb"] >= 1, event


def test_without_aeb_obstacle_is_hit():
    world, adas = make(1)
    adas.aeb = False
    world.add_obstacle()
    run(world, adas, 8, Driver(throttle=0.4))
    assert world.collisions == 1


def test_autopilot_goes_around_obstacle():
    world, adas = make(3)
    b = world.add_obstacle(90)
    run(world, adas, 15)
    assert world.ego.s > b.s + 10 and world.collisions == 0 and adas.stats["changes"] >= 1


@pytest.mark.parametrize("seed", range(4))
def test_autopilot_in_traffic(seed):
    world, adas = make(3, density=16, events=True, seed=seed)
    worst = []
    run(world, adas, 120, each=lambda: worst.append(abs(world.ego.d)))
    assert world.collisions == 0 and world.ego.s > 900 and max(worst) < EDGE


def test_idm_equilibrium():
    assert idm(20, 20) == pytest.approx(0)
    assert idm(10, 20, 5, 10) < 0 < idm(10, 20, 80, 12)


def test_adaptive_beam_never_dazzles_other_drivers():
    """Khi chiếu xa, mọi góc của mọi xe trong tầm phải nằm trong vùng đã tắt, kể cả lúc vào cua và chuyển làn."""
    world, adas = make(3, density=16, events=True, seed=4)
    adas.dark = True
    seen = {"high": 0, "low": 0}

    def check():
        ego = world.ego
        adas._headlights(world)  # tính lại đúng tại thời điểm so sánh, vì xe vừa đi thêm một bước
        seen["high" if adas.high_beam else "low"] += 1
        assert not (adas.high_beam and world.road.lit(ego.s))
        assert len(adas.beam_masks) <= adas.MAX_MASKS
        if not adas.high_beam or world.crash_time:
            return
        x0, y0, h = world.road.pose(ego.s, ego.d)
        h += ego.psi
        x0, y0 = x0 + math.sin(h) * ego.length / 2, y0 + math.cos(h) * ego.length / 2
        for b in world.traffic + world.oncoming:
            if b.kind in ("person", "barrier") or not 3 < b.s - ego.s < 290:
                continue
            for ds in (-b.length / 2, 0, b.length / 2):
                for dd in (-b.width / 2, b.width / 2):
                    x, y, _ = world.road.pose(b.s + ds, b.d + dd)
                    angle = math.atan2(x - x0, y - y0) - h
                    angle = (angle + math.pi) % (2 * math.pi) - math.pi
                    if abs(angle) < math.pi / 2:
                        assert any(low <= angle <= high for low, high in adas.beam_masks)
    run(world, adas, 150, each=check)
    assert seen["high"] > 300 and seen["low"] > 300


def test_high_beam_conditions():
    world, adas = make(2)
    while world.road.lit(world.ego.s):
        world.step(*adas.update(world, Driver(), DT), DT)
    run(world, adas, 1)
    assert not adas.high_beam            # ban ngày
    adas.dark = True
    run(world, adas, 1)
    assert adas.high_beam and not world.road.lit(world.ego.s)
    adas.toggle("ahb")
    run(world, adas, 0.1)
    assert not adas.high_beam and adas.beam_reason == "AHB tắt"
    adas.toggle("ahb")
    world.ego.v = 20 / KMH
    adas.update(world, Driver(), DT)
    assert not adas.high_beam and adas.beam_reason == "xe chạy chậm"


@pytest.mark.parametrize("gap_factor", [1.0, 1.4])  # khô, mưa
@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_passes_with_adas_and_fails_without(name, gap_factor):
    result = {}
    for no_adas in (False, True):
        trial = SCENARIOS[name](no_adas=no_adas)
        world, adas = trial.start(), Adas(CFG)
        adas.time_gap *= gap_factor
        trial.prepare(adas)
        while not trial.done:
            world.step(*adas.update(world, trial.driver(world, adas) or Driver(), 1 / 60), 1 / 60)
            trial.step(world, adas, 1 / 60)
            assert trial.time < 60
        assert trial.rows(world, adas)
        result[no_adas] = trial.passed
    assert result == {False: True, True: False}


def test_timeout_is_not_a_pass():
    trial = SCENARIOS["overtake"]()
    trial.limit_time = 3.0
    world, adas = trial.start(), Adas(CFG)
    trial.prepare(adas)
    while not trial.done:
        world.step(*adas.update(world, Driver(), DT), DT)
        trial.step(world, adas, DT)
    assert not trial.passed
