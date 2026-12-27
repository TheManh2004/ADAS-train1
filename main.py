"""Chạy ADAS trên video dashcam, webcam hoặc vùng màn hình (YouTube). Xem README.md để biết phím điều khiển."""
import argparse
import time
from pathlib import Path

import cv2
import yaml

from adas.detector import VehicleDetector
from adas.fcw import ForwardCollisionWarning
from adas.hud import Beeper, Hud
from adas.ldw import LaneDepartureWarning, make_corridor
from adas.tsr import TrafficSignRecognizer
from adas.vehicle import SimulatedVehicle

ROOT = Path(__file__).resolve().parent


def build_alerts(fcw_level, departing, over, limit):
    alerts = []
    if fcw_level:
        alerts.append((fcw_level, "PHANH! NGUY CƠ VA CHẠM" if fcw_level == 2 else "Chú ý xe phía trước"))
    if departing:
        alerts.append((2, f"LỆCH LÀN {'TRÁI' if departing == 'left' else 'PHẢI'}"))
    if over:
        alerts.append((1, f"Quá tốc độ, giới hạn {limit} km/h"))
    return alerts


def save_jpg(path, image):
    """imencode + write_bytes để đường dẫn có dấu tiếng Việt vẫn ghi được."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())


def save_snapshot(name, t, raw, hud, root=ROOT):
    """Lưu ảnh gốc để gán nhãn và ảnh có HUD để xem. Tên theo quy ước của prepare_dataset.py."""
    file = f"{name}__{int(t * 1000):08d}.jpg"
    save_jpg(root / "data/raw/images" / file, raw)
    save_jpg(root / "output/snapshots" / file, hud)
    print(f"[{t:7.2f}s] Đã chụp: data/raw/images/{file} và output/snapshots/{file}")


WINDOW = "ADAS HUD"
# Phím mũi tên (mã của waitKeyEx trên Windows) dùng được cả khi đang bật bộ gõ tiếng Việt.
KEYS = {0x250000: "left", 0x270000: "right", 0x260000: "faster", 0x280000: "slower",
        ord("a"): "left", ord("d"): "right", ord("w"): "faster", ord("s"): "slower",
        ord("c"): "acc", ord("p"): "snapshot", ord(" "): "pause", ord("q"): "quit", 27: "quit"}


def read_key(wait_ms):
    key = cv2.waitKeyEx(wait_ms)
    return KEYS.get(key + 32 if ord("A") <= key <= ord("Z") else key)  # CapsLock cũng nhận


def handle_action(action, car, snapshot):
    """Trả về False khi người dùng muốn thoát."""
    if action == "quit":
        return False
    if action in ("left", "right"):
        car.toggle_signal(action)
    elif action in ("faster", "slower"):
        car.change_speed(5 if action == "faster" else -5)
    elif action == "acc":
        car.acc = not car.acc
    elif action == "snapshot":
        snapshot()
    elif action == "pause":
        while (again := read_key(50)) != "pause":
            if again == "quit":
                return False
            if again == "snapshot":
                snapshot()
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="đường dẫn video, số thứ tự webcam (0), hoặc 'screen' để đọc màn hình")
    ap.add_argument("--config", default=ROOT / "config.yaml")
    ap.add_argument("--save", help="lưu kết quả ra file .mp4")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ")
    ap.add_argument("--mute", action="store_true", help="tắt âm báo")
    ap.add_argument("--acc", action="store_true", help="bật ACC ngay từ đầu")
    ap.add_argument("--start", type=float, default=0, help="bắt đầu từ giây thứ mấy")
    ap.add_argument("--seconds", type=float, help="chỉ xử lý bấy nhiêu giây video")
    ap.add_argument("--region", help="vùng màn hình trái,trên,rộng,cao; bỏ trống để chọn bằng chuột")
    ap.add_argument("--horizon", type=float, help="ghi đè camera.horizon_ratio")
    ap.add_argument("--center", type=float, help="ghi đè camera.center_ratio")
    ap.add_argument("--hood", type=float, help="ghi đè camera.hood_ratio")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("center", "horizon", "hood"):
        if getattr(args, key) is not None:
            cfg["camera"][f"{key}_ratio"] = getattr(args, key)
    screen = args.source == "screen"
    live = screen or args.source.isdigit()
    if screen:
        from adas.screen import ScreenSource, place_window
        cap, video_fps = ScreenSource(tuple(map(int, args.region.split(","))) if args.region else None), 15.0
    else:
        cap = cv2.VideoCapture(int(args.source) if live else args.source)
        if not cap.isOpened():
            raise SystemExit(f"Không mở được nguồn video: {args.source}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Mỗi lần chạy trực tiếp là một nguồn riêng khi chia train/val/test.
    name = f"{'screen' if screen else 'cam'}-{time.strftime('%Y%m%d-%H%M%S')}" if live else Path(args.source).stem
    if args.start and not live:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    detector = VehicleDetector(cfg["vehicles"], ROOT)
    fcw = ForwardCollisionWarning(cfg["fcw"], cfg["camera"])
    ldw = LaneDepartureWarning(cfg["ldw"], cfg["camera"])
    tsr = TrafficSignRecognizer(cfg["signs"], ROOT)
    car = SimulatedVehicle(cfg["vehicle"])
    car.acc = args.acc
    hud, beeper = Hud(cfg["camera"]), Beeper(not args.mute)
    print(f"Model xe: {detector.source} | TSR: {'bật' if tsr.enabled else 'tắt (chưa có ' + cfg['signs']['model'] + ')'}")

    writer, last_t, index, fps, active = None, None, 0, 0.0, set()
    started = time.perf_counter()
    try:
        while True:
            tick = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            # Video dùng thời gian của video, để TTC đúng cả khi máy xử lý chậm.
            t = tick - started if live else args.start + index / video_fps
            if args.seconds and t - (0 if live else args.start) >= args.seconds:
                break
            index += 1
            dt = 0.0 if last_t is None else t - last_t
            last_t = t
            raw = frame.copy()  # giữ độ phân giải gốc cho ảnh chụp
            if frame.shape[1] != cfg["video"]["width"]:
                scale = cfg["video"]["width"] / frame.shape[1]
                frame = cv2.resize(frame, (cfg["video"]["width"], round(frame.shape[0] * scale / 2) * 2))
            size = (frame.shape[1], frame.shape[0])

            tracks = detector(frame)
            limit = tsr.update(frame, t)
            lane = ldw.update(frame, car.speed, car.signal)
            threats, lead, ttc, level = fcw.update(tracks, t, size, make_corridor(lane, size, cfg["camera"]))
            car.step(dt, limit, lead.distance if lead else None, level == 2)

            alerts = build_alerts(level, lane.departing, car.overspeed(limit), limit)
            beeper.play(max((a[0] for a in alerts), default=0))
            texts = {a[1] for a in alerts}
            for text in texts - active:
                print(f"[{t:7.2f}s] {text}" + (f" (TTC {ttc:.1f}s)" if ttc < 10 else ""))
            active = texts

            out = hud.draw(frame, t, lane, threats, lead, ttc, level, tsr.boxes, limit, tsr.enabled, car, alerts, fps)
            if args.save:
                if writer is None:
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, size)
                    if not writer.isOpened():
                        raise SystemExit(f"Không ghi được file: {args.save}")
                writer.write(out)
            if not args.no_show:
                cv2.imshow(WINDOW, out)
                if index == 1:
                    def on_mouse(event, x, y, flags, _):
                        if event == cv2.EVENT_LBUTTONDOWN:
                            handle_action(hud.button_at(x, y, size), car, None)
                    cv2.setMouseCallback(WINDOW, on_mouse)
                    if screen and not place_window(WINDOW, cap):
                        print("Hãy kéo cửa sổ ADAS ra ngoài vùng video, nếu không nó sẽ bị quay lại.")
                spent = time.perf_counter() - tick
                wait = 1 if live else max(1, int((1 / video_fps - spent) * 1000))
                if not handle_action(read_key(wait), car, lambda: save_snapshot(name, t, raw, out)):
                    break
            now = 1 / max(time.perf_counter() - tick, 1e-6)
            fps = now if fps == 0 else 0.9 * fps + 0.1 * now
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    total = time.perf_counter() - started
    print(f"Xong {index} khung hình, trung bình {index / total:.1f} FPS")


if __name__ == "__main__":
    main()
