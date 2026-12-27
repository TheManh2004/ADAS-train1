"""Tách khung hình từ video để gán nhãn.

    python tools/extract_frames.py data/videos --out data/raw/images --every 0.5

Tên ảnh có dạng <tên video>__<số khung>.jpg. Đừng đổi tên: prepare_dataset.py
dựa vào phần trước dấu __ để chia train/val/test theo video.
"""
import argparse
from pathlib import Path

import cv2

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".ts"}


def extract(video, out, every, min_sharpness):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Bỏ qua, không mở được: {video}")
        return 0
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) * every))
    index = saved = 0
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if cv2.Laplacian(gray, cv2.CV_64F).var() >= min_sharpness:
                    # imencode + write_bytes để đường dẫn có dấu tiếng Việt vẫn ghi được.
                    data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
                    (out / f"{video.stem}__{index:06d}.jpg").write_bytes(data.tobytes())
                    saved += 1
        index += 1
    cap.release()
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="một video hoặc thư mục chứa video")
    ap.add_argument("--out", type=Path, default=Path("data/raw/images"))
    ap.add_argument("--every", type=float, default=0.5, help="số giây giữa hai ảnh")
    ap.add_argument("--min-sharpness", type=float, default=30, help="bỏ ảnh mờ dưới mức này; 0 là giữ hết")
    args = ap.parse_args()
    videos = [args.source] if args.source.is_file() else sorted(
        p for p in args.source.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"Không có video nào trong {args.source}")
    args.out.mkdir(parents=True, exist_ok=True)
    for v in videos:
        print(f"{v.name}: {extract(v, args.out, args.every, args.min_sharpness)} ảnh")
