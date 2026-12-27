"""Đổi model YOLO sang OpenVINO để chạy nhanh hơn trên CPU Intel.

    python tools/export_openvino.py                       # model xe
    python tools/export_openvino.py models/signs_best.pt --imgsz 960
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent.parent / "models"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", nargs="?", default=str(MODELS / "yolo11n.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    out = Path(YOLO(args.weights).export(format="openvino", imgsz=args.imgsz))
    dest = MODELS / out.name
    if out.resolve() != dest.resolve():
        shutil.copytree(out, dest, dirs_exist_ok=True)
    print(f"Đã lưu: {dest}")
