"""Fine-tune YOLO11n nhận diện biển báo trên Kaggle/Colab (cần GPU).

    python train_signs.py --data /kaggle/input/<ten-dataset>
    python train_signs.py --data ... --weights best.pt     # train tiếp khi có thêm dữ liệu
    python train_signs.py --data ... --resume last.pt      # chạy tiếp khi bị ngắt giữa chừng
"""
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def local_yaml(data_dir, work):
    """Ghi lại signs.yaml với đường dẫn tuyệt đối (ổ input của Kaggle chỉ đọc)."""
    found = sorted(Path(data_dir).rglob("signs.yaml"))
    if len(found) != 1:
        raise SystemExit(f"Cần đúng một signs.yaml trong {data_dir}, tìm thấy {len(found)}")
    data = yaml.safe_load(found[0].read_text(encoding="utf-8"))
    data["path"] = found[0].parent.resolve().as_posix()
    out = Path(work) / "signs_local.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out, data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--resume")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("CẢNH BÁO: không thấy GPU. Hãy bật GPU trong phần cài đặt notebook.")
    path, data = local_yaml(args.data, ".")
    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
    else:
        model = YOLO(args.weights)
        model.train(
            data=str(path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
            patience=25, project=str(Path("runs").resolve()), name="signs",
            fliplr=0.0,   # lật ngang làm ngược chữ số
            degrees=5.0,  # biển hơi nghiêng
        )
    best = YOLO(model.trainer.best)
    metrics = best.val(data=str(path), split="test" if "test" in data else "val", imgsz=args.imgsz, device=device)
    print(f"mAP50 = {metrics.box.map50:.3f} | mAP50-95 = {metrics.box.map:.3f}")
    print(f"Tải file này về và đặt vào models/signs_best.pt: {model.trainer.best}")
