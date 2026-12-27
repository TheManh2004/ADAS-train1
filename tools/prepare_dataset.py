"""Kiểm tra nhãn YOLO và chia train/val/test theo video.

    python tools/prepare_dataset.py data/raw --out data/signs

Đầu vào: data/raw/images/*.jpg và data/raw/labels/*.txt (cùng tên).
Ảnh có .txt rỗng là ảnh nền. Ảnh thiếu hẳn .txt bị bỏ qua vì coi như chưa gán.
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

CLASSES = ["speed_limit_40", "speed_limit_50", "speed_limit_60", "speed_limit_80"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_label(path, n_classes):
    """Trả về (danh sách id lớp, danh sách lỗi)."""
    ids, errors = [], []
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, *box = line.split()
            cls, (x, y, w, h) = int(cls), map(float, box)
        except ValueError:
            errors.append(f"{path.name}:{no} cần đúng 5 số 'lớp x y w h'")
            continue
        if not 0 <= cls < n_classes:
            errors.append(f"{path.name}:{no} lớp {cls} không có trong danh sách")
        elif not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"{path.name}:{no} tọa độ phải nằm trong 0..1")
        else:
            ids.append(cls)
    return ids, errors


def split_groups(groups, val, test, seed=0):
    """Chia nguyên nhóm (video) cho tới khi val/test đủ tỉ lệ ảnh."""
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    total = sum(len(g) for g in groups.values())
    result, i = {"train": [], "val": [], "test": []}, 0
    for part, share in (("val", val), ("test", test)):
        while share > 0 and len(result[part]) < share * total and i < len(names) - 1:
            result[part] += groups[names[i]]
            i += 1
    for name in names[i:]:
        result["train"] += groups[name]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/signs"))
    ap.add_argument("--classes", nargs="+", default=CLASSES, help="tên lớp, đúng thứ tự id khi gán nhãn")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.1)
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} đã có dữ liệu. Chọn --out khác (ví dụ data/signs_v2) để không trộn bản cũ.")
    groups, labels, errors, missing = defaultdict(list), {}, [], 0
    for img in sorted(p for p in (args.raw / "images").glob("*") if p.suffix.lower() in IMAGE_EXT):
        label = args.raw / "labels" / f"{img.stem}.txt"
        if not label.exists():
            missing += 1
            continue
        labels[img], errs = check_label(label, len(args.classes))
        errors += errs
        groups[img.stem.split("__")[0]].append(img)
    if errors:
        raise SystemExit("Nhãn có lỗi, hãy sửa rồi chạy lại:\n  " + "\n  ".join(errors[:30])
                         + (f"\n  ... và {len(errors) - 30} lỗi nữa" if len(errors) > 30 else ""))
    if len(groups) < 2:
        raise SystemExit(f"Cần ảnh đã gán nhãn từ ít nhất 2 video để chia train/val, hiện có {len(groups)}.")

    parts = split_groups(groups, args.val, args.test)
    print(f"{len(labels)} ảnh từ {len(groups)} nguồn, bỏ qua {missing} ảnh chưa có nhãn\n")
    print(f"{'lớp':<20}" + "".join(f"{p:>8}" for p in parts))
    counts = {p: Counter(c for img in imgs for c in labels[img]) for p, imgs in parts.items()}
    for i, name in enumerate(args.classes):
        print(f"{name:<20}" + "".join(f"{counts[p][i]:>8}" for p in parts))
    for part, imgs in parts.items():
        for sub in ("images", "labels"):
            (args.out / sub / part).mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, args.out / "images" / part / img.name)
            shutil.copy2(args.raw / "labels" / f"{img.stem}.txt", args.out / "labels" / part / f"{img.stem}.txt")
    data = {"train": "images/train", "val": "images/val", "names": dict(enumerate(args.classes))}
    if parts["test"]:
        data["test"] = "images/test"
    (args.out / "signs.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for i, name in enumerate(args.classes):
        if not counts["train"][i] or not counts["val"][i]:
            print(f"CẢNH BÁO: {name} thiếu trong train hoặc val, hãy thêm video có biển này")
    print(f"\nĐã tạo {args.out / 'signs.yaml'}")


if __name__ == "__main__":
    main()
