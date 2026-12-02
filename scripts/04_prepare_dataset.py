"""Bước 4: Gom ảnh đã duyệt thành dataset YOLO (train/val), tách theo KHỐI thời gian để tránh rò rỉ.
Ví dụ:  python scripts/04_prepare_dataset.py                 # gộp cả 2 camera -> data/dataset/ball_all
        python scripts/04_prepare_dataset.py --cams top --name ball_top
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, random, shutil
from collections import defaultdict
from pickvar.config import load_config, path_of, cams_of
from pickvar.video_io import parse_frame_name


def main():
    cfg = load_config()
    dc = cfg["dataset"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", default=cams_of(cfg))
    ap.add_argument("--name", default="ball_all")
    ap.add_argument("--val-ratio", type=float, default=dc["val_ratio"])
    a = ap.parse_args()

    out = path_of(cfg, "datasets") / a.name
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(dc["seed"])
    split = {"train": [], "val": []}
    stats = defaultdict(lambda: [0, 0])  # cam -> [ảnh, ảnh có bóng]
    for cam in a.cams:
        groups = defaultdict(list)
        for lab in sorted((path_of(cfg, "labels") / cam).glob("*.txt")):
            img = path_of(cfg, "frames") / cam / f"{lab.stem}.jpg"
            if not img.exists():
                continue
            stem, idx = parse_frame_name(img.stem)
            groups[(stem, idx // dc["block_frames"])].append((cam, img, lab))
        keys = sorted(groups); rng.shuffle(keys)
        n_val = max(1, round(len(keys) * a.val_ratio)) if len(keys) >= 2 else 0
        for i, k in enumerate(keys):
            split["val" if i < n_val else "train"].extend(groups[k])
        print(f"[{cam}] {sum(len(v) for v in groups.values())} ảnh đã duyệt, {len(keys)} khối -> val {n_val} khối")
    if not split["train"]:
        raise SystemExit("Chưa có ảnh nào được duyệt. Chạy scripts/03_label_ball.py trước.")
    if not split["val"]:
        print("[!] Quá ít dữ liệu để tách val -> dùng tạm train làm val (chỉ để chạy thử, KHÔNG đánh giá được).")
        split["val"] = list(split["train"])
    for part, items in split.items():
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        for cam, img, lab in items:
            shutil.copy2(img, out / "images" / part / f"{cam}__{img.name}")
            shutil.copy2(lab, out / "labels" / part / f"{cam}__{lab.name}")
            stats[cam][0] += 1
            stats[cam][1] += bool(lab.read_text().strip())
    # không ghi 'path:' -> Ultralytics lấy thư mục chứa file yaml => dataset di chuyển/zip thoải mái
    (out / "dataset.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: ball\n", encoding="utf-8")
    print(f"\nDataset: {out}")
    print(f"  train {len(split['train'])} ảnh | val {len(split['val'])} ảnh")
    for cam, (n, pos) in stats.items():
        print(f"  {cam}: {n} ảnh, {pos} có bóng, {n - pos} âm tính")
    print("Bước tiếp:  python scripts/05_train.py --data data/dataset/%s/dataset.yaml" % a.name)


if __name__ == "__main__":
    main()
