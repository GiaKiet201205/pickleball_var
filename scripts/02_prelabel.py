"""Bước 2 (tuỳ chọn nhưng nên làm): Gán nhãn tự động bằng model có sẵn để đỡ phải click từng ảnh.
 - Lần đầu: dùng yolo11s COCO (class 32 = sports ball).
 - Về sau (vòng lặp): dùng chính model bóng đã train:
       python scripts/02_prelabel.py --cam top --model models/ball_best.pt --classes 0 --force
Kết quả ghi vào data/prelabels/<cam>/ ; công cụ 03_label_ball.py sẽ hiển thị để bạn sửa/duyệt.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pickvar.config import load_config, path_of, cams_of, ensure_dirs, resolve


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="all")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--classes", type=int, nargs="+", default=[32])
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=cfg["train"]["imgsz"])
    ap.add_argument("--device", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    mp = resolve(a.model) if (resolve(a.model)).exists() else a.model
    model = YOLO(str(mp))
    from tqdm import tqdm
    for cam in (cams_of(cfg) if a.cam == "all" else [a.cam]):
        frames_dir, out_dir = path_of(cfg, "frames") / cam, path_of(cfg, "prelabels") / cam
        imgs = sorted(frames_dir.glob("*.jpg"))
        todo = [p for p in imgs if a.force or not (out_dir / f"{p.stem}.txt").exists()]
        print(f"[{cam}] {len(todo)}/{len(imgs)} ảnh cần pre-label")
        kw = dict(imgsz=a.imgsz, conf=a.conf, classes=a.classes, verbose=False, stream=True)
        if a.device:
            kw["device"] = a.device
        found = 0
        for p, r in zip(todo, tqdm(model.predict([str(p) for p in todo], **kw), total=len(todo))):
            lines = []
            for xywhn, c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                lines.append("0 {:.6f} {:.6f} {:.6f} {:.6f} {:.4f}".format(*xywhn, c))
            (out_dir / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            found += bool(lines)
        print(f"    -> {found}/{len(todo)} ảnh có ứng viên bóng")


if __name__ == "__main__":
    main()
