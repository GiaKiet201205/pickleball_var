"""Train model nhận diện người chơi (1 class 'player') cho cả góc thường và Bird's-eye."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Đường dẫn tới data.yaml của bộ nhãn player")
    ap.add_argument("--model", default="yolo11s.pt", help="Model nền (mặc định yolo11s.pt)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4, help="Để 4 cho GPU 6GB VRAM")
    ap.add_argument('--device', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--name', default='player_det')
    ap.add_argument('--output', default='player_best.pt')
    ap.add_argument('--freeze', type=int, default=0)
    ap.add_argument('--topdown', action='store_true', help='Augment hướng người cho camera trên cao')
    ap.add_argument('--optimizer', default=None)
    ap.add_argument('--lr0', type=float, default=None)
    args = ap.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        freeze=args.freeze,
        optimizer=args.optimizer or ('AdamW' if args.topdown else 'auto'),
        lr0=args.lr0 if args.lr0 is not None else (0.0001 if args.topdown else 0.01),
        warmup_bias_lr=0.0 if args.topdown else 0.1,
        degrees=180.0 if args.topdown else 0.0,
        flipud=0.5 if args.topdown else 0.0,
        scale=0.25 if args.topdown else 0.5,
        mosaic=0.3 if args.topdown else 1.0,
        plots=False,
        patience=25,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=False,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    target = ROOT / "models" / args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    print(f"Đã lưu model người chơi tại: {target}")


if __name__ == "__main__":
    main()
