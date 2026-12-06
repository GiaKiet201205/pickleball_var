"""Measure player precision/recall against the reviewed overhead labels.

Example: python scripts/11_evaluate_player.py --model models/player_top_best.pt
Validation images come from the same clip as training; this is a regression
check for that view, not evidence of generalization to other courts/cameras.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT
from pickvar.detectors import PoseTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=.3)
    parser.add_argument('--pipeline', action='store_true', help='Include rotated/cropped detection and merging')
    parser.add_argument('--output', default='outputs/player_stability/evaluation.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = (PoseTracker(view='topdown', device='cpu', top_player_model=args.model,
                         top_imgsz=args.imgsz) if args.pipeline else YOLO(args.model))
    source = ROOT / 'data/player_dataset'
    reviewed = json.loads((source / 'top_reviewed_boxes.json').read_text())
    rows = []
    for name, expected in reviewed.items():
        frame = cv2.imread(str(source / name))
        if args.pipeline:
            predicted = np.array([p['bbox'] for p in model.detect(frame) if p['conf'] >= args.conf]).reshape(-1, 4)
        else:
            boxes = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device='cpu', verbose=False)[0].boxes
            predicted = boxes.xyxy.cpu().numpy()
        ious = np.zeros((len(expected), len(predicted)))
        for i, a in enumerate(expected):
            for j, b in enumerate(predicted):
                intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - intersection
                ious[i, j] = intersection / max(union, 1)
        a, b = linear_sum_assignment(-ious)
        true_positive = sum(ious[i, j] >= .5 for i, j in zip(a, b))
        rows.append({'image': name, 'expected': len(expected), 'detected': len(predicted),
                     'matched_iou50': int(true_positive), 'boxes': predicted.tolist()})
    result = {'model': args.model, 'imgsz': args.imgsz, 'confidence': args.conf,
              'pipeline': args.pipeline, 'frames': rows}
    for split in ('train', 'val'):
        selected = [row for row in rows if f'/{split}/' in row['image']]
        gt, pred, tp = (sum(row[key] for row in selected) for key in ('expected', 'detected', 'matched_iou50'))
        result[split] = {'images': len(selected), 'players': gt, 'predictions': pred, 'matched': tp,
                         'recall_iou50': tp / max(gt, 1), 'precision_iou50': tp / max(pred, 1),
                         'all_four_frames': sum(row['matched_iou50'] == 4 for row in selected)}
    target = ROOT / args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({split: result[split] for split in ('train', 'val')}, indent=2))


if __name__ == '__main__':
    main()
