"""Build a dedicated overhead dataset from the explicitly reviewed boxes.

Keep the existing train/val split. Training gets full frames and overlapping
half-court crops; validation always uses the original full frames.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT


def main():
    source = ROOT / 'data/player_dataset'
    destination = ROOT / 'data/player_top_dataset'
    reviewed = json.loads((source / 'top_reviewed_boxes.json').read_text())
    for name, boxes in reviewed.items():
        relative = Path(name)
        split = relative.parent.name
        frame = cv2.imread(str(source / relative))
        height, width = frame.shape[:2]
        regions = [(0, height, 'full')]
        if split == 'train':
            regions += [(0, int(height * .6), 'far'), (int(height * .4), height, 'near')]
        for top, bottom, suffix in regions:
            labels = []
            for x1, y1, x2, y2 in boxes:
                a, b = max(top, y1), min(bottom, y2)
                if b - a < .7 * (y2 - y1):
                    continue
                labels.append(f'0 {(x1+x2)/2/width:.6f} {((a+b)/2-top)/(bottom-top):.6f} '
                              f'{(x2-x1)/width:.6f} {(b-a)/(bottom-top):.6f}\n')
            stem = f'{relative.stem}_{suffix}'
            image_path = destination / 'images' / split / f'{stem}.jpg'
            label_path = destination / 'labels' / split / f'{stem}.txt'
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_path), frame[top:bottom])
            label_path.write_text(''.join(labels))
    (destination / 'data.yaml').write_text(yaml.safe_dump({
        'path': str(destination), 'train': 'images/train', 'val': 'images/val',
        'names': {0: 'player'},
    }, sort_keys=False))
    print(destination / 'data.yaml')


if __name__ == '__main__':
    main()
