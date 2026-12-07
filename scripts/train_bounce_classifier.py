"""Huấn luyện HistGradientBoostingClassifier lọc bounce từ result.json và CSV ground-truth."""
import argparse
import csv
import json
import pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from pickvar.bounce_classifier import extract_bounce_features


def load_gt_frames(csv_path: Path) -> list[int]:
    frames = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("type", "bounce") == "bounce":
                frames.append(int(round(float(row["frame"]))))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="Cặp result.json:gt.csv")
    ap.add_argument("--tol-frames", type=int, default=4, help="Sai số frame khớp nhãn thật")
    ap.add_argument("--out", default="models/bounce_clf.pkl")
    args = ap.parse_args()

    X, y = [], []
    for pair in args.pairs:
        res_p, gt_p = pair.split(":", 1)
        data = json.loads(Path(res_p).read_text(encoding="utf-8"))
        gt_frames = load_gt_frames(Path(gt_p))

        ball = data.get("ball", [])
        players = {int(k): v for k, v in data.get("players", {}).items()}
        fps = float(data.get("fps", 30.0))
        events = data.get("events", [])
        hits = [e for e in events if e.get("type") == "hit"]

        for ev in events:
            if ev.get("type") != "bounce":
                continue
            label = 1 if any(abs(ev["frame"] - gf) <= args.tol_frames for gf in gt_frames) else 0
            X.append(extract_bounce_features(ev, ball, players, hits, fps))
            y.append(label)

    X, y = np.array(X, dtype=float), np.array(y, dtype=int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.08, random_state=42)
    clf.fit(X_tr, y_tr)
    print(classification_report(y_te, clf.predict(X_te), target_names=["nhiễu", "bounce_thật"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(clf, f)
    print(f"Đã lưu model tại {args.out}")


if __name__ == "__main__":
    main()