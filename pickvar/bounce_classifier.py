"""Bộ phân loại ML nhỏ (Gradient Boosting) lọc các pha bounce báo nhầm từ luật."""
from pathlib import Path
import pickle
import numpy as np

FEATURE_NAMES = [
    "turn_deg",
    "speed_in",
    "speed_out",
    "speed_ratio",
    "vy_in",
    "vy_out",
    "vy_drop",
    "near_hit",
    "min_hit_gap_s",
    "min_player_dist_px",
    "det_ratio_win",
]


def extract_bounce_features(ev: dict, ball: list[dict], players: dict, hits: list[dict], fps: float) -> list[float]:
    f_ev = float(ev.get("frame_exact", ev.get("frame", 0)))
    feats = ev.get("features") or {}

    turn_deg = float(feats.get("turn_deg", 0.0))
    speed_in = float(feats.get("speed_in", 0.0))
    speed_out = float(feats.get("speed_out", 0.0))
    speed_ratio = float(feats.get("speed_ratio", 1.0))
    vy_in = float(feats.get("vy_in", 0.0))
    vy_out = float(feats.get("vy_out", 0.0))
    vy_drop = vy_in - vy_out
    near_hit = 1.0 if ev.get("near_hit") else 0.0

    # Khoảng cách thời gian tới cú đánh vợt gần nhất
    if hits:
        min_hit_gap_s = min(abs(f_ev - float(h["frame_exact"])) for h in hits) / max(fps, 1.0)
    else:
        min_hit_gap_s = 5.0

    # Khoảng cách pixel tới người chơi gần nhất quanh frame chạm đất
    min_player_dist = 999.0
    if players and "image_xy" in ev:
        bx, by = ev["image_xy"]
        f_round = int(round(f_ev))
        for kf in range(f_round - 1, f_round + 2):
            for p in players.get(kf, []):
                x1, y1, x2, y2 = p["bbox"]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                d = float(np.hypot(bx - cx, by - cy))
                if d < min_player_dist:
                    min_player_dist = d

    # Tỉ lệ điểm thật (det) trong cửa sổ +-3 frame
    f_int = int(round(f_ev))
    win_pts = [b for b in ball if abs(b["f"] - f_int) <= 3]
    det_ratio = sum(1 for b in win_pts if b.get("state") == "det") / max(len(win_pts), 1)

    return [
        turn_deg, speed_in, speed_out, speed_ratio,
        vy_in, vy_out, vy_drop, near_hit,
        min_hit_gap_s, min_player_dist, det_ratio,
    ]


def filter_bounces_with_ml(bounces, ball, players, hits, fps, model_path="models/bounce_clf.pkl", threshold=0.50):
    path = Path(model_path)
    if not bounces or not path.exists():
        return bounces

    with open(path, "rb") as f:
        model = pickle.load(f)

    X = np.array([extract_bounce_features(b, ball, players, hits, fps) for b in bounces], dtype=float)
    probs = model.predict_proba(X)[:, 1]
    kept = []
    for b, prob in zip(bounces, probs):
        b["ml_score"] = round(float(prob), 3)
        if prob >= threshold:
            kept.append(b)
    return kept