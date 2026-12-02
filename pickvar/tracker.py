"""Theo dõi bóng: Kalman 2D + cổng liên kết + lọc vật đứng yên + nội suy khi mất bóng."""
from __future__ import annotations
import math

import numpy as np


class Kalman2D:
    """Trạng thái [x, y, vx, vy], đơn vị pixel & frame (dt = 1)."""

    def __init__(self, x, y, q=4.0, r=2.0):
        self.s = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.diag([r * r, r * r, 400.0, 400.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Q = q * np.array([[.25, 0, .5, 0], [0, .25, 0, .5], [.5, 0, 1, 0], [0, .5, 0, 1]], float)
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.R = np.eye(2) * r * r

    def predict(self):
        self.s = self.F @ self.s
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.s[:2].copy()

    def update(self, z):
        z = np.asarray(z, float)
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ (z - self.Hm @ self.s)
        self.P = (np.eye(4) - K @ self.Hm) @ self.P

    @property
    def pos(self):
        return self.s[:2].copy()


class BallTracker:
    """Gọi update(frame_idx, detections) cho từng frame. detections = [(cx, cy, conf), ...]."""

    def __init__(self, gate_px=80, max_missed=10, static_thresh=25, q=4.0, r=2.0, cell=8, **_):
        self.gate_px, self.max_missed, self.static_thresh = gate_px, max_missed, static_thresh
        self.q, self.r, self.cell = q, r, cell
        self.kf: Kalman2D | None = None
        self.missed = 0
        self.seg = 0
        self._static: dict[tuple[int, int], int] = {}

    def _is_static(self, x, y) -> bool:
        k = (int(x // self.cell), int(y // self.cell))
        self._static[k] = self._static.get(k, 0) + 1
        return self._static[k] > self.static_thresh

    def update(self, f: int, dets):
        dets = [d for d in dets if not self._is_static(d[0], d[1])]
        if self.kf is None:
            if not dets:
                return None
            return self._start(f, max(dets, key=lambda d: d[2]))
        px, py = self.kf.predict()
        gate = self.gate_px * (1 + 0.5 * self.missed)
        best, best_cost = None, math.inf
        for (x, y, c) in dets:
            d = math.hypot(x - px, y - py)
            if d <= gate:
                cost = d / gate - 0.5 * c
                if cost < best_cost:
                    best, best_cost = (x, y, c), cost
        if best is not None:
            self.kf.update(best[:2])
            self.missed = 0
            return {"f": f, "x": best[0], "y": best[1], "conf": best[2], "state": "det", "seg": self.seg}
        self.missed += 1
        if self.missed > self.max_missed:
            self.kf, self.missed = None, 0
            if dets:
                return self._start(f, max(dets, key=lambda d: d[2]))
            return None
        x, y = self.kf.pos
        return {"f": f, "x": float(x), "y": float(y), "conf": 0.0, "state": "pred", "seg": self.seg}

    def _start(self, f, d):
        self.kf = Kalman2D(d[0], d[1], self.q, self.r)
        self.missed = 0
        self.seg += 1
        return {"f": f, "x": d[0], "y": d[1], "conf": d[2], "state": "det", "seg": self.seg}


def finalize_track(obs: list[dict], max_interp=8, min_seg_len=4) -> list[dict]:
    """Làm sạch track: thay đoạn 'pred' bằng nội suy tuyến tính giữa 2 detection (nếu đủ ngắn),
    bỏ phần dự đoán không có neo, bỏ đoạn quá ngắn (nhiễu)."""
    obs = sorted(obs, key=lambda o: o["f"])
    out: list[dict] = []
    i, n = 0, len(obs)
    while i < n:
        o = obs[i]
        if o["state"] == "det":
            out.append(dict(o))
            i += 1
            continue
        j = i
        while j < n and obs[j]["state"] == "pred" and obs[j]["seg"] == o["seg"]:
            j += 1
        prev = out[-1] if out and out[-1]["seg"] == o["seg"] else None
        nxt = obs[j] if j < n and obs[j]["state"] == "det" and obs[j]["seg"] == o["seg"] else None
        gap = j - i
        if prev is not None and nxt is not None and gap <= max_interp:
            for k in range(gap):
                a = (k + 1) / (gap + 1)
                out.append({"f": obs[i + k]["f"], "x": prev["x"] * (1 - a) + nxt["x"] * a,
                            "y": prev["y"] * (1 - a) + nxt["y"] * a, "conf": 0.0,
                            "state": "interp", "seg": o["seg"]})
        i = j
    # bỏ đoạn ngắn
    cleaned, run = [], []

    def flush():
        if len(run) >= min_seg_len:
            cleaned.extend(run)
        run.clear()

    for o in out:
        if run and (o["seg"] != run[-1]["seg"] or o["f"] - run[-1]["f"] > 1):
            flush()
        run.append(o)
    flush()
    for o in cleaned:
        o["x"], o["y"] = round(float(o["x"]), 2), round(float(o["y"]), 2)
        o["conf"] = round(float(o["conf"]), 3)
    return cleaned
