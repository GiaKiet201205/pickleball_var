"""Mô hình sân pickleball, ma trận Homography, phán quyết IN/OUT, vùng Kitchen (NVZ)."""
from __future__ import annotations
import json
from pathlib import Path

import cv2
import numpy as np

FT = 0.3048
COURT_W = 20 * FT            # 6.096 m
COURT_L = 44 * FT            # 13.411 m
NET_Y = COURT_L / 2          # 6.706 m
NVZ_DEPTH = 7 * FT           # 2.134 m
NVZ_Y0 = NET_Y - NVZ_DEPTH   # 4.572 m
NVZ_Y1 = NET_Y + NVZ_DEPTH   # 8.839 m
CENTER_X = COURT_W / 2

# 14 điểm mốc có thể click (mép NGOÀI của vạch). Chỉ cần click >= 4 điểm nhìn thấy rõ.
LANDMARKS = [
    dict(id=1,  name="corner_A_left",   xy=(0.0, 0.0),            desc="Góc ngoài baseline A - biên TRÁI"),
    dict(id=2,  name="corner_A_right",  xy=(COURT_W, 0.0),        desc="Góc ngoài baseline A - biên PHẢI"),
    dict(id=3,  name="corner_B_right",  xy=(COURT_W, COURT_L),    desc="Góc ngoài baseline B - biên PHẢI"),
    dict(id=4,  name="corner_B_left",   xy=(0.0, COURT_L),        desc="Góc ngoài baseline B - biên TRÁI"),
    dict(id=5,  name="nvz_A_left",      xy=(0.0, NVZ_Y0),         desc="Vạch kitchen phía A cắt biên TRÁI"),
    dict(id=6,  name="nvz_A_right",     xy=(COURT_W, NVZ_Y0),     desc="Vạch kitchen phía A cắt biên PHẢI"),
    dict(id=7,  name="nvz_B_left",      xy=(0.0, NVZ_Y1),         desc="Vạch kitchen phía B cắt biên TRÁI"),
    dict(id=8,  name="nvz_B_right",     xy=(COURT_W, NVZ_Y1),     desc="Vạch kitchen phía B cắt biên PHẢI"),
    dict(id=9,  name="net_left",        xy=(0.0, NET_Y),          desc="Chỗ lưới cắt biên TRÁI (dưới chân lưới)"),
    dict(id=10, name="net_right",       xy=(COURT_W, NET_Y),      desc="Chỗ lưới cắt biên PHẢI (dưới chân lưới)"),
    dict(id=11, name="center_A_base",   xy=(CENTER_X, 0.0),       desc="Vạch giữa chạm baseline A"),
    dict(id=12, name="center_B_base",   xy=(CENTER_X, COURT_L),   desc="Vạch giữa chạm baseline B"),
    dict(id=13, name="center_A_nvz",    xy=(CENTER_X, NVZ_Y0),    desc="Vạch giữa chạm vạch kitchen phía A"),
    dict(id=14, name="center_B_nvz",    xy=(CENTER_X, NVZ_Y1),    desc="Vạch giữa chạm vạch kitchen phía B"),
]


def court_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    W, L, N, A, B, C = COURT_W, COURT_L, NET_Y, NVZ_Y0, NVZ_Y1, CENTER_X
    return [((0, 0), (W, 0)), ((W, 0), (W, L)), ((W, L), (0, L)), ((0, L), (0, 0)),
            ((0, N), (W, N)), ((0, A), (W, A)), ((0, B), (W, B)),
            ((C, 0), (C, A)), ((C, B), (C, L))]


class CourtHomography:
    """H: ảnh (pixel) -> sân (mét)."""

    def __init__(self, H: np.ndarray, meta: dict | None = None):
        self.H = np.asarray(H, dtype=np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self.meta = meta or {}

    # ----- chuyển đổi -----
    @staticmethod
    def _apply(M, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, M).reshape(-1, 2)

    def image_to_court(self, pts):
        return self._apply(self.H, pts)

    def court_to_image(self, pts):
        return self._apply(self.Hinv, pts)

    # ----- lưu / đọc -----
    def save(self, path):
        data = dict(self.meta)
        data["H_image_to_court"] = self.H.tolist()
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(data["H_image_to_court"]), meta={k: v for k, v in data.items() if k != "H_image_to_court"})


def fit_homography(image_pts, court_pts) -> tuple[CourtHomography, np.ndarray]:
    """Tính H từ >= 4 cặp điểm. Trả về (H, sai số từng điểm tính bằng cm)."""
    img = np.asarray(image_pts, dtype=np.float64)
    crt = np.asarray(court_pts, dtype=np.float64)
    if len(img) < 4:
        raise ValueError("Cần ít nhất 4 điểm.")
    H, _ = cv2.findHomography(img, crt, method=0)
    if H is None:
        raise RuntimeError("Không tính được Homography (các điểm có thẳng hàng không?)")
    ch = CourtHomography(H)
    err_cm = np.linalg.norm(ch.image_to_court(img) - crt, axis=1) * 100.0
    return ch, err_cm


def signed_distance_in_court(x: float, y: float) -> float:
    """Khoảng cách (m) từ (x,y) tới biên sân: dương = bên trong, âm = bên ngoài."""
    dx = max(-x, x - COURT_W)
    dy = max(-y, y - COURT_L)
    if dx <= 0 and dy <= 0:
        return float(min(-dx, -dy))
    return -float(np.hypot(max(dx, 0.0), max(dy, 0.0)))


def line_call(court_xy, contact_radius=0.02, close_band=0.04) -> dict:
    """Phán quyết IN/OUT cho điểm chạm đất. Bóng chạm vạch (kể cả mép) = IN."""
    x, y = float(court_xy[0]), float(court_xy[1])
    d = signed_distance_in_court(x, y)
    eff = d + contact_radius
    return {
        "court_xy": [round(x, 3), round(y, 3)],
        "signed_dist_m": round(d, 3),
        "verdict": "IN" if eff >= 0 else "OUT",
        "close_call": bool(abs(eff) < close_band),
    }


def nvz_contact(x: float, y: float, margin: float = 0.0) -> bool:
    """Điểm (x,y) trên sân có nằm trong vùng Kitchen (kể cả vạch) không."""
    return (-margin <= x <= COURT_W + margin) and (NVZ_Y0 - margin <= y <= NVZ_Y1 + margin)


def draw_court_on_image(img, ch: CourtHomography, color=(0, 255, 255), thickness=2, samples=24):
    for (x0, y0), (x1, y1) in court_segments():
        t = np.linspace(0, 1, samples)[:, None]
        pts = np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t
        px = ch.court_to_image(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [px], False, color, thickness, cv2.LINE_AA)
    return img


def render_court_map(bounces: list[dict] | None = None, px_per_m: float = 50, margin_m: float = 1.2,
                     number_landmarks: bool = False, highlight_id: int | None = None):
    """Vẽ bản đồ sân 2D (nhìn từ trên). bounces: list dict có court_xy + verdict (+ close_call)."""
    w = int((COURT_W + 2 * margin_m) * px_per_m)
    h = int((COURT_L + 2 * margin_m) * px_per_m)
    img = np.full((h, w, 3), (60, 130, 60), np.uint8)

    def mp(x, y):  # sân -> pixel (Y=0 ở dưới cùng để giống đứng ở baseline A nhìn lên)
        return int((x + margin_m) * px_per_m), int(h - (y + margin_m) * px_per_m)

    # vùng kitchen
    cv2.rectangle(img, mp(0, NVZ_Y0), mp(COURT_W, NVZ_Y1), (80, 150, 200), -1)
    for (a, b) in court_segments():
        thick = 3 if (a[1] == b[1] == NET_Y) else 2
        cv2.line(img, mp(*a), mp(*b), (255, 255, 255), thick, cv2.LINE_AA)
    cv2.putText(img, "A", (w // 2 - 6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, "B", (w // 2 - 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if number_landmarks:
        for lm in LANDMARKS:
            p = mp(*lm["xy"])
            col = (0, 0, 255) if lm["id"] == highlight_id else (0, 255, 255)
            cv2.circle(img, p, 6 if lm["id"] == highlight_id else 4, col, -1)
            cv2.putText(img, str(lm["id"]), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    for b in bounces or []:
        p = mp(*b["court_xy"])
        col = (0, 200, 0) if b.get("verdict") == "IN" else (0, 0, 230)
        cv2.circle(img, p, 7, col, -1)
        cv2.circle(img, p, 9, (255, 255, 255) if not b.get("close_call") else (0, 255, 255), 2)
    return img
