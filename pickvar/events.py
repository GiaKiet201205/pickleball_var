"""Phát hiện sự kiện từ quỹ đạo bóng + khung xương người:
   - bóng chạm đất (bounce)       - vợt chạm bóng (hit)
   - nghi lỗi chân vào Kitchen (foot fault candidate)  - phán quyết IN/OUT
   - ghép 2 camera (fusion)
"""
from __future__ import annotations
import bisect
import math

import numpy as np

from .court import CourtHomography, line_call, nvz_contact

WRIST_IDX = {"left": 9, "right": 10}


# ------------------------------------------------------------------ tiện ích
def _segments(ball):
    segs, cur = [], []
    for i, b in enumerate(ball):
        if cur and (b["f"] - ball[cur[-1]]["f"] > 1 or b["seg"] != ball[cur[-1]]["seg"]):
            segs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segs.append(cur)
    return segs


def _nms(cands, key, min_sep):
    kept = []
    for c in sorted(cands, key=key, reverse=True):
        if all(abs(c["frame_exact"] - k["frame_exact"]) >= min_sep for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["frame_exact"])


def _angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


# ------------------------------------------------------------------ bóng chạm đất
def detect_bounces_vertical(ball, fps, win=3, min_vy=1.5, ratio_range=(0.2, 1.4), min_det_frac=0.6):
    """Camera GÓC THƯỜNG: bóng chạm đất = y(ảnh) đạt cực đại (thấp nhất) rồi đổi chiều đi lên.
    Thời điểm chính xác (dưới mức frame) = giao điểm 2 đường thẳng fit trước & sau điểm nảy."""
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        x = np.array([ball[i]["x"] for i in seg], float)
        y = np.array([ball[i]["y"] for i in seg], float)
        isdet = np.array([ball[i]["state"] == "det" for i in seg])
        for i in range(win, len(seg) - win):
            if y[i] < y[i - win:i + win + 1].max():
                continue
            if isdet[i - win:i + win + 1].mean() < min_det_frac:
                continue
            a1, b1 = np.polyfit(f[i - win:i], y[i - win:i], 1)
            a2, b2 = np.polyfit(f[i + 1:i + 1 + win], y[i + 1:i + 1 + win], 1)
            if a1 < min_vy or a2 > -0.3 * min_vy:
                continue
            ratio = -a2 / a1
            if not (ratio_range[0] <= ratio <= ratio_range[1]):
                continue
            ts = (b2 - b1) / (a1 - a2)
            if not (f[i - 1] <= ts <= f[i + 1]):
                ts = f[i]
            cands.append({
                "type": "bounce", "source": "side_vertical",
                "frame": int(round(ts)), "frame_exact": float(ts), "t": float(ts / fps),
                "image_xy": [float(np.interp(ts, f, x)), float(a1 * ts + b1)],
                "confidence": "high" if isdet[i - win:i + win + 1].all() else "medium",
                "features": {"vy_in": round(float(a1), 2), "vy_out": round(float(a2), 2), "ratio": round(float(ratio), 2)},
                "_score": float(a1),
            })
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


def detect_bounces_speed_drop(ball, fps, win=3, ratio_range=(0.45, 0.9), max_angle=25, min_speed=3.0):
    """Camera TRÊN CAO: không thấy độ cao nên chỉ dùng dấu hiệu bóng nảy làm mất tốc độ ngang
    mà hầu như không đổi hướng. Độ tin cậy THẤP - nên ghép với camera góc thường."""
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        p = np.array([[ball[i]["x"], ball[i]["y"]] for i in seg], float)
        for i in range(win, len(seg) - win):
            v_in, v_out = (p[i] - p[i - win]) / win, (p[i + win] - p[i]) / win
            s_in, s_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            if s_in < min_speed:
                continue
            r = s_out / s_in
            if ratio_range[0] <= r <= ratio_range[1] and _angle_deg(v_in, v_out) <= max_angle:
                cands.append({
                    "type": "bounce", "source": "top_speed_drop",
                    "frame": int(f[i]), "frame_exact": float(f[i]), "t": float(f[i] / fps),
                    "image_xy": [float(p[i][0]), float(p[i][1])], "confidence": "low",
                    "features": {"speed_ratio": round(float(r), 2)}, "_score": 1 - r,
                })
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


# ------------------------------------------------------------------ vợt chạm bóng
def direction_changes(ball, win=3, min_angle=30, accel_ratio=1.6, min_speed=3.0):
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        p = np.array([[ball[i]["x"], ball[i]["y"]] for i in seg], float)
        for i in range(win, len(seg) - win):
            v_in, v_out = (p[i] - p[i - win]) / win, (p[i + win] - p[i]) / win
            s_in, s_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            if max(s_in, s_out) < min_speed:
                continue
            ang = _angle_deg(v_in, v_out)
            ratio = s_out / max(s_in, 1e-6)
            if ang >= min_angle or ratio >= accel_ratio:
                cands.append({"frame": int(f[i]), "frame_exact": float(f[i]), "image_xy": [float(p[i][0]), float(p[i][1])],
                              "angle": ang, "ratio": ratio, "_score": ang + 10 * ratio})
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


def _nearest_key(keys: list[int], f: int):
    if not keys:
        return None
    i = bisect.bisect_left(keys, f)
    opts = [keys[j] for j in (i - 1, i) if 0 <= j < len(keys)]
    return min(opts, key=lambda k: abs(k - f))


def assign_hits(cands, players: dict, fps, radius_scale=0.45, max_df=3):
    """Giữ lại các điểm đổi hướng mà có cổ tay người chơi ở gần bóng => vợt chạm bóng."""
    keys = sorted(players.keys())
    hits = []
    for c in cands:
        k = _nearest_key(keys, c["frame"])
        if k is None or abs(k - c["frame"]) > max_df:
            continue
        bx, by = c["image_xy"]
        best = None
        for person in players[k]:
            x1, y1, x2, y2 = person["bbox"]
            R = radius_scale * max(x2 - x1, y2 - y1)
            for side, idx in WRIST_IDX.items():
                kx, ky, kc = person["kpts"][idx]
                if kc < 0.3:
                    continue
                d = math.hypot(kx - bx, ky - by)
                if d < R and (best is None or d < best[0]):
                    best = (d, person["id"], side, [kx, ky])
        if best:
            hits.append({"type": "hit", "frame": c["frame"], "frame_exact": c["frame_exact"],
                         "t": c["frame_exact"] / fps, "image_xy": c["image_xy"],
                         "player_id": best[1], "wrist": best[2], "wrist_xy": best[3],
                         "dist_px": round(best[0], 1), "angle_change": round(c["angle"], 1)})
    return hits


# ------------------------------------------------------------------ lỗi chân vào Kitchen
def detect_foot_faults(hits, bounces, players, fps, foot_margin=0.10, rally_gap_s=4.0):
    """Volley (đánh bóng khi chưa nảy) mà chân đang ở vùng Kitchen => 'nghi lỗi' để trọng tài xem lại.
    Chỉ là ỨNG VIÊN: nếu hệ thống bỏ sót 1 cú nảy thì có thể báo nhầm."""
    keys = sorted(players.keys())
    timeline = sorted(hits + bounces, key=lambda e: e["frame_exact"])
    faults, last_hit, bounce_since = [], None, False
    for ev in timeline:
        if ev["type"] == "bounce":
            bounce_since = True
            continue
        is_volley = (last_hit is not None and not bounce_since
                     and ev["t"] - last_hit["t"] < rally_gap_s and last_hit["player_id"] != ev["player_id"])
        if is_volley:
            k = _nearest_key(keys, ev["frame"])
            for person in players.get(k, []) if k is not None else []:
                if person["id"] != ev["player_id"]:
                    continue
                for foot in person.get("ankles_court") or []:
                    if foot is not None and nvz_contact(foot[0], foot[1], foot_margin):
                        faults.append({"type": "foot_fault_candidate", "frame": ev["frame"],
                                       "frame_exact": ev["frame_exact"], "t": ev["t"],
                                       "player_id": ev["player_id"], "foot_court_xy": [round(foot[0], 3), round(foot[1], 3)],
                                       "note": "Volley khi chân trong/sát vùng Kitchen - cần trọng tài xem lại"})
                        break
        last_hit, bounce_since = ev, False
    return faults


# ------------------------------------------------------------------ tổng hợp 1 camera
def compute_events(ball, players, H: CourtHomography | None, fps, view, cfg) -> list[dict]:
    e, c = cfg["analyze"]["events"], cfg["analyze"]["court"]
    if view == "side":
        bounces = detect_bounces_vertical(ball, fps, e["bounce_win"], e["bounce_min_vy"], tuple(e["bounce_ratio"]))
    else:
        bounces = detect_bounces_speed_drop(ball, fps, e["bounce_win"], tuple(e["speed_drop_ratio"]), e["speed_drop_max_angle"])
    cands = direction_changes(ball, e["hit_win"], e["hit_min_angle"], e["hit_accel_ratio"], e["hit_min_speed"])
    hits = assign_hits(cands, players, fps, e["hit_radius_scale"]) if players else []
    # điểm đổi hướng có cổ tay ngay cạnh => là vợt đánh, không phải bóng nảy
    bounces = [b for b in bounces if all(abs(b["frame_exact"] - h["frame_exact"]) > 3 for h in hits)]
    for b in bounces:
        b.pop("_score", None)
        if H is not None:
            b.update(line_call(H.image_to_court([b["image_xy"]])[0], c["contact_radius_m"], c["close_band_m"]))
    faults = detect_foot_faults(hits, bounces, players, fps, c["foot_margin_m"], c["rally_gap_s"]) if players else []
    events = sorted(bounces + hits + faults, key=lambda x: x["frame_exact"])
    for ev in events:
        ev["frame_exact"] = round(ev["frame_exact"], 2)
        ev["t"] = round(ev["t"], 3)
        ev["image_xy"] = [round(v, 1) for v in ev["image_xy"]] if "image_xy" in ev else None
    return events


# ------------------------------------------------------------------ ghép 2 camera
def ball_position_at(ball, frame_exact, max_gap=3):
    if not ball:
        return None
    fa = np.array([b["f"] for b in ball], float)
    i = int(np.searchsorted(fa, frame_exact))
    lo, hi = max(0, i - 1), min(len(ball) - 1, i)
    if abs(fa[lo] - frame_exact) > max_gap and abs(fa[hi] - frame_exact) > max_gap:
        return None
    if lo == hi or fa[hi] == fa[lo]:
        return [ball[lo]["x"], ball[lo]["y"]]
    if fa[hi] - fa[lo] > 2 * max_gap:
        j = lo if abs(fa[lo] - frame_exact) < abs(fa[hi] - frame_exact) else hi
        return [ball[j]["x"], ball[j]["y"]]
    a = (frame_exact - fa[lo]) / (fa[hi] - fa[lo])
    return [ball[lo]["x"] * (1 - a) + ball[hi]["x"] * a, ball[lo]["y"] * (1 - a) + ball[hi]["y"] * a]


def fuse_cams(side: dict, top: dict, H_side, H_top, offset_s: float, cfg) -> list[dict]:
    """Thời điểm nảy lấy từ camera side (độ chính xác cao) -> tra vị trí bóng ở camera top cùng thời điểm
    -> chiếu xuống sân bằng Homography của top. t_top = t_side + offset_s."""
    c, fz = cfg["analyze"]["court"], cfg["analyze"]["fusion"]
    fps_top = top["meta"]["fps"]
    out, used_top = [], set()
    top_b = [e for e in top["events"] if e["type"] == "bounce"]

    def judge(H, ball, f_exact):
        p = ball_position_at(ball, f_exact)
        if p is None or H is None:
            return None
        lc = line_call(H.image_to_court([p])[0], c["contact_radius_m"], c["close_band_m"])
        lc["image_xy"] = [round(float(p[0]), 1), round(float(p[1]), 1)]
        return lc

    for e in [e for e in side["events"] if e["type"] == "bounce"]:
        t = e["t"]
        res_side = {k: e[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in e}
        res_top = judge(H_top, top["ball"], (t + offset_s) * fps_top)
        for j, tb in enumerate(top_b):
            if abs(tb["t"] - (t + offset_s)) <= fz["match_tol_s"]:
                used_top.add(j)
        final = res_top if (fz["prefer"] == "top" and res_top) else (res_side or res_top)
        item = {"t": t, "source": "side+top" if res_top else "side", "side": res_side or None, "top": res_top,
                "final": final, "confidence": e["confidence"]}
        if res_side and res_top:
            d = float(np.hypot(res_side["court_xy"][0] - res_top["court_xy"][0], res_side["court_xy"][1] - res_top["court_xy"][1]))
            item["disagreement_m"] = round(d, 3)
            item["cameras_agree"] = d <= fz["agree_tol_m"] and res_side["verdict"] == res_top["verdict"]
            if not item["cameras_agree"]:
                item["needs_review"] = True
        out.append(item)
    for j, tb in enumerate(top_b):
        if j not in used_top:
            out.append({"t": tb["t"] - offset_s, "source": "top_only", "side": None,
                        "top": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in tb},
                        "final": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call") if k in tb},
                        "confidence": "low", "needs_review": True})
    return sorted(out, key=lambda x: x["t"])
