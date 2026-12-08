"""Kiểm thử phần lõi (không cần GPU / model):  python tests/test_core.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.court import LANDMARKS, CourtHomography, fit_homography, line_call, nvz_contact
from pickvar.events import compute_events, fuse_cams, detect_bounces_vertical
from pickvar.tracker import BallTracker, finalize_track

cfg = load_config()
rng = np.random.default_rng(0)


def test_homography():
    # Homography "thật" của một camera giả định
    H_c2i = np.array([[90, 25, 300], [8, -35, 950], [0.0004, 0.0012, 1.0]])
    court = np.array([lm["xy"] for lm in LANDMARKS])
    pts = np.hstack([court, np.ones((len(court), 1))]) @ H_c2i.T
    img = pts[:, :2] / pts[:, 2:3]
    img_noisy = img + rng.normal(0, 0.7, img.shape)           # click lệch ~0.7px
    ch, err = fit_homography(img_noisy, court)
    print(f"  Homography (14 điểm, nhiễu 0.7px): sai số TB {err.mean():.2f} cm, max {err.max():.2f} cm")
    assert err.mean() < 5
    ch4, _ = fit_homography(img[[0, 1, 2, 3]], court[[0, 1, 2, 3]])   # 4 điểm, không nhiễu
    back = ch4.image_to_court(img)
    assert np.abs(back - court).max() < 1e-6
    return H_c2i


def test_line_call():
    assert line_call((3.0, 0.0))["verdict"] == "IN"          # đúng trên vạch
    assert line_call((3.0, -0.10))["verdict"] == "OUT"       # 10cm ngoài baseline
    assert line_call((6.2, 5.0))["verdict"] == "OUT"
    assert line_call((3.0, 0.01))["close_call"] and not line_call((3.0, 0.5))["close_call"]
    assert nvz_contact(3.0, 4.6) and not nvz_contact(3.0, 4.0) and nvz_contact(3.0, 4.5, margin=0.1)


def make_side_traj(n=120, bounce_t=28.28, fps=60):
    """Bóng rơi (g=1px/frame²), nảy ở y=700 với hệ số 0.75, rồi bay lên; x tăng đều."""
    t = np.arange(n, dtype=float)
    y = np.where(t <= bounce_t, 300 + 0.5 * t ** 2, 0.0)
    vb = bounce_t
    tau = t - bounce_t
    y = np.where(t <= bounce_t, 300 + 0.5 * t ** 2, 700 - 0.75 * vb * tau + 0.5 * tau ** 2)
    x = 200 + 8 * t
    return t, x, y


def test_tracker_and_bounce():
    t, x, y = make_side_traj(n=60)
    tracker, obs = BallTracker(**cfg["analyze"]["tracker"]), []
    for f in range(len(t)):
        dets = [(x[f] + rng.normal(0, .5), y[f] + rng.normal(0, .5), 0.8)]
        if f in (10, 11, 12, 40, 41):                           # bóng bị che
            dets = []
        if f % 7 == 0:
            dets.append((1500.0, 100.0 + f * 0.1, 0.5))          # nhiễu / vật đứng yên-ish
        o = tracker.update(f, dets)
        if o:
            obs.append(o)
    ball = finalize_track(obs, **{k: cfg["analyze"]["tracker"][k] for k in ("max_interp", "min_seg_len")})
    frames = {b["f"] for b in ball}
    print(f"  Track: {len(ball)}/{len(t)} frame có bóng (gồm nội suy)")
    assert len(ball) >= 55
    ev = cfg["analyze"]["events"]
    bounces = detect_bounces_vertical(ball, 60, ev["bounce_win"], ev["bounce_min_vy"], tuple(ev["bounce_ratio"]))
    print("  Bounce phát hiện:", [(round(b["frame_exact"], 2), [round(v) for v in b["image_xy"]]) for b in bounces])
    assert len(bounces) == 1
    assert abs(bounces[0]["frame_exact"] - 28.28) < 1.0, "lệch quá 1 frame"
    assert abs(bounces[0]["image_xy"][1] - 700) < 25
    return ball


def test_events_and_fusion():
    H_c2i = np.array([[90, 25, 300], [8, -35, 950], [0.0004, 0.0012, 1.0]])
    H_side = CourtHomography(np.linalg.inv(H_c2i), meta={'rms_cm': 0.0})
    # điểm chạm đất thật ở sân: (3.0, 13.45) => ngoài baseline B 4cm => OUT (chưa tính contact radius 2cm)
    gt = np.array([[3.0, 13.411 + 0.06]])
    px = H_side.court_to_image(gt)[0]
    # dựng quỹ đạo quanh điểm chạm: rơi xuống px[1], nảy lên
    n, tb = 40, 20.4
    t = np.arange(n, dtype=float)
    vy_in = 12.0
    y = np.where(t <= tb, px[1] - vy_in * (tb - t), px[1] - 0.7 * vy_in * (t - tb))
    x = px[0] + 5 * (t - tb)
    ball = [{"f": int(i), "x": float(x[i]), "y": float(y[i]), "conf": .9, "state": "det", "seg": 1} for i in range(n)]
    side = {"meta": {"fps": 60}, "ball": ball, "events": compute_events(ball, {}, H_side, 60, "side", cfg)}
    b = [e for e in side["events"] if e["type"] == "bounce"]
    print("  Side:", [(e["verdict"], e["court_xy"], e["signed_dist_m"]) for e in b])
    assert len(b) == 1 and b[0]["verdict"] == "OUT"
    assert np.hypot(*(np.array(b[0]["court_xy"]) - gt[0])) < 0.15
    # Synthetic ground-truth bounce is explicit; a 2D turn alone is no longer
    # sufficient to make a fused line call in production.
    for event in b:event['ground_contact']='confirmed'
    # camera top giả lập: dùng H khác, cùng điểm chạm
    H_c2i_top = np.array([[70, 2, 120], [1, -70, 1000], [0, 0, 1.0]])
    H_top = CourtHomography(np.linalg.inv(H_c2i_top))
    ptop = H_top.court_to_image(gt)[0]
    top_ball = [{"f": i, "x": float(ptop[0] + (i - 21) * 6), "y": float(ptop[1] + (i - 21) * 2), "conf": .9, "state": "det", "seg": 1} for i in range(60)]
    top = {"meta": {"fps": 60}, "ball": top_ball, "events": []}
    fused = fuse_cams(side, top, H_side, H_top, 0.0, cfg)
    print("  Fusion:", fused[0]["final"], "agree=", fused[0].get("cameras_agree"), "diff(m)=", fused[0].get("disagreement_m"))
    assert fused[0]["final"]["verdict"] == "OUT"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"[{name}]")
            fn()
    print("\nTẤT CẢ OK")
