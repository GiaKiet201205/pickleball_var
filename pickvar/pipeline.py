"""Pipeline phân tích 1 video: phát hiện bóng -> Kalman -> pose -> sự kiện (nảy / chạm / lỗi chân)."""
from __future__ import annotations
from pathlib import Path

import cv2

from .config import ROOT, resolve
from .court import COURT_L, COURT_W, CourtHomography
from .detectors import BallDetector, PoseTracker
from .events import compute_events
from .tracker import BallTracker, finalize_track
from .video_io import video_info


def _add_court_feet(persons, H):
    keep = []
    for p in persons:
        ank = []
        for idx in (15, 16):
            x, y, c = p["kpts"][idx]
            ank.append(H.image_to_court([[x, y]])[0].tolist() if (c >= 0.3 and H is not None) else None)
        p["ankles_court"] = ank
        valid = [a for a in ank if a is not None]
        if H is not None and valid:  # loại khán giả/trọng tài đứng xa sân
            mx = sum(a[0] for a in valid) / len(valid)
            my = sum(a[1] for a in valid) / len(valid)
            if not (-1.5 <= mx <= COURT_W + 1.5 and -3.0 <= my <= COURT_L + 3.0):
                continue
        keep.append(p)
    return keep


def analyze_camera(video, cam, cfg, calib_path=None, ball_model=None, use_pose=True,
                   max_frames=0, device=None, progress=None, on_frame=None) -> dict:
    video = Path(video)
    acfg = cfg["analyze"]
    view = cfg["cameras"][cam]["view"]
    info = video_info(video)
    fps = info["fps"]
    H = None
    calib_path = Path(calib_path) if calib_path else resolve(cfg["paths"]["calibration"]) / f"{cam}.json"
    if calib_path.exists():
        H = CourtHomography.load(calib_path)
    else:
        print(f"[!] Chưa có hiệu chuẩn sân cho camera '{cam}' ({calib_path.name}) -> sẽ KHÔNG có phán quyết IN/OUT.")

    detector = BallDetector(resolve(ball_model or acfg["ball_model"]), acfg["ball_imgsz"], acfg["ball_conf"], device)
    print(f"[{cam}] {detector.note}")
    tracker = BallTracker(**acfg["tracker"])
    pose = PoseTracker(acfg["pose_model"], acfg["pose_imgsz"], acfg["pose_conf"], device) if use_pose else None

    cap = cv2.VideoCapture(str(video))
    n = info["n_frames"] if not max_frames else min(max_frames, info["n_frames"])
    raw, players, f = [], {}, 0
    while f < n:
        ok, frame = cap.read()
        if not ok:
            break
        o = tracker.update(f, detector(frame))
        if o:
            raw.append(o)
        persons = []
        if pose and f % acfg["pose_stride"] == 0:
            persons = _add_court_feet(pose(frame), H)
            if persons:
                players[f] = persons
        if on_frame:
            on_frame(f, o, persons, fps, info, H, frame)
        if progress and f % 10 == 0:
            progress(f, n)
        f += 1
    cap.release()

    ball = finalize_track(raw, acfg["tracker"]["max_interp"], acfg["tracker"]["min_seg_len"])
    events = compute_events(ball, players, H, fps, view, cfg)
    return {
        "meta": {"cam": cam, "view": view, "video": str(video), "fps": fps, "width": info["width"],
                 "height": info["height"], "n_frames_processed": f, "calibrated": H is not None,
                 "ball_model": detector.note},
        "ball": ball, "players": players, "events": events,
    }
