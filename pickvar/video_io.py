"""Tiện ích đọc video & trích frame."""
from __future__ import annotations
import math
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".webm"}
_FRAME_RE = re.compile(r"^(?P<stem>.+)_(?P<idx>\d{6})$")


def sanitize(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_-]+", "-", name).strip("-") or "video"


def parse_frame_name(stem: str) -> tuple[str, int]:
    """'trandau1_000120' -> ('trandau1', 120)"""
    m = _FRAME_RE.match(stem)
    if not m:
        return stem, 0
    return m["stem"], int(m["idx"])


def list_videos(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    info["duration_s"] = info["n_frames"] / info["fps"] if info["fps"] else 0
    return info


def extract_frames(video_path, out_dir, stride=6, jpg_quality=95, skip_static=True,
                   motion_threshold=1.5, max_frames=0, start_s=0.0, end_s=None,
                   progress=None) -> dict:
    """Trích frame JPG. Tên file: <ten-video>_<chi-so-frame-6-chu-so>.jpg"""
    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_f = int(start_s * fps)
    end_f = int(end_s * fps) if end_s else (n_total or 10 ** 9)
    if max_frames and n_total:
        usable = max(1, min(end_f, n_total) - start_f)
        stride = max(stride, math.ceil(usable / max_frames))
    if start_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    prefix = sanitize(video_path.stem)
    idx, saved, prev = start_f, 0, None
    while idx < end_f:
        if not cap.grab():
            break
        if (idx - start_f) % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                keep = True
                if skip_static:
                    small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.int16)
                    if prev is not None and float(np.abs(small - prev).mean()) < motion_threshold:
                        keep = False
                    prev = small
                if keep:
                    cv2.imwrite(str(out_dir / f"{prefix}_{idx:06d}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
                    saved += 1
            if progress:
                progress(idx, n_total)
        idx += 1
    cap.release()
    return {"saved": saved, "stride": stride, "fps": fps, "video": video_path.name}
