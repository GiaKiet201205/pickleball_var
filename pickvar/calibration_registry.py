"""Reuse manually confirmed court points only for the exact source video."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .court import CourtHomography


def video_digest(video):
    value=hashlib.sha256()
    with Path(video).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def register_calibration(homography, video, cam, image_size, folder, frame=0):
    fingerprint=video_digest(video)
    confirmed=CourtHomography(homography.H,meta=dict(homography.meta,
        cam=cam,image_size=list(image_size),video_sha256=fingerprint,
        source_video=Path(video).name,source_frame=frame,video_confirmed=True))
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    destination=folder/f'{cam}_{fingerprint[:16]}.json'
    temporary=destination.with_suffix('.tmp')
    confirmed.save(temporary);temporary.replace(destination)
    return destination


def find_calibration(video, cam, image_size, folder):
    video,folder=Path(video),Path(folder)
    if not video.is_file() or not folder.is_dir():return None
    candidates=[]
    for path in sorted(folder.glob(f'{cam}*.json')):
        try:
            data=json.loads(path.read_text())
            if (data.get('cam')!=cam or data.get('video_confirmed') is not True
                    or data.get('image_size')!=list(image_size) or not data.get('video_sha256')):continue
            matrix=np.asarray(data['H_image_to_court'],float)
            if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)!=3:continue
            candidates.append((path,data))
        except (ValueError,KeyError,TypeError,OSError):continue
    if not candidates:return None
    fingerprint=video_digest(video)
    return next((path for path,data in candidates if data['video_sha256']==fingerprint),None)
