"""Find missed players on a fixed overhead camera using a sampled background.

Foreground is only a proposal: the player model must confirm each new region.
This also finds motionless people when they differ from the sampled background.
"""
from __future__ import annotations

import cv2
import numpy as np


class CourtForeground:
    def __init__(self, background):
        self.background = background

    @classmethod
    def from_video(cls, video, max_frames=0, samples=41):
        cap = cv2.VideoCapture(str(video))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if max_frames:
                total = min(total, max_frames)
            frames = []
            for index in np.unique(np.linspace(0, max(0, total - 1), samples).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if ok:
                    scale = min(1., 960 / max(frame.shape[:2]))
                    frames.append(cv2.resize(frame, None, fx=scale, fy=scale))
            if len(frames) < 5:
                return None
            return cls(np.median(np.stack(frames), axis=0).astype(np.uint8))
        finally:
            cap.release()

    def boxes(self, frame):
        height, width = frame.shape[:2]
        bh, bw = self.background.shape[:2]
        current = cv2.resize(frame, (bw, bh))
        # Small camera drift should not turn all court lines into foreground.
        bg_gray = cv2.cvtColor(self.background, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(bg_gray, gray)
        background = self.background
        if response > .15 and abs(dx) < bw * .03 and abs(dy) < bh * .03:
            background = cv2.warpAffine(background, np.float32([[1, 0, dx], [0, 1, dy]]),
                                        (bw, bh), borderMode=cv2.BORDER_REPLICATE)
        difference = np.max(cv2.absdiff(current, background), axis=2)
        mask = (difference > 40).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if 80 <= area <= bh * bw * .012 and min(w, h) >= 8 and max(w, h) <= max(bw, bh) * .16:
                if .2 <= w / h <= 5 and area / (w * h) >= .15:
                    result.append([x * width / bw, y * height / bh,
                                   (x + w) * width / bw, (y + h) * height / bh])
        return result
