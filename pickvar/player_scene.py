"""Image-only court region for player selection; never used for IN/OUT calls."""
from __future__ import annotations

import cv2
import numpy as np


class PlayerAppearance:
    """Reject a separate shadow box on a locally uniform colored floor.

    The test is deliberately disabled on textured/neutral/uncertain backgrounds.
    Hue and saturation are compared to the surrounding floor, not brightness.
    """

    def __init__(self, frame):
        self.hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(self.hsv, (0, 0, 155), (179, 65, 255))
        horizontal = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 25), np.uint8))
        vertical = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((25, 3), np.uint8))
        self.lines = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))

    def is_shadow(self, box):
        height, width = self.hsv.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return False
        pad_x, pad_y = max(8, (x2-x1)//2), max(8, (y2-y1)//2)
        left, right = max(0, x1-pad_x), min(width, x2+pad_x)
        top, bottom = max(0, y1-pad_y), min(height, y2+pad_y)
        ring = np.ones((bottom-top, right-left), bool)
        ring[y1-top:y2-top, x1-left:x2-left] = False
        neighborhood = self.hsv[top:bottom, left:right]
        colors = neighborhood[ring & (neighborhood[:, :, 1] > 45) & (neighborhood[:, :, 2] > 25)]
        if len(colors) < ring.sum() * .35:
            return False
        histogram = np.bincount(colors[:, 0] // 10, minlength=18)
        dominant = int(histogram.argmax())
        hues = colors[:, 0].astype(float)
        distance = np.minimum(abs(hues-(dominant*10+5)), 180-abs(hues-(dominant*10+5)))
        cluster = colors[distance <= 10]
        if len(cluster) < len(colors) * .65:
            return False
        hue, saturation = np.median(cluster[:, :2], axis=0)
        inside = self.hsv[y1:y2, x1:x2].astype(float)
        hue_distance = abs(inside[:, :, 0]-hue)
        hue_distance = np.minimum(hue_distance, 180-hue_distance)
        same_floor = (hue_distance < 8) & (abs(inside[:, :, 1]-saturation) < 65)
        useful = self.lines[y1:y2, x1:x2] == 0
        if useful.sum() < 30:
            return False
        nonfloor = (~same_floor & useful).sum() / useful.sum()
        return nonfloor < .08


class PlayerScene:
    def __init__(self, corners):
        self.corners = np.asarray(corners, np.float32)
        self.transform = cv2.getPerspectiveTransform(
            self.corners, np.float32([[0, 1], [1, 1], [1, 0], [0, 0]]))

    @classmethod
    def from_frame(cls, frame):
        height, width = frame.shape[:2]
        scale = min(1., 800 / max(height, width))
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Two independent proposals: colored playing surface and white outline.
        blue = cv2.inRange(hsv, (85, 55, 45), (135, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 155), (179, 65, 255))
        candidates = []
        for mask in (blue, white):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                hull = cv2.convexHull(contour)
                perimeter = cv2.arcLength(hull, True)
                polygon = cv2.approxPolyDP(hull, perimeter * .025, True)
                area = cv2.contourArea(polygon)
                if len(polygon) != 4 or not .12 * mask.size < area < .9 * mask.size:
                    continue
                points = polygon.reshape(4, 2).astype(np.float32)
                ordered = np.empty((4, 2), np.float32)
                sums, differences = points.sum(axis=1), np.diff(points, axis=1).ravel()
                ordered[0], ordered[2] = points[np.argmin(sums)], points[np.argmax(sums)]
                ordered[1], ordered[3] = points[np.argmin(differences)], points[np.argmax(differences)]
                if len(np.unique(ordered, axis=0)) != 4:
                    continue
                widths = np.linalg.norm(ordered[1] - ordered[0]) + np.linalg.norm(ordered[2] - ordered[3])
                lengths = np.linalg.norm(ordered[2] - ordered[1]) + np.linalg.norm(ordered[3] - ordered[0])
                aspect = max(widths, lengths) / max(1, min(widths, lengths))
                if not 1.75 < aspect < 3.2:
                    continue
                if widths > lengths:
                    ordered = np.roll(ordered, -1, axis=0)
                candidates.append((area, ordered / scale))
        if not candidates:
            return None  # Unknown scene: do not silently impose old coordinates.
        return cls(max(candidates, key=lambda item: item[0])[1])

    def position(self, box):
        x1, y1, x2, y2 = box
        point = np.float32([[[ (x1 + x2) / 2, (y1 + y2) / 2 ]]])
        return cv2.perspectiveTransform(point, self.transform)[0, 0].tolist()

    def accepts(self, box, margin=.35):
        x, y = self.position(box)
        return -margin <= x <= 1 + margin and -.2 <= y <= 1.2

    def plausible_person_size(self, box):
        x1, y1, x2, y2 = box
        points = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
        mapped = cv2.perspectiveTransform(points, self.transform)[0]
        span = np.ptp(mapped, axis=0)
        return bool(span[0] >= .025 and span[1] >= .01 and np.prod(span) >= .0006)


class SidePlayerScene(PlayerScene):
    """Perspective court region; player roles use ground contact, not box center."""

    @classmethod
    def from_video(cls, video, start_frame=0, max_frames=0):
        cap = cv2.VideoCapture(str(video))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            stop = min(total-1, start_frame+round(fps*2))
            if max_frames:
                stop = min(stop, start_frame+max_frames-1)
            samples, scale = [], 1.
            for index in np.unique(np.linspace(start_frame, max(start_frame, stop), 9).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if ok:
                    scale = min(1., 800/frame.shape[1])
                    samples.append(cv2.resize(frame, None, fx=scale, fy=scale))
            if len(samples) < 3:
                return None
            scene = cls.from_frame(np.median(np.stack(samples), axis=0).astype(np.uint8))
            if scene is None:
                scene = next((candidate for sample in samples
                              if (candidate := cls.from_frame(sample)) is not None), None)
            if scene is None:return None
            result=cls(scene.corners/scale)
            if hasattr(scene,'line_quality'):
                result.line_quality=scene.line_quality
                result.line_supports=scene.line_supports
            return result
        finally:
            cap.release()

    @classmethod
    def from_frame(cls, frame):
        from .court_detection import detect_court_from_lines
        detected=detect_court_from_lines(frame)
        if detected is not None:
            scene=cls(detected.corners)
            scene.line_quality=detected.quality
            scene.line_supports=detected.supports
            return scene
        return cls._from_blue_frame(frame)

    @classmethod
    def _from_blue_frame(cls, frame):
        height, width = frame.shape[:2]
        scale = min(1., 800 / width)
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 55, 45), (135, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = [c for c in contours if cv2.contourArea(c) > mask.size * .012]
        if not regions:
            return None
        anchor = max(regions, key=cv2.contourArea)
        ax, ay, aw, ah = cv2.boundingRect(anchor)
        selected = []
        for contour in regions:
            x, y, w, h = cv2.boundingRect(contour)
            # Court patches share a central axis and substantial width. This
            # excludes small score graphics and spectator clothing patches.
            if w >= aw * .3 and abs(x+w/2-(ax+aw/2)) < aw*.2:
                selected.append(contour)
        if len(selected) < 2:
            return None
        hull = cv2.convexHull(np.concatenate(selected))
        perimeter = cv2.arcLength(hull, True)
        polygon = None
        for epsilon in (.025, .035):
            proposal = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(proposal) == 4:
                polygon = proposal
                break
        if polygon is None or cv2.contourArea(polygon) < mask.size * .15:
            return None
        points = polygon.reshape(4, 2).astype(np.float32) / scale
        by_height = points[np.argsort(points[:, 1])]
        far = by_height[:2][np.argsort(by_height[:2, 0])]
        near = by_height[2:][np.argsort(by_height[2:, 0])]
        ordered = np.array([far[0], far[1], near[1], near[0]], np.float32)
        if len(np.unique(ordered, axis=0)) != 4:
            return None
        # Refine the baselines with actual paint. Mesh and blue jerseys may
        # protrude from the color hull; those are not court corners.
        white = cv2.inRange(hsv, (0,0,150), (179,80,255))
        lines = cv2.HoughLinesP(white, 1, np.pi/180, 40,
                                minLineLength=40, maxLineGap=30)
        if lines is not None:
            far_regions = [cv2.boundingRect(c) for c in selected if c is not anchor]
            far_top = min(r[1] for r in far_regions)
            far_height = max(r[1]+r[3] for r in far_regions)-far_top
            far_lines, near_lines = [], []
            for a,b,c,d in np.asarray(lines).reshape(-1,4):
                if abs(c-a) < 1 or abs(d-b) > abs(c-a)*.15:
                    continue
                xs = np.linspace(a,c,50).astype(int)
                ys = np.linspace(b,d,50)
                center = (a+c)/2
                if abs(center-(ax+aw/2)) > aw*.3:
                    continue
                def blue_support(offset):
                    yy = np.clip(np.rint(ys+offset).astype(int),0,mask.shape[0]-1)
                    return (mask[yy, np.clip(xs,0,mask.shape[1]-1)] > 0).mean()
                endpoints = np.float32([[a,b],[c,d]]) / scale
                endpoints = endpoints[np.argsort(endpoints[:,0])]
                axis_y = b+(d-b)*((ax+aw/2)-a)/(c-a)
                if far_top-8 <= (b+d)/2 <= min(ay,far_top+far_height*.5) and blue_support(8) > .35:
                    far_lines.append((axis_y, endpoints))
                if abs((b+d)/2-(ay+ah)) < 18 and blue_support(-8) > .35:
                    near_lines.append((axis_y,endpoints))
            def combine(entries, far=False):
                if not entries:
                    return None
                reference = min(entries,key=lambda p:p[0]) if far else max(entries,key=lambda p:np.linalg.norm(p[1][1]-p[1][0]))
                aligned = [p[1] for p in entries if abs(p[0]-reference[0]) < 4]
                points = np.concatenate(aligned)
                slope, intercept = np.polyfit(points[:,0],points[:,1],1)
                xs = np.array([points[:,0].min(),points[:,0].max()])
                return np.column_stack([xs,slope*xs+intercept]).astype(np.float32)
            if near_lines:
                near = combine(near_lines)
                if (np.linalg.norm(near[1]-near[0]) * scale > aw*.75 and
                    np.linalg.norm(near[1]-near[0]) >= np.linalg.norm(ordered[2]-ordered[3])*.9):
                    ordered[3], ordered[2] = near[0], near[1]
            if far_lines:
                far = combine(far_lines,far=True)
                if (np.linalg.norm(far[1]-far[0]) > np.linalg.norm(ordered[2]-ordered[3])*.4 and
                    np.linalg.norm(far[1]-far[0]) >= np.linalg.norm(ordered[1]-ordered[0])*.85):
                    ordered[0], ordered[1] = far[0],far[1]
        return cls(ordered)

    def position(self, box):
        x1, _, x2, y2 = box
        return cv2.perspectiveTransform(np.float32([[[ (x1+x2)/2, y2 ]]]), self.transform)[0, 0].tolist()

    def accepts(self, box, margin=.03):
        x, y = self.position(box)
        # Baseline run-off is legitimate. A person outside the sideline beside
        # the net must not take a player's slot merely because they are human.
        lateral = max(margin, .35) if y < .18 or y > .82 else margin
        return -lateral <= x <= 1+lateral and -.5 <= y <= 1.3
