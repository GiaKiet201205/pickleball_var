"""Optional paddle-face segmentation and conservative, per-frame ownership."""
from pathlib import Path

import cv2
import numpy as np


class PaddleDetector:
    def __init__(self, model_path, imgsz=1280, conf=.35, device=None):
        from .detectors import _use_half
        self.half = _use_half(device)
        self.model = None
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.note = 'Chưa có model vợt: đếm chạm bằng suy luận quỹ đạo và người gần điểm đổi hướng; cần kiểm tra lại.'
        if Path(model_path).is_file():
            from .model_pool import load_yolo
            self.model = load_yolo(str(model_path))
            if self.model.task != 'segment' or set(self.model.names.values()) != {'paddle_face'}:
                raise ValueError('Model vợt phải là segmentation, một class paddle_face.')
            self.note = 'Đếm chạm bằng mặt vợt và quỹ đạo; bổ sung suy luận khi vợt bị che (ước tính).'

    @property
    def status(self):
        return {'ready': self.model is not None, 'note': self.note}

    def _predict(self, frame, imgsz, conf=None):
        if self.model is None:
            return []
        options = dict(imgsz=imgsz, conf=self.conf if conf is None else conf, device=self.device, verbose=False)
        if self.half:
            options['half'] = True
        result = self.model.predict(frame, **options)[0]
        if result.masks is None:
            return []
        return [{'bbox': box.tolist(), 'polygon': polygon.tolist(),
                 'conf': float(conf), 'state': 'det'}
                for box, conf, polygon in zip(result.boxes.xyxy.cpu().numpy(),
                                              result.boxes.conf.cpu().numpy(), result.masks.xy)
                if len(polygon) >= 3]

    def __call__(self, frame):
        return self._predict(frame, self.imgsz)

    def recover(self, frame, persons, ball, paddles):
        """One local rescan when a measured ball approaches a player without a face.

        Small overhead paddles occupy few pixels in a full-frame pass. Cropping
        increases their effective resolution. No full-frame stride is introduced.
        """
        if self.model is None or not ball or ball.get('state') != 'det':
            return []
        point = np.array([ball['x'], ball['y']])
        if any(face_distance(point,p) <= 4 for p in paddles):
            return []
        candidates = []
        for person in persons:
            if person.get('state', 'det') != 'det':
                continue
            box = np.asarray(person['bbox'],float)
            size = max(box[2:]-box[:2])
            nearest = np.clip(point,box[:2],box[2:])
            distance = np.linalg.norm(point-nearest)
            if distance <= size*.8:
                candidates.append((distance/max(size,1),box,size))
        if not candidates:
            return []
        _,box,size = min(candidates,key=lambda item:item[0])
        height,width = frame.shape[:2]
        # Focus on the contact region, not the entire body. A full-body
        # crop can leave a blurred paddle just as small as in the main pass.
        radius = max(48.,min(128.,size*.4))
        lo = np.floor(point-radius).astype(int)
        hi = np.ceil(point+radius).astype(int)
        lo = np.maximum(lo,[0,0]);hi = np.minimum(hi,[width,height])
        if np.any(hi-lo < 8):
            return []
        crop = frame[lo[1]:hi[1],lo[0]:hi[0]]
        extra = self._predict(crop,640,conf=max(.15,self.conf*.6))
        local_point = point-lo
        extra = [face for face in extra if face_distance(local_point,face)<=16]
        # A broad racket detector can supply a weaker proposal on an unseen
        # paddle appearance. Event logic requires stronger motion for this case.
        generic = getattr(self,'generic_model',None)
        if not extra and generic is not None:
            classes = [key for key,name in generic.names.items() if name == 'tennis racket']
            if classes:
                generic_radius=max(65.,radius*1.35)
                lo=np.maximum(np.floor(point-generic_radius).astype(int),[0,0])
                hi=np.minimum(np.ceil(point+generic_radius).astype(int),[width,height])
                crop=frame[lo[1]:hi[1],lo[0]:hi[0]]
                options = dict(classes=classes,conf=.10,imgsz=640,device=self.device,verbose=False)
                if self.half:options['half']=True
                prediction = generic.predict(crop,**options)[0]
                for box in prediction.boxes:
                    a,b,c,d = box.xyxy[0].tolist()
                    extra.append({'bbox':[a,b,c,d],'polygon':[[a,b],[c,b],[c,d],[a,d]],
                                  'conf':float(box.conf[0]),'state':'det','source':'generic_racket'})
        result = []
        for paddle in extra:
            coords = np.asarray(paddle['bbox'])+np.tile(lo,2)
            polygon = np.asarray(paddle['polygon'])+lo
            center = (coords[:2]+coords[2:])/2
            # Keep a local pass from adding duplicate boxes on the same face.
            if any(np.linalg.norm(center-(np.asarray(p['bbox'])[:2]+np.asarray(p['bbox'])[2:])/2)
                   < .4*max(coords[2:]-coords[:2]) for p in paddles):
                continue
            result.append(dict(paddle,bbox=coords.tolist(),polygon=polygon.tolist(),source=paddle.get('source','local_rescan')))
        return result


def attach_paddles(persons, paddles, ambiguity_margin=.18):
    """Abstain if reach or ownership is ambiguous; never assign to predicted people.

    Wrist evidence, when available, is preferred. Bbox reach is a weaker fallback
    for overhead views; confidence is retained on every ownership decision.
    No ownership is carried across missing detections/camera cuts.
    """
    people = [dict(p, paddles=[]) for p in persons]
    for paddle in paddles:
        x1, y1, x2, y2 = paddle['bbox']
        center = np.array([(x1+x2)/2, (y1+y2)/2])
        candidates = []
        for index, person in enumerate(people):
            if person.get('state', 'det') != 'det':
                continue
            a, b, c, d = person['bbox']
            size = max(c-a, d-b, 1)
            wrists = [np.array(k[:2]) for k in person.get('kpts', [])[9:11] if k[2] >= .3]
            if wrists:
                cost = min(np.linalg.norm(center-w) for w in wrists)/size
                limit, source = .65, 'wrist'
            else:
                # Distance to body centre includes an explicit reach limit.
                cost = np.linalg.norm(center-[(a+c)/2, (b+d)/2])/size
                limit, source = 1.2, 'body_reach'
            if cost <= limit:
                candidates.append((float(cost), index, source))
        candidates.sort()
        if not candidates or (len(candidates) > 1 and candidates[1][0]-candidates[0][0] < ambiguity_margin):
            continue
        cost, index, source = candidates[0]
        people[index]['paddles'].append(dict(paddle, owner_id=people[index]['id'],
                                           owner_source=source, owner_score=round(1-cost, 3)))
    return people


def face_distance(point, paddle):
    polygon = np.asarray(paddle.get('polygon', []), np.float32)
    if len(polygon) < 3:
        return float('inf')
    return max(0., -cv2.pointPolygonTest(polygon, tuple(map(float, point)), True))
