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


def _time_axis(points,fps):
    """Physical time in nominal frame units, retaining sample indices separately."""
    frames=np.array([p['f'] for p in points],float)
    known=[p for p in points if p.get('t') is not None]
    if len(known)>=2 and all(b['t']>a['t'] for a,b in zip(known,known[1:])):
        times=np.interp(frames,[p['f'] for p in known],[p['t'] for p in known])
        return (times-times[0])*fps,float(times[0])
    return frames-frames[0],float(frames[0]/fps)


# ------------------------------------------------------------------ bóng chạm đất
def detect_bounces_vertical(ball, fps, win=3, min_vy=1.5, ratio_range=(0.2, 1.4), min_det_frac=0.6):
    """Camera GÓC THƯỜNG: bóng chạm đất = y(ảnh) đạt cực đại (thấp nhất) rồi đổi chiều đi lên.
    Thời điểm chính xác (dưới mức frame) = giao điểm 2 đường thẳng fit trước & sau điểm nảy."""
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        clock,origin=_time_axis([ball[i] for i in seg],fps)
        x = np.array([ball[i]["x"] for i in seg], float)
        y = np.array([ball[i]["y"] for i in seg], float)
        isdet = np.array([ball[i]["state"] == "det" for i in seg])
        for i in range(win, len(seg) - win):
            if y[i] < y[i - win:i + win + 1].max():
                continue
            if isdet[i - win:i + win + 1].mean() < min_det_frac:
                continue
            a1, b1 = np.polyfit(clock[i - win:i], y[i - win:i], 1)
            a2, b2 = np.polyfit(clock[i + 1:i + 1 + win], y[i + 1:i + 1 + win], 1)
            if a1 < min_vy or a2 > -0.3 * min_vy:
                continue
            ratio = -a2 / a1
            if not (ratio_range[0] <= ratio <= ratio_range[1]):
                continue
            ts = (b2 - b1) / (a1 - a2)
            if not (clock[i - 1] <= ts <= clock[i + 1]):
                ts = clock[i]
            sample=float(np.interp(ts,clock,f))
            cands.append({
                "type": "bounce", "source": "side_vertical",
                "frame": int(round(sample)), "frame_exact": sample, "t": origin+float(ts/fps),
                "image_xy": [float(np.interp(ts, clock, x)), float(a1 * ts + b1)],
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
        clock,origin=_time_axis([ball[i] for i in seg],fps)
        p = np.array([[ball[i]["x"], ball[i]["y"]] for i in seg], float)
        for i in range(win, len(seg) - win):
            before,after=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(before,after)<=0:continue
            v_in,v_out=(p[i]-p[i-win])/before,(p[i+win]-p[i])/after
            s_in, s_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            if s_in < min_speed:
                continue
            r = s_out / s_in
            if ratio_range[0] <= r <= ratio_range[1] and _angle_deg(v_in, v_out) <= max_angle:
                cands.append({
                    "type": "bounce", "source": "top_speed_drop",
                    "frame": int(f[i]), "frame_exact": float(f[i]), "t": origin+float(clock[i]/fps),
                    "image_xy": [float(p[i][0]), float(p[i][1])], "confidence": "low",
                    "features": {"speed_ratio": round(float(r), 2)}, "_score": 1 - r,
                })
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


def detect_side_ground_impulses(ball,fps,win=3,min_vy=1.5):
    """A perspective bounce can reduce image-y velocity without reversing it."""
    candidates=[]
    for segment in _segments(ball):
        points=[ball[k] for k in segment]
        if len(points)<2*win+1:continue
        clock,origin=_time_axis(points,fps)
        xy=np.array([[p['x'],p['y']] for p in points])
        for i in range(win,len(points)-win):
            left,right=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(left,right)<=0:continue
            vin=(xy[i]-xy[i-win])/left;vout=(xy[i+win]-xy[i])/right
            speed=np.linalg.norm(vin);drop=vin[1]-vout[1]
            if (vin[1]<min_vy or vout[1]>=vin[1]*.8 or drop<max(2.,speed*.2) or
                _angle_deg(vin,vout)>60 or abs(vout[0]-vin[0])>max(2.,speed*.5)):continue
            if vin[0]*vout[0]<0 and min(abs(vin[0]),abs(vout[0]))>speed*.15:continue
            candidates.append(dict(type='bounce',source='side_ground_impulse',frame=points[i]['f'],
                                   frame_exact=float(points[i]['f']),t=origin+clock[i]/fps,
                                   image_xy=xy[i].tolist(),confidence='low',
                                   features=dict(vy_in=float(vin[1]),vy_out=float(vout[1])),_score=float(drop/max(speed,1.))))
    return _nms(candidates,key=lambda e:e['_score'],min_sep=2*win)


# ------------------------------------------------------------------ paddle hand / isolation helpers
def _paddle_hand(players,keys,pid,frame,fps,window_s=2.):
    """Wrist index (9 or 10) that really holds this player's paddle, from recent
    paddle faces owned by the player. None when the evidence is not clear.

    A bare 'either wrist is near the ball' test also fires for the free hand
    reaching toward a ball that just bounced beside the player's feet.
    """
    span=max(3,round(fps*window_s));ratios={9:[],10:[]}
    for key in keys[bisect.bisect_left(keys,frame-span):bisect.bisect_right(keys,frame+span)]:
        for person in players[key]:
            if person['id']!=pid:continue
            kpts=person.get('kpts',[])
            for face in person.get('paddles',[]):
                if face.get('state')!='det' or face.get('owner_id')!=pid or face.get('source')=='generic_racket' or not face.get('bbox'):continue
                a,b,c,d=face['bbox'];centre=np.array([(a+c)/2,(b+d)/2]);scale=max(c-a,d-b,1.)
                for w in (9,10):
                    if len(kpts)>w and kpts[w][2]>=.3:ratios[w].append(np.linalg.norm(centre-kpts[w][:2])/scale)
    if min(len(ratios[9]),len(ratios[10]))<2:return None
    m9,m10=float(np.median(ratios[9])),float(np.median(ratios[10]))
    if min(m9,m10)>.8*max(m9,m10):return None
    return 9 if m9<m10 else 10


def _paddle_elsewhere(point,players,keys,pid,frame,fps):
    """True when this player's paddle is clearly visible around the contact time
    but far from the ball: the hand near the ball is then the free hand."""
    from .paddles import face_distance
    tolerance=max(2,round(fps*.1));far=False
    for key in keys[bisect.bisect_left(keys,frame-tolerance):bisect.bisect_right(keys,frame+tolerance)]:
        for person in players[key]:
            if person['id']!=pid:continue
            for face in person.get('paddles',[]):
                if face.get('state')!='det' or face.get('owner_id')!=pid or face.get('source')=='generic_racket' or not face.get('bbox'):continue
                a,b,c,d=face['bbox'];distance=face_distance(point,face)
                if distance<=max(14.,.6*max(c-a,d-b)):return False
                if distance>max(35.,2.*max(c-a,d-b)):far=True
    return far


def _person_in_reach(point,players,keys,frame,fps):
    """Any person whose body or hand could have touched the ball at this point."""
    for key in keys[bisect.bisect_left(keys,frame-2):bisect.bisect_right(keys,frame+2)]:
        for person in players[key]:
            if not person.get('bbox'):continue
            a,b,c,d=person['bbox'];w,h=max(c-a,1.),max(d-b,1.)
            if a-.25*w<=point[0]<=c+.25*w and b-.15*h<=point[1]<=d+.10*h:return True
            for index in (9,10):
                kpts=person.get('kpts',[])
                if len(kpts)>index and kpts[index][2]>=.3 and np.hypot(point[0]-kpts[index][0],point[1]-kpts[index][1])<=max(30.,.25*max(w,h)):
                    return True
    return False


def detect_side_isolated_floor_turns(ball,players,fps,win=3,min_vy=1.5):
    """Side view: image-y speed collapses while nobody is within reach.

    The lateral component may change a lot (spin, angled bounce, perspective), so the
    strict lateral limit of detect_side_ground_impulses does not apply. Without a
    person in reach the turn cannot be a paddle strike.
    """
    keys=sorted(players);candidates=[]
    for segment in _segments(ball):
        points=[ball[k] for k in segment]
        if len(points)<2*win+1:continue
        clock,origin=_time_axis(points,fps)
        xy=np.array([[p['x'],p['y']] for p in points])
        for i in range(win,len(points)-win):
            if sum(p['state']=='det' for p in points[i-win:i+win+1])<.6*(2*win+1):continue
            left,right=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(left,right)<=0:continue
            vin=(xy[i]-xy[i-win])/left;vout=(xy[i+win]-xy[i])/right
            speed=np.linalg.norm(vin);drop=vin[1]-vout[1]
            if vin[1]<min_vy or speed<3. or vout[1]>vin[1]*.5 or drop<max(2.,speed*.3):continue
            if keys and _person_in_reach(xy[i],players,keys,points[i]['f'],fps):continue
            candidates.append(dict(type='bounce',source='side_isolated_floor',frame=points[i]['f'],
                                   frame_exact=float(points[i]['f']),t=origin+clock[i]/fps,
                                   image_xy=xy[i].tolist(),confidence='low',
                                   features=dict(vy_in=float(vin[1]),vy_out=float(vout[1])),_score=float(drop/max(speed,1.))))
    return _nms(candidates,key=lambda e:e['_score'],min_sep=2*win)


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


def _trajectory_owner(candidate, measured, measured_keys, players, keys, fps, view):
    """Attribute an unseen strike only with two supported measured flight legs.

    Direction change alone also describes a ground bounce. Require a unique
    nearby player and keep side-view foot-level turns out of inferred hits.
    """
    frame, point = candidate['frame_exact'], candidate['point']
    if candidate['angle'] < 65:
        return None
    span=max(2,round(fps*.14))
    velocities=candidate.get('flight_velocities')
    if velocities is None:
        legs=(measured[bisect.bisect_left(measured_keys,frame-span):bisect.bisect_left(measured_keys,frame)],
              measured[bisect.bisect_right(measured_keys,frame):bisect.bisect_right(measured_keys,frame+span)])
        velocities=[]
        for leg in legs:
            if len(leg)<2 or len({b['seg'] for b in leg})!=1:
                return None
            axis,origin=_time_axis(leg,fps)
            anchor_t=float(np.interp(frame,measured_keys,[p.get('t',p['f']/fps) for p in measured]))
            ts=axis+(origin-anchor_t)*fps
            if ts[-1]<=ts[0] or np.max(np.diff(ts))>max(2.5,round(fps*.1))+1e-6:
                return None
            xy=np.array([[b['x'],b['y']] for b in leg])
            velocity,intercept=np.linalg.lstsq(np.column_stack([ts,np.ones(len(ts))]),xy,rcond=None)[0]
            residual=np.linalg.norm(xy-(ts[:,None]*velocity+intercept),axis=1).max()
            if residual>max(3.,np.linalg.norm(velocity)*.25) or np.linalg.norm(intercept-point)>max(5.,np.linalg.norm(velocity)*.6):
                return None
            velocities.append(velocity)
        if legs[0][-1]['seg']!=legs[1][0]['seg']:return None
    if _angle_deg(*velocities)<65:
        return None
    if min(np.linalg.norm(v) for v in velocities)<.8:
        return None
    tolerance=max(2,round(fps*.07))
    near_keys=keys[bisect.bisect_left(keys,frame-tolerance):bisect.bisect_right(keys,frame+tolerance)]
    owners=[]
    for key,person in ((key,person) for key in near_keys for person in players[key]):
        if (person.get('state','det')!='det' and not person.get('image_supported')) or not person.get('bbox'):continue
        if not _owner_continuity(person['id'],candidate,players,keys,fps):continue
        a,b,c,d=person['bbox'];size=max(c-a,d-b,1.)
        kpts=person.get('kpts',[])
        # The paddle is visibly somewhere else: the hand near the ball is the free hand.
        if _paddle_elsewhere(point,players,keys,person['id'],frame,fps):continue
        grip=_paddle_hand(players,keys,person['id'],frame,fps)
        distances=[np.linalg.norm(np.asarray(kpts[w][:2])-point) for w in ((grip,) if grip else (9,10))
                   if len(kpts)>w and kpts[w][2]>=.5]
        distance=min(distances,default=float('inf'))
        radius=max(8.,min(32.,size*.15))
        hand_close=distance<=radius
        # Projection of an airborne ball near the feet is ambiguous in side.
        if view=='side' and point[1]>=d-.18*(d-b):continue
        vin,vout=velocities
        speed_in=float(np.linalg.norm(vin))
        ground_pattern=(vin[1]>1.2 and vout[1]<vin[1]*.45 and
                        (vin[1]-vout[1])>max(2.,speed_in*.25) and
                        (vout[1]<-.25 or not hand_close) and
                        abs(vout[0]-vin[0])<max(3.,speed_in*.55))
        if view=='side' and ground_pattern:continue
        # Without a visible hand, the turn must overlap the body itself. An
        # expanded full-height box easily assigns a distant ground bounce to
        # the larger foreground player in a perspective view.
        if view=='side':
            reach=(a-(c-a)*.35<=point[0]<=c+(c-a)*.35 and
                   b+(d-b)*.15<=point[1]<=d-(d-b)*.2)
        else:
            # Overhead boxes enclose the torso; an extended paddle can lie
            # just outside it. Scale reach with the observed player size.
            outside=np.maximum(np.maximum([a-point[0],b-point[1]],[point[0]-c,point[1]-d]),0)
            reach=np.linalg.norm(outside)<=size*.5
        if not hand_close and (not reach or candidate['angle']<75):continue
        centre=np.array([(a+c)/2,(b+d)/2])
        score=distance/radius if hand_close else 1.1+np.linalg.norm(point-centre)/size
        score+=.1*abs(key-frame)/max(1,fps/30)
        owners.append((score,person['id'],float(distance) if hand_close else float(np.linalg.norm(point-centre)),key))
    # Several adjacent observations of one player are one ownership hypothesis.
    unique={}
    for owner in sorted(owners):unique.setdefault(owner[1],owner)
    owners=sorted(unique.values())
    if not owners or len(owners)>1 and owners[1][0]-owners[0][0]<.35:
        return None
    score,owner,distance,key=owners[0]
    evidence={'bbox':None,'source':'trajectory_inference','owner_source':'unique_player_near_turn'}
    return score+1.,distance,owner,evidence,key


def _owner_continuity(owner,candidate,players,keys,fps):
    """A short lost-ball bridge must retain the same player on both sides."""
    if not candidate.get('gap_bridge'):return True
    boxes=[]
    for side,frame in enumerate(candidate['support_frames']):
        tolerance=max(2,round(fps*.07))
        options=keys[bisect.bisect_left(keys,frame-tolerance):bisect.bisect_right(keys,frame+tolerance)]
        observed=[(abs(key-frame),p) for key in options for p in players[key]
                  if (key<=frame if side==0 else key>=frame) and
                  p['id']==owner and p.get('bbox') and (p.get('state','det')=='det' or p.get('image_supported'))]
        if not observed:return False
        person=min(observed,key=lambda item:item[0])[1]
        boxes.append(np.asarray(person['bbox'],float))
    centres=[(b[:2]+b[2:])/2 for b in boxes]
    sizes=[max(b[2:]-b[:2]) for b in boxes]
    return np.linalg.norm(centres[1]-centres[0])<=max(sizes)*.9 and min(sizes)/max(sizes,default=1)>.5


def fitted_flight_turns(measured, fps, max_gap_s=.45, min_angle=35, min_speed=3.):
    """Fit each flight leg across several frames, including encoded duplicates.

    Single-frame velocities are zero on duplicated frames and unstable on a
    blurred ball. A discontinuity between two supported flight legs is stronger
    evidence than lowering a direction-change threshold on a noisy triplet.
    """
    distinct=[]
    for point in measured:
        previous=distinct[-1] if distinct else None
        if (previous and point['seg']==previous['seg'] and point['f']-previous['f']<=2 and
            math.hypot(point['x']-previous['x'],point['y']-previous['y'])<.5):continue
        distinct.append(point)
    measured=distinct
    turns=[]
    gap_limit=max(2,round(fps*max_gap_s))
    for split in range(2,len(measured)-3):
        left,right=measured[split-2:split+1],measured[split+1:split+4]
        samples=left+right
        if len({b['seg'] for b in left})!=1 or len({b['seg'] for b in right})!=1:continue
        frames=np.array([b['f'] for b in samples],float)
        if np.any(np.diff(frames)<=0) or np.max(np.diff(frames))>gap_limit:continue
        if max(np.diff(frames)[:2].max(),np.diff(frames)[3:].max())>max(2,round(fps*.1)):continue
        if frames[-1]-frames[0]>max(10,round(fps*.75)):continue
        clock,origin=_time_axis(samples,fps)
        if np.max(np.diff(clock))>gap_limit:continue
        anchor=clock[2];gap=clock[3]-anchor
        bridge=bool(left[-1]['seg']!=right[0]['seg'] or gap>max(3,round(fps*.14)))
        velocities=[];intercepts=[];errors=[]
        for leg,axis in ((left,clock[:3]),(right,clock[3:])):
            ts=axis-anchor
            xy=np.array([[b['x'],b['y']] for b in leg],float)
            v,p=np.linalg.lstsq(np.column_stack([ts,np.ones(len(ts))]),xy,rcond=None)[0]
            error=float(np.linalg.norm(xy-(ts[:,None]*v+p),axis=1).max())
            velocities.append(v);intercepts.append(p);errors.append(error)
        vin,vout=velocities;speed=max(np.linalg.norm(vin),np.linalg.norm(vout))
        if min(np.linalg.norm(vin),np.linalg.norm(vout))<.8 or speed<min_speed:continue
        angle=_angle_deg(vin,vout)
        if angle<max(min_angle,90 if bridge else 35) or max(errors)>max(3.,min(12.,speed*.3)):continue
        delta=vin-vout;den=float(np.dot(delta,delta))
        dt=-float(np.dot(intercepts[0]-intercepts[1],delta))/max(den,1e-6)
        if not -.75<=dt<=gap+.75:continue
        dt=float(np.clip(dt,0,gap))
        pin,pout=intercepts[0]+vin*dt,intercepts[1]+vout*dt
        miss=float(np.linalg.norm(pin-pout))
        if miss>max(5.,min(16.,speed*.4)):continue
        xy=np.array([[b['x'],b['y']] for b in samples],float)
        ts=clock-anchor
        straight=np.linalg.lstsq(np.column_stack([ts,np.ones(len(ts))]),xy,rcond=None)[0]
        straight_error=float(np.mean(np.linalg.norm(xy-(ts[:,None]*straight[0]+straight[1]),axis=1)**2))
        broken_error=float(np.mean(np.square(errors)))
        if straight_error<max(4.,broken_error*3):continue
        frame=float(np.interp(anchor+dt,clock,frames))
        turns.append(dict(frame_exact=float(frame),point=(pin+pout)/2,angle=angle,
                          source='fitted_flight_turn',residual=miss+max(errors),
                          flight_velocities=velocities,gap_bridge=bridge,
                          support_frames=(left[-1]['f'],right[0]['f']),
                          t=origin+(anchor+dt)/fps))
    return turns


def paddle_hits(ball, players, fps, min_angle=30, accel_ratio=1.6, min_speed=3., infer_unseen=False, view='side',max_occlusion_s=.45):
    """Infer contact from measured trajectories bracketing an observed owned face.

    A fast ball can touch between frames or disappear behind the paddle. Fit the
    incoming/outgoing measured segments instead of demanding a visible ball and
    paddle in exactly the same frame. With infer_unseen, a supported turn near
    one player can count as a reviewable estimate without a visible face.
    Forecast-only paths never confirm hits.
    """
    from .paddles import face_distance
    measured = sorted((b for b in ball if b.get('state') == 'det'), key=lambda b: b['f'])
    distinct=[]
    for point in measured:
        previous=distinct[-1] if distinct else None
        if (previous and point['seg']==previous['seg'] and point['f']-previous['f']<=2 and
            math.hypot(point['x']-previous['x'],point['y']-previous['y'])<1.5):continue
        distinct.append(point)
    measured_keys = [b['f'] for b in measured]
    max_gap = max(2, min(6, round(fps*.14)))
    motion = []

    def add(before, current, after, point, frame, vin, vout, source, residual=0.,contact_time=None):
        sin, sout = np.linalg.norm(vin), np.linalg.norm(vout)
        angle = _angle_deg(vin, vout)
        # Perspective and flight drag can slow a ball while it passes a
        # nearby paddle. Only an actual speed increase supports a shallow
        # strike; a speed drop alone is not a racket contact.
        ratio = sout/max(sin,.5)
        # Duplicate encoded frames produce a zero velocity, not a strike.
        if min(sin,sout) < .8 or max(sin, sout) < min_speed or (angle < min_angle and ratio < accel_ratio):
            return
        if residual > max(8.,min(24.,.35*max(sin,sout))):
            return
        # Source time is anchored to actual video PTS, not a UI clock offset.
        t = contact_time if contact_time is not None else current.get('t', current['f']/fps)+(frame-current['f'])/fps
        motion.append({'frame_exact':float(frame), 'point':np.asarray(point),
                       'angle':angle, 'source':source, 't':t, 'residual':residual})

    for before, current, after in zip(measured, measured[1:], measured[2:]):
        if not before['seg'] == current['seg'] == after['seg']:
            continue
        left, right = current['f']-before['f'], after['f']-current['f']
        if not (0 < left <= 2 and 0 < right <= 2):
            continue
        point = np.array([current['x'],current['y']])
        clock,_=_time_axis([before,current,after],fps)
        vin = (point-[before['x'],before['y']])/max(1e-6,clock[1]-clock[0])
        vout = (np.array([after['x'],after['y']])-point)/max(1e-6,clock[2]-clock[1])
        add(before,current,after,point,current['f'],vin,vout,'measured_turn')

    windows=list(zip(measured,measured[1:],measured[2:],measured[3:]))
    windows.extend(zip(distinct,distinct[1:],distinct[2:],distinct[3:]))
    for a,b,c,d in windows:
        if not a['seg'] == b['seg'] == c['seg'] == d['seg']:
            continue
        gaps = [b['f']-a['f'],c['f']-b['f'],d['f']-c['f']]
        # The incoming/outgoing legs must each be observed closely. The
        # contact itself can disappear behind a player for longer than one
        # ordinary sample interval without invalidating both flight legs.
        bridge=gaps[1]>max_gap
        if not (0<gaps[0]<=max_gap and 0<gaps[2]<=max_gap and
                0<gaps[1]<=max(max_gap,round(fps*max_occlusion_s))):
            continue
        clock,origin=_time_axis([a,b,c,d],fps)
        gaps=np.diff(clock)
        if np.any(gaps<=0):continue
        pb,pc = np.array([b['x'],b['y']]),np.array([c['x'],c['y']])
        vin = (pb-[a['x'],a['y']])/gaps[0]
        vout = (np.array([d['x'],d['y']])-pc)/gaps[2]
        if bridge and _angle_deg(vin,vout)<90:continue
        delta = vin-vout
        if np.dot(delta,delta) < 1e-6:
            continue
        # Least-distance time between the two extrapolated measured lines.
        separation = pb-pc+vout*gaps[1]
        dt = -float(np.dot(separation,delta))/float(np.dot(delta,delta))
        if not -.5 <= dt <= gaps[1]+.5:
            continue
        dt = float(np.clip(dt,0,gaps[1]))
        incoming,outgoing = pb+vin*dt,pc+vout*(dt-gaps[1])
        point = (incoming+outgoing)/2
        sample=float(np.interp(clock[1]+dt,clock,[a['f'],b['f'],c['f'],d['f']]))
        previous_count=len(motion)
        add(a,b,d,point,sample,vin,vout,'bracketed_contact',float(np.linalg.norm(incoming-outgoing)),origin+(clock[1]+dt)/fps)
        if bridge and len(motion)>previous_count:
            motion[-1].update(flight_velocities=[vin,vout],gap_bridge=True,
                              support_frames=(b['f'],c['f']))

    motion.extend(fitted_flight_turns(measured,fps,max_occlusion_s,min_angle,min_speed))

    keys = sorted(players)
    candidates = []
    max_df = max(1,min(3,round(fps*.07)))
    for candidate in motion:
        frame,point = candidate['frame_exact'],candidate['point']
        nearby = []
        lo,hi = bisect.bisect_left(keys,frame-max_df),bisect.bisect_right(keys,frame+max_df)
        for key in keys[lo:hi]:
            for person in players[key]:
                for paddle in person.get('paddles', []):
                    if paddle.get('state') != 'det' or paddle.get('owner_id') != person['id']:
                        continue
                    if paddle.get('source') == 'generic_racket' and candidate['angle'] < max(60.,min_angle):
                        continue
                    distance = face_distance(point,paddle)
                    a,b,c,d = paddle['bbox']
                    tolerance = max(4.,min(14.,.25*max(c-a,d-b)))
                    if distance <= tolerance:
                        score = distance/tolerance + .12*abs(key-frame)
                        nearby.append((score,distance,person['id'],paddle,key))
        nearby.sort(key=lambda item:item[0])
        if not nearby:
            # Bridge paddle blur with an observed wrist swing at the measured
            # turn. Without recent faces this requires infer_unseen and is
            # explicitly published as a reviewable trajectory estimate.
            if candidate['angle'] >= max(60.,min_angle):
                history = max(3,round(fps*.4))
                current_key = _nearest_key(keys,int(round(frame)))
                if current_key is not None and abs(current_key-frame) <= 1:
                    for person in players[current_key]:
                        if person.get('state','det') != 'det':continue
                        pid=person['id']
                        if not person.get('bbox'):continue
                        a,b,c,d=person['bbox'];size=max(c-a,d-b,1)
                        seeds=[]
                        left=bisect.bisect_left(keys,frame-history)
                        right=bisect.bisect_right(keys,frame+history)
                        for key in keys[left:right]:
                            if any(p['id']==pid and any(face.get('state')=='det' and face.get('owner_id')==pid
                                   and face.get('source')!='generic_racket' for face in p.get('paddles',[]))
                                   for p in players[key]):seeds.append(key)
                        if len(seeds)<2 and not infer_unseen:continue
                        if len(seeds)<2 and view=='side':
                            if point[1]>=d-.18*(d-b):continue
                            vels=candidate.get('flight_velocities')
                            if vels is not None and vels[0][1]>1.2 and vels[1][1]<vels[0][1]*.45 and vels[1][1]<-.25:
                                continue
                        if _paddle_elsewhere(point,players,keys,pid,frame,fps):continue
                        grip=_paddle_hand(players,keys,pid,frame,fps)
                        for wrist in ((grip,) if grip else (9,10)):
                            kpts=person.get('kpts',[])
                            if len(kpts)<=wrist or kpts[wrist][2]<.7:continue
                            hand=np.asarray(kpts[wrist][:2]);distance=float(np.linalg.norm(hand-point))
                            radius=max(6.,min(25.,size*.12))
                            if distance>radius:continue
                            swinging=False
                            for key in keys[max(0,bisect.bisect_left(keys,current_key-3)):bisect.bisect_left(keys,current_key)]:
                                for old in players[key]:
                                    old_kpts=old.get('kpts',[])
                                    if old['id']==pid and len(old_kpts)>wrist and old_kpts[wrist][2]>=.7:
                                        speed=np.linalg.norm(hand-old_kpts[wrist][:2])/max(1,current_key-key)
                                        if speed>=max(2.,size*.025):swinging=True
                            if swinging:
                                weak={'bbox':None,'source':'wrist_bridge' if len(seeds)>=2 else 'wrist_motion',
                                      'owner_source':'measured_wrist_swing'}
                                nearby.append((distance/radius+.5,distance,pid,weak,current_key))
            nearby.sort(key=lambda item:item[0])
        if not nearby and infer_unseen:
            inferred=_trajectory_owner(candidate,measured,measured_keys,players,keys,fps,view)
            if inferred is not None:nearby.append(inferred)
        if not nearby:
            continue
        score,distance,owner,paddle,paddle_frame = nearby[0]
        if not _owner_continuity(owner,candidate,players,keys,fps):continue
        rivals = [item for item in nearby[1:] if item[2] != owner]
        if rivals and rivals[0][0]-score < .2:
            continue
        inferred=paddle.get('source') in ('trajectory_inference','wrist_motion')
        candidates.append({'type':'hit','source':'trajectory_inference' if inferred else 'paddle_contact',
                           'needs_review':inferred,
                           'confidence':('low' if paddle.get('source') in ('generic_racket','wrist_bridge','wrist_motion','trajectory_inference') else 'estimated'),
                           'frame':int(round(frame)),'frame_exact':float(frame),'t':candidate['t'],
                           'image_xy':point.tolist(),'player_id':owner,'paddle_bbox':paddle['bbox'],
                           'paddle_frame':paddle_frame,'motion_evidence':('wrist_swing_with_recent_paddle' if paddle.get('source')=='wrist_bridge' else 'wrist_swing_at_measured_turn' if paddle.get('source')=='wrist_motion' else candidate['source']),
                           'paddle_evidence':paddle.get('source','custom_face'),
                           'owner_source':paddle.get('owner_source'),
                           'occlusion_bridge':candidate.get('gap_bridge',False),
                           'dist_px':round(distance,2),'angle_change':round(candidate['angle'],1),
                           '_score':score+.1*candidate['residual']})
    episodes=[]
    for candidate in sorted(candidates,key=lambda e:e['frame_exact']):
        previous = next((group for group in reversed(episodes)
                         if group[-1]['player_id']==candidate['player_id']),None)
        if previous and candidate['frame_exact']-previous[-1]['frame_exact'] <= max(2,round(fps*.16)):
            previous.append(candidate)
        else:
            episodes.append([candidate])
    hits=[min(group,key=lambda e:(e['_score'],-e['angle_change'])) for group in episodes]
    for hit in hits:hit.pop('_score',None)
    return sorted(hits,key=lambda e:e['frame_exact'])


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
        # In a baseline perspective the ball can keep moving down the image
        # after a bounce while its vertical speed drops sharply. It need not
        # reverse its image-y direction. Ground verification still fits both
        # measured legs and rejects racket turns and smooth airborne arcs.
        forward=detect_side_ground_impulses(ball,fps,e['bounce_win'],e['bounce_min_vy'])
        isolated=detect_side_isolated_floor_turns(ball,players or {},fps,e['bounce_win'],e['bounce_min_vy'])
        bounces=_nms(bounces+forward+isolated,key=lambda c:c['_score'],min_sep=2*e['bounce_win'])
    else:
        bounces = detect_bounces_speed_drop(ball, fps, e["bounce_win"], tuple(e["speed_drop_ratio"]), e["speed_drop_max_angle"])
    hits = paddle_hits(ball, players, fps, e['hit_min_angle'], e['hit_accel_ratio'],
                       e['hit_min_speed'], infer_unseen=e.get('infer_unseen_hits',True),view=view,
                       max_occlusion_s=e.get('hit_max_occlusion_s',.45)) if players else []
    # A half-volley can follow a real bounce within a few frames. Preserve the
    # candidate for visual ground verification instead of erasing it by time.
    for b in bounces:b['near_hit']=any(abs(b['frame_exact']-h['frame_exact'])<=3 for h in hits)
    for b in bounces:
        b.pop("_score", None)
        if H is not None:
            fit_error = H.meta.get('rms_cm')
            try:
                fit_ok = fit_error is not None and (math.isfinite(float(fit_error)) and 0 <= float(fit_error) <= c.get('max_calibration_rms_cm', 4.))
            except (ValueError, TypeError):
                fit_ok = False
            if fit_ok:
                b.update(line_call(H.image_to_court([b["image_xy"]])[0], c["contact_radius_m"], c["close_band_m"]))
            else:
                b.update(needs_review=True, line_call_reason='calibration_fit_error')
    faults = detect_foot_faults(hits, bounces, players, fps, c["foot_margin_m"], c["rally_gap_s"]) if players else []
    for fault in faults:fault.update(needs_review=True,confidence='candidate')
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
    top_b = [e for e in top["events"] if e["type"] == "bounce" and e.get('ground_contact')=='confirmed']

    def judge(H, ball, f_exact):
        p = ball_position_at(ball, f_exact)
        if p is None or H is None:
            return None
        lc = line_call(H.image_to_court([p])[0], c["contact_radius_m"], c["close_band_m"])
        lc["image_xy"] = [round(float(p[0]), 1), round(float(p[1]), 1)]
        return lc

    for e in [e for e in side["events"] if e["type"] == "bounce" and e.get('ground_contact')=='confirmed']:
        t = e["t"]
        res_side = {k: e[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in e}
        res_top = judge(H_top, top["ball"], (t + offset_s) * fps_top)
        for j, tb in enumerate(top_b):
            if abs(tb["t"] - (t + offset_s)) <= fz["match_tol_s"]:
                used_top.add(j)
        final = res_top if (fz["prefer"] == "top" and res_top) else (res_side or res_top)
        item = {"t": t, "source": "side+top" if res_top else "side", "side": res_side or None, "top": res_top,
                "final": final, "confidence": e["confidence"]}
        if res_side and res_top and "court_xy" in res_side and "verdict" in res_side:
            d = float(np.hypot(res_side["court_xy"][0] - res_top["court_xy"][0], res_side["court_xy"][1] - res_top["court_xy"][1]))
            item["disagreement_m"] = round(d, 3)
            item["cameras_agree"] = d <= fz["agree_tol_m"] and res_side["verdict"] == res_top["verdict"]
            if not item["cameras_agree"]:
                item["needs_review"] = True
        else:
            item.update(cameras_agree=False, needs_review=True)
        out.append(item)
    for j, tb in enumerate(top_b):
        if j not in used_top:
            out.append({"t": tb["t"] - offset_s, "source": "top_only", "side": None,
                        "top": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in tb},
                        "final": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call") if k in tb},
                        "confidence": "low", "needs_review": True})
    if c.get("strict_var", False):
        from .adjudication import strict_candidate
        out = [strict_candidate(item) for item in out]
    return sorted(out, key=lambda x: x["t"])


def timestamp_stream_events(events,ball,frame_times,fps,accel_ratio=1.6,min_angle=30):
    """Use source PTS, including when received frames have unequal spacing.

    A longer network/inference interval is not an acceleration of the ball.
    Keep sample indices for window association and actual times for rules.
    """
    keys=sorted(frame_times)
    if not keys:return events
    pts=[frame_times[k] for k in keys]
    measured=[p for p in ball if p.get('state')=='det' and p.get('t') is not None]
    result=[]
    for original in events:
        e=dict(original);f=e['frame_exact'];e['t']=float(np.interp(f,keys,pts))
        if e['type']=='hit' and e.get('angle_change',180)<min_angle:
            span=max(2,min(4,round(fps*.14)))
            legs=([p for p in measured if f-span<=p['f']<=f],[p for p in measured if f<=p['f']<=f+span])
            speeds=[]
            for leg in legs:
                if len(leg)<2 or leg[-1]['t']<=leg[0]['t']:break
                ts=np.array([p['t']-e['t'] for p in leg])*fps
                xy=np.array([[p['x'],p['y']] for p in leg])
                v=np.linalg.lstsq(np.column_stack([ts,np.ones(len(ts))]),xy,rcond=None)[0][0]
                speeds.append(float(np.linalg.norm(v)))
            if len(speeds)==2 and speeds[1]/max(speeds[0],.5)<accel_ratio:continue
        result.append(e)
    return result
