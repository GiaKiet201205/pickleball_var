"""Reviewable rules 10.D.1/2; two detected contacts do not always mean a fault."""
import bisect
import numpy as np


def observed_stroke_continuity(first,second,players,fps):
    if not players or first.get('player_id')!=second.get('player_id'):return 'unknown'
    start,end=first['frame_exact'],second['frame_exact']
    if not 0<end-start<=fps*.6:return 'unknown'
    keys=sorted(players);lo=bisect.bisect_left(keys,start);hi=bisect.bisect_right(keys,end)
    observations=[]
    for f in keys[lo:hi]:
        person=next((p for p in players[f] if p.get('id')==first.get('player_id') and p.get('state','det')=='det'),None)
        faces=[p for p in person.get('paddles',[]) if p.get('state','det')=='det' and p.get('source','custom_face')=='custom_face'] if person else []
        if len(faces)!=1:continue
        a,b,c,d=faces[0]['bbox'];observations.append((f,[(a+c)/2,(b+d)/2]))
    if len(observations)<5:return 'unknown'
    frames=np.array([o[0] for o in observations]);points=np.array([o[1] for o in observations])
    if frames[0]-start>2 or end-frames[-1]>2 or max(np.diff(frames))>max(2,fps*.05):return 'unknown'
    velocity=np.diff(points,axis=0)/np.diff(frames)[:,None]
    early=velocity[:2].mean(axis=0);late=velocity[-2:].mean(axis=0)
    speed0,speed1=np.linalg.norm(early),np.linalg.norm(late)
    if min(speed0,speed1)<1:return 'unknown'
    cosine=float(np.dot(early,late)/(speed0*speed1))
    if cosine<.25:return 'separate_strokes'
    axis=(points[-1]-points[0]);length=np.linalg.norm(axis)
    if length<4:return 'unknown'
    forward=velocity@(axis/length)
    if cosine>.8 and np.all(forward>-.15*max(speed0,speed1)) and np.mean(forward>.2)>.85:
        return 'continuous_same_direction'
    return 'unknown'


def adjudicate_strokes(events,mode='doubles',players=None,fps=30,detect_faults=True):
    if not detect_faults:
        result=[]
        for event in events:
            item=dict(event)
            if item['type']=='hit':
                for key in ('fault','verdict','rule_reason','rule','rule_candidate','stroke_rule','stroke_rule_number','stroke_continuity'):
                    item.pop(key,None)
            result.append(item)
        return result
    result=[];previous=None;scene=None;last_time=None;dead_at=None
    for original in sorted(events,key=lambda e:e['frame_exact']):
        e=dict(original);result.append(e)
        if e.get('scene_id')!=scene or last_time is not None and e['t']-last_time>4:
            previous=None;dead_at=None;scene=e.get('scene_id')
        if e['type'] not in ('hit','bounce'):continue
        last_time=e['t']
        if e['type']=='bounce':
            if dead_at is not None:
                e['after_rally_end']=True;e.pop('verdict',None)
            elif e.get('verdict')=='OUT':previous=None
            continue
        if dead_at is not None:
            if e['t']-dead_at<1:continue
            previous=None;dead_at=None
        if e.get('shot_kind')=='serve':previous=None
        label=e.get('player_label');team=e.get('team')
        if team is None and label:
            team=('A' if label=='P1' else 'B') if mode=='singles' else ('A' if label in ('P1','P2') else 'B')
        e['team']=team
        same=previous is not None and team is not None and previous.get('team')==team
        if same and previous.get('player_label') and label:
            two_people=label!=previous['player_label']
            owned=lambda hit:hit.get('source')=='paddle_contact' and hit.get('paddle_evidence')=='custom_face' and not hit.get('occlusion_bridge')
            if two_people and mode=='doubles':
                e.update(stroke_rule='two_partners_hit',stroke_rule_number='10.D.2')
                if owned(previous) and owned(e):
                    e.update(fault=True,verdict='OUT',rule_reason='two_partners_hit',rule='10.D.2',needs_review=True)
                    dead_at=e['t']
                else:e.update(rule_candidate='two_partners_hit',needs_review=True)
            elif not two_people:
                continuity=observed_stroke_continuity(previous,e,players or {},fps)
                e['stroke_continuity']=continuity
                if continuity=='continuous_same_direction':e.update(stroke_rule='legal_continuous_double_contact')
                elif continuity=='separate_strokes' and owned(previous) and owned(e):
                    e.update(fault=True,verdict='OUT',rule_reason='separate_double_hit',rule='10.D.1',needs_review=True)
                    dead_at=e['t']
                else:e.update(rule_candidate='possible_double_hit',needs_review=True)
        previous=e
    return result
