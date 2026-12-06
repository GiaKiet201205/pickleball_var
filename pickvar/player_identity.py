"""Persistent public player slots from appearance and timed motion, per session."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def appearance(frame,box):
    h,w=frame.shape[:2];a,b,c,d=np.rint(box).astype(int)
    crop=frame[max(0,b):min(h,d),max(0,a):min(w,c)]
    if crop.size<12:return None
    crop=cv2.resize(crop,(32,32));hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    # Central pixels reduce the influence of court paint and extended shadows.
    hsv=hsv[4:28,4:28]
    hist=cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256]).ravel()
    return np.sqrt(hist/max(1.,hist.sum()))


def torso_appearance(frame,person):
    """Clothing inside measured shoulders/hips, excluding legs and court."""
    kpts=person.get('kpts',[])
    if len(kpts)<13 or any(kpts[i][2]<.5 for i in (5,6,11,12)):return None
    h,w=frame.shape[:2]
    polygon=np.rint([kpts[i][:2] for i in (5,6,12,11)]).astype(np.int32)
    polygon[:,0]=np.clip(polygon[:,0],0,w-1);polygon[:,1]=np.clip(polygon[:,1],0,h-1)
    left,top,width,height=cv2.boundingRect(polygon)
    if width*height<25 or cv2.contourArea(cv2.convexHull(polygon))<12:return None
    patch=frame[top:top+height,left:left+width]
    mask=np.zeros(patch.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,cv2.convexHull(polygon-[left,top]),255)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],mask,[12,4,4],[0,180,0,256,0,256]).ravel()
    return np.sqrt(hist/max(1.,hist.sum()))


class PlayerIdentity:
    def __init__(self,mode):
        self.count=2 if mode=='singles' else 4
        self.slots={}

    def reset_motion(self):
        for slot in self.slots.values():slot.update(time=None,raw=None,velocity=np.zeros(2))

    def update(self,frame,people,t):
        h,w=frame.shape[:2];candidates=[]
        for p in people:
            if p.get('state','det')!='det':continue
            a,b,c,d=p['bbox'];xy=np.array([(a+c)/2/w,(b+d)/2/h])
            feature=appearance(frame,p['bbox'])
            if p.get('player_candidate') is False:
                known=next((slot for slot in self.slots.values() if slot['raw']==p['id'] and slot['time'] is not None and 0<=t-slot['time']<.5),None)
                if known is None or np.linalg.norm(xy-known['xy'])>.1:continue
                if feature is None or min((np.linalg.norm(feature-g) for g in known['gallery']),default=2.)>.8:continue
            scene=p.get('scene_xy');near=(scene[1]<.5) if scene is not None else xy[1]>=.5
            x=scene[0] if scene is not None else xy[0]
            candidates.append((p,xy,feature,near,x,torso_appearance(frame,p)))
        if not candidates:return self._held(people,t,[])
        cost=np.zeros((self.count,len(candidates)))
        for index in range(self.count):
            near=index<(1 if self.count==2 else 2)
            for j,(p,xy,feature,observed_near,x,torso) in enumerate(candidates):
                slot=self.slots.get(index)
                if p.get('player_candidate') is False and (slot is None or slot['raw']!=p['id']):
                    cost[index,j]=1e6;continue
                if slot is None:
                    horizontal=0 if self.count==2 else abs(x-(.25 if index%2==0 else .75))
                    cost[index,j]=1.6+horizontal*.3+(0 if near==observed_near else 3.)
                    continue
                distances=[float(np.linalg.norm(feature-old)) for old in slot['gallery']] if feature is not None else []
                visual=min(distances,default=.6)
                if visual>.8:cost[index,j]=1e6;continue
                torso_gallery=slot.get('torso_gallery',[])
                if torso is not None and torso_gallery:
                    clothing=min(float(np.linalg.norm(torso-g)) for g in torso_gallery)
                    if clothing>.85:cost[index,j]=1e6;continue
                dt=max(0.,t-slot['time']) if slot['time'] is not None else 0.
                predicted=slot['xy']+slot['velocity']*min(dt,.35)
                distance=float(np.linalg.norm(xy-predicted))
                a,b,c,d=p['bbox'];size=max((c-a)/w,(d-b)/h)
                other_visual=min((float(np.linalg.norm(feature-g)) for k,s in self.slots.items()
                                  if k!=index for g in s['gallery']),default=0.) if feature is not None else 0.
                distinctive=visual<.25 and other_visual>visual+.35
                if slot['time'] is not None and 0<dt<.6 and distance>max(.07,size*.9,dt*.7) and not distinctive:
                    cost[index,j]=1e6;continue
                motion=min(1.,distance*4)
                continuity=p['id']==slot['raw'] and dt<.6
                crossing=sum(np.linalg.norm(xy-other[1])<.12 for other in candidates)>1
                # Appearance wins over nearest-position when teammates cross.
                cost[index,j]=visual*1.7+motion*.65-(.18 if continuity and not crossing else 0)
                if near!=observed_near:cost[index,j]+=.65
        rows,cols=linear_sum_assignment(cost);output=[]
        for index,j in zip(rows,cols):
            index=int(index);p,xy,feature,near,x,torso=candidates[int(j)]
            old=self.slots.get(index)
            if cost[index,j]>2.6:continue
            velocity=np.zeros(2)
            if old and old['time'] is not None and 0<t-old['time']<.6:
                velocity=.5*old['velocity']+.5*(xy-old['xy'])/(t-old['time'])
            gallery=list(old['gallery']) if old else []
            # Keep several views of the same clothing, without accumulating
            # one new descriptor on every frame of a long match.
            difference=min((np.linalg.norm(feature-g) for g in gallery),default=0.) if feature is not None else 0.
            if feature is not None and (not gallery or .15<difference<.65 and p.get('player_candidate') is not False):
                gallery=(gallery+[feature])[-12:]
            torso_gallery=list(old.get('torso_gallery',[])) if old else []
            if torso is not None and p.get('player_candidate') is not False:
                difference=min((np.linalg.norm(torso-g) for g in torso_gallery),default=0.)
                if not torso_gallery or .15<difference<.55:torso_gallery=(torso_gallery+[torso])[-12:]
            for other_index,other in self.slots.items():
                if other_index!=index and other['raw']==p['id']:other['raw']=None
            self.slots[index]=dict(xy=xy,velocity=velocity,gallery=gallery,torso_gallery=torso_gallery,time=t,raw=p['id'])
            output.append(dict(p,id=index+1,detector_track_id=p['id']))
        return self._held(people,t,output)

    def _held(self,people,t,output):
        assigned={p['id'] for p in output}
        for index,slot in self.slots.items():
            if index+1 in assigned or slot['time'] is None or not 0<=t-slot['time']<.4:continue
            person=next((p for p in people if p['id']==slot['raw'] and p.get('state')=='pred'),None)
            if person:output.append(dict(person,id=index+1,detector_track_id=person['id']))
        return output
