"""Measured small-ball recovery for baseline broadcasts with white balls."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


class SideBallRecovery:
    def __init__(self):
        self.corners=None
        self.people=[]
        self.previous=None
        self.paths=[]
        self.active=None

    def update(self,frame,model_points):
        if self.corners is None:return []
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        previous=self.previous
        self.previous=gray
        if previous is None or previous.shape!=gray.shape:
            self.paths=[];self.active=None
            return []
        # Bright scene cuts can leave the detector with stale ball paths.  A
        # heavy threshold avoids clearing valid motion for ordinary replay fades.
        if np.abs(gray.astype(float)-previous).mean()>45:
            self.paths=[];self.active=None
        
        height,width=gray.shape
        scale=max(.5,max(height,width)/1280)
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        white=cv2.inRange(hsv,(0,0,165),(179,105,255))
        yellow=cv2.inRange(hsv,(18,55,140),(85,255,255))
        mask=cv2.bitwise_or(white,yellow)
        # Airborne balls may be above the far baseline. Do not extend into
        # score graphics, audience rows, or the courtside advertising.
        corners=np.asarray(self.corners,float)
        region=np.zeros_like(mask)
        outline=corners.copy();outline[:2,1]-=height*.12
        cv2.fillConvexPoly(region,np.rint(outline).astype(np.int32),255)
        mask=cv2.bitwise_and(mask,region)
        for person in self.people:
            a,b,c,d=person['bbox'];pad=3*scale
            cv2.rectangle(mask,(max(0,int(a-pad)),max(0,int(b-pad))),
                          (min(width-1,int(c+pad)),min(height-1,int(d+pad))),0,-1)
        count,labels,stats,centres=cv2.connectedComponentsWithStats(mask)
        delta=cv2.absdiff(gray,previous)
        points=[]
        for i in range(1,count):
            x,y,w,h,area=stats[i]
            if not 3*scale**2<=area<=100*scale**2 or max(w,h)>24*scale or max(w,h)>min(w,h)*4:continue
            component=labels[y:y+h,x:x+w]==i
            moving=np.count_nonzero((delta[y:y+h,x:x+w]>18)&component)>=max(1,area*.15)
            point=centres[i]
            # Repeated encoded frames can retain an already moving ball.
            if moving or any(np.linalg.norm(point-path['point'])<2*scale for path in self.paths):
                points.append(point)
        paths=self.paths
        cost=np.full((len(paths),len(points)),1e6)
        for i,path in enumerate(paths):
            prediction=path['point']+path['velocity']
            gate=max(14*scale,np.linalg.norm(path['velocity'])*.8) if path['moving'] else 48*scale
            for j,point in enumerate(points):
                distance=np.linalg.norm(point-prediction)
                if distance<=gate:cost[i,j]=distance
        used=set();updated=[]
        if cost.size:
            rows,cols=linear_sum_assignment(cost)
            for i,j in zip(rows,cols):
                if cost[i,j]>=1e6:continue
                path=paths[i];point=points[j];movement=point-path['point']
                if np.linalg.norm(movement)>.75*scale:
                    path['moving']+=1;path['velocity']=movement
                path['point']=point;path['count']+=1
                updated.append(path);used.add(j)
        updated.extend(dict(point=p,velocity=np.zeros(2),count=1,moving=0) for j,p in enumerate(points) if j not in used)
        self.paths=updated
        if model_points:
            # A model observation can immediately seed subsequent image
            # recovery; it remains the preferred source on this frame.
            best=max(model_points,key=lambda p:p[2]);point=np.array(best[:2])
            close=min(updated,key=lambda p:np.linalg.norm(p['point']-point),default=None)
            if close is not None and np.linalg.norm(close['point']-point)<12*scale:
                close['moving']=max(2,close['moving']);close['count']=max(3,close['count']);self.active=close
            return []
        eligible=[p for p in updated if p['count']>=3 and p['moving']>=2]
        if self.active is not None and any(p is self.active for p in eligible):
            chosen=self.active
        elif len(eligible)==1:chosen=eligible[0]
        else:
            self.active=None
            return []
        self.active=chosen
        return [(float(chosen['point'][0]),float(chosen['point'][1]),.5)]
