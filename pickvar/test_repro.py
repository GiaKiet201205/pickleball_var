import sys,copy,numpy as np,yaml
sys.path.insert(0,'/home/claude/w/pickvar')
from pickvar.events import compute_events
from pickvar.automatic_calls import estimate_floor_contacts,consolidate_floor_contacts
cfg=yaml.safe_load(open('/home/claude/w/configs/configs/project.yaml'))
cfg['analyze']['events']['bounce_win']=3
fps=30.

def square(cx,cy,r):
    return [[cx-r,cy-r],[cx+r,cy-r],[cx+r,cy+r],[cx-r,cy+r]]

def scene_A():
    """Ball drops toward camera, bounces at floor next to P2; P2's OFF hand reaches the ball,
    the paddle (in the other hand) is visibly far away."""
    ys=[250,290,330,370,410,438,418,400,385,372,360,350]
    xs=[392,391,390,389,388,387,386,385,384,383,382,381]
    ball=[dict(f=i,t=i/fps,x=x,y=y,conf=.9,state='det',seg=1) for i,(x,y) in enumerate(zip(xs,ys))]
    players={}
    for i in range(len(ball)):
        k=[[0,0,0]]*17
        k=[list(v) for v in k]
        k[9]=[160,380,.9]     # paddle hand (viewer-left)
        k[10]=[360,455,.9]    # off hand reaching to the ball
        paddle=dict(bbox=[120,340,200,420],polygon=square(160,380,40),conf=.8,state='det',owner_id=2,owner_source='wrist',source='custom_face')
        players[i]=[dict(id=2,bbox=[150,380,350,640],kpts=k,state='det',paddles=[paddle])]
    return ball,players

def scene_B():
    """Ball drops steeply then continues sideways to the right, far from every player."""
    pts=[(729,369),(732,377),(735,385),(738,393),(741,401),(756,405),(776,408),(796,410),(816,412),(836,414),(856,416),(876,418)]
    ball=[dict(f=i,t=i/fps,x=x,y=y,conf=.9,state='det',seg=1) for i,(x,y) in enumerate(pts)]
    players={i:[dict(id=2,bbox=[458,190,495,335],kpts=[[0,0,0]]*17,state='det',paddles=[]),
                dict(id=3,bbox=[485,150,510,175],kpts=[[0,0,0]]*17,state='det',paddles=[])] for i in range(len(ball))}
    return ball,players

def run(name,scene):
    ball,players=scene
    ev=compute_events(ball,players,None,fps,'side',cfg)
    ev=consolidate_floor_contacts(estimate_floor_contacts(ev,ball,fps,'side',players),ball,fps)
    print(name)
    for e in ev:print('   ',e['type'],e['frame'],e.get('source'),e.get('player_id'),e.get('ground_contact'),e.get('ground_evidence'),e.get('paddle_evidence'))
    if not ev:print('    (không có sự kiện)')
run('A - bóng chạm đất sát P2',scene_A())
run('B - bóng chạm đất xa người, đổi hướng ngang',scene_B())
