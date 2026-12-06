"""Prepare real main-camera frames for ball labels; never invent labels or train.

python scripts/20_prepare_primary_side.py --video data/videos/side/output.webm --count 30 --end 180
python scripts/03_label_ball.py --cam side_main
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import cv2
import numpy as np
from pickvar.config import load_config,path_of
from pickvar.primary_view import PrimaryViewGate


def prepare(video,count=30,start=0,end=None):
    if count<1 or start<0:raise ValueError('count > 0 và start >= 0')
    cfg=load_config();folder=path_of(cfg,'frames')/'side_main'
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('labels','prelabels'):(path_of(cfg,name)/'side_main').mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS) or 30
    duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps;stop=min(duration-.1,end if end is not None else duration-.1)
    if stop<=start:cap.release();raise ValueError('Khoảng video rỗng')
    token=hashlib.sha256(str(Path(video).resolve()).encode()).hexdigest()[:10]
    gate=PrimaryViewGate(fps);items=[];rejected=[]
    try:
        # Spread labels over time blocks, not consecutive near-identical frames.
        for t in np.linspace(start,stop,count*3):
            f=round(float(t)*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read()
            if not ok:continue
            # Sparse samples cannot inherit the prior sample's acceptance.
            gate.last_good=None
            if not gate.update(f,frame):rejected.append(dict(frame=f,time=float(t),reason=gate.reason));continue
            name=f'{token}_{f:06d}.jpg';target=folder/name
            if not target.exists():cv2.imwrite(str(target),frame,[cv2.IMWRITE_JPEG_QUALITY,94])
            items.append(dict(image=name,frame=f,time=f/fps,label_required=True))
            if len(items)>=count:break
    finally:cap.release()
    manifest=dict(video=str(Path(video).resolve()),fps=fps,images=items,excluded=rejected,
                  labels_generated=False,training_started=False,
                  instructions='Gán nhãn bóng thật bằng scripts/03_label_ball.py --cam side_main; không dùng nhãn vợt làm nhãn bóng.')
    destination=folder/f'{token}_manifest.json';destination.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(f'Đã chuẩn bị {len(items)} ảnh góc chính, bỏ {len(rejected)} ảnh góc khác. Chưa tạo nhãn/train.\n{destination}')
    return manifest


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',required=True);ap.add_argument('--count',type=int,default=30)
    ap.add_argument('--start',type=float,default=0);ap.add_argument('--end',type=float)
    args=ap.parse_args();cv2.setNumThreads(2)
    prepare(args.video,args.count,args.start,args.end)
