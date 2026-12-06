"""Select detector geometry from visual court evidence, never filenames."""
import cv2
from .court_detection import detect_court_from_lines,detect_top_court


def camera_from_frame(frame):
    top=detect_top_court(frame)
    if top is not None:return 'top',top.quality
    side=detect_court_from_lines(frame)
    if side is not None:return 'side',side.quality
    return None,0.


def resolve_camera(video,requested='auto'):
    cap=cv2.VideoCapture(str(video));votes=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS) or 30
        # Intros/fades must not decide the geometry for the entire upload.
        for seconds in (0,.5,1.,2.,4.,8.):
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(fps*seconds));ok,frame=cap.read()
            if not ok:continue
            camera,quality=camera_from_frame(frame)
            if camera is not None:
                votes.append((camera,quality))
                agreed=[q for c,q in votes if c==camera]
                if len(agreed)>=2:
                    return camera,{'requested':requested,'effective':camera,'evidence':'court_geometry',
                                   'corrected':requested not in ('auto',camera),'support':round(sum(agreed)/len(agreed),3)}
    finally:cap.release()
    fallback=requested if requested in ('top','side') else 'side'
    return fallback,{'requested':requested,'effective':fallback,'evidence':'unresolved',
                     'corrected':False,'support':0.}
