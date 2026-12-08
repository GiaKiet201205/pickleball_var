"""Independent image-space fixtures; not real-world accuracy validation."""
import cv2
import numpy as np

from pickvar.video_bounce import validate_geometry, fit_bounce_candidates, geometry_at


def test_rectangle_without_kitchen_is_not_court():
    image = np.zeros((500,800,3),np.uint8)
    corners = np.float32([[220,80],[580,80],[720,440],[80,440]])
    cv2.polylines(image,[corners.astype(int)],True,(255,255,255),4)
    assert validate_geometry(image,corners) is None


def test_blank_frame_rejected():
    image = np.zeros((500,800,3),np.uint8)
    assert validate_geometry(image,[[220,80],[580,80],[720,440],[80,440]]) is None


def make_track(y, states=None, frames=None):
    frames = list(range(len(y))) if frames is None else frames
    return [dict(f=f,t=f/60,x=100+4*f,y=v,seg=1,scene=0,radius_px=3,
                 state=states[i] if states else "det") for i,(f,v) in enumerate(zip(frames,y))]


def test_fractional_impact_from_measured_legs():
    track = make_track([100,108,116,119,113,107])
    candidates = fit_bounce_candidates(track,60)
    assert len(candidates) == 1
    event = candidates[0]
    assert 2 < event["frame_exact"] < 3
    assert abs(event["ball_center_px"][1]-122.285714) < .01
    assert event["ground_contact"] == "candidate"


def test_smooth_flight_and_interpolation_rejected():
    assert not fit_bounce_candidates(make_track([100,107,112,115,116,115]),60)
    assert not fit_bounce_candidates(make_track([100,108,116,119,113,107],
                                                ["det","det","interp","det","det","det"]),60)
    assert not fit_bounce_candidates(make_track([100,108,116,119,113,107],
                                                frames=[0,1,2,15,16,17]),60)


def test_no_projection_across_failed_detection_or_scene_change():
    a = dict(corners=[[220,80],[580,80],[720,440],[80,440]],H=np.eye(3).tolist(),
             scene=0,view="perspective",coverage="full")
    assert geometry_at({0:a,15:None,30:a},10,60) is None
    assert geometry_at({0:a,15:dict(a,scene=1)},10,60) is None
    assert geometry_at({0:a},10,60) is None
    assert geometry_at({0:a,15:a},10,60) is not None


def test_full_court_paint_support():
    # A manually drawn overhead court, independent of the fitting routine.
    image = np.full((600,400,3),(45,110,45),np.uint8)
    corners = np.float32([[100,60],[300,60],[300,500],[100,500]])
    cv2.polylines(image,[corners.astype(int)],True,(255,255,255),3)
    for y in (210,350):
        cv2.line(image,(100,y),(300,y),(255,255,255),3)
    cv2.line(image,(200,60),(200,210),(255,255,255),3)
    cv2.line(image,(200,350),(200,500),(255,255,255),3)
    assert validate_geometry(image,corners) is not None
