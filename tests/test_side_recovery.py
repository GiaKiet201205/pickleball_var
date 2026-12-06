import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from pickvar.side_ball import SideBallRecovery
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker,apply_near_half_calls
from pickvar.config import load_config
from tests import test_near_court as geometry


class SideRecoveryTests(unittest.TestCase):
    def recovery(self):
        r=SideBallRecovery()
        r.corners=[[40,40],[160,40],[195,190],[5,190]]
        return r

    def frame(self,x=None,y=90):
        image=np.full((200,200,3),(120,80,50),np.uint8)
        if x is not None:cv2.circle(image,(x,y),2,(240,240,240),-1)
        return image

    def test_actual_shadowed_wide_baseline_detects_full_court_with_near_calls(self):
        frame=cv2.imread(str(Path(__file__).parent/'fixtures/atlanta_shadow_baseline.jpg'))
        gate=PrimaryViewGate(30)
        self.assertTrue(gate.update(0,frame))
        self.assertGreater(gate.detected.quality,.85)
        tracker=NearCourtTracker(30)
        snapshot,_=tracker.update(0,frame,detected=gate.detected)
        self.assertEqual(snapshot['scope'],'near')
        np.testing.assert_allclose(gate.detected.corners,[[495,175],[800,175],[1255,645],[24,645]],atol=18)

    def test_white_ball_needs_repeated_measured_motion_and_spans_both_halves(self):
        for y in (55,150):
            r=self.recovery();self.assertEqual(r.update(self.frame(),[]),[])
            self.assertEqual(r.update(self.frame(75,y),[]),[])
            self.assertEqual(r.update(self.frame(80,y),[]),[])
            found=r.update(self.frame(85,y),[])
            self.assertEqual(len(found),1)
            np.testing.assert_allclose(found[0][:2],[85,y],atol=.5)

    def test_static_graphic_missing_ball_and_player_clothing_cannot_seed_ball(self):
        for mode in ('static','clothing','outside'):
            r=self.recovery();r.update(self.frame(),[])
            if mode=='clothing':r.people=[dict(bbox=[50,60,120,120])]
            for x in (75,80,85,90,95):
                image=self.frame(75 if mode=='static' else x,10 if mode=='outside' else 90)
                self.assertEqual(r.update(image,[]),[])
        r=self.recovery();r.update(self.frame(),[])
        for x in (75,80,85):r.update(self.frame(x),[])
        self.assertEqual(r.update(self.frame(),[]),[])

    def test_top_does_not_enter_shadow_paint_recovery(self):
        frame=self.frame()
        with patch('pickvar.court_detection._detect_baseline_lines',return_value=None) as detect:
            from pickvar.court_detection import detect_court_from_lines
            detect_court_from_lines(frame,'topdown')
        detect.assert_called_once_with(frame,'topdown')

    def test_automatic_side_close_call_requires_review_and_far_half_has_no_verdict(self):
        helper=geometry.NearCourtTests();snap=helper.snapshot();snap[0].update(view='side',scope='near')
        for x,y,expected in [(0,2,'REVIEW'),(3,2,'IN'),(-.5,2,'OUT'),(3,9,None)]:
            event=helper.bounce(x,y)
            called=apply_near_half_calls([event],{},snap,30,load_config(),automatic=True)[0]
            self.assertEqual(called.get('verdict'),expected)
