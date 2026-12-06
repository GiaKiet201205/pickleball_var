import unittest
from unittest.mock import MagicMock
from types import SimpleNamespace
from pickvar.detectors import PoseTracker
from pickvar.tracker import PlayerTracker
import numpy as np
from unittest.mock import patch


def people(n):return [dict(bbox=[x*20,20,x*20+15,60],conf=.8,kpts=[]) for x in range(n)]


class OnlinePeopleTests(unittest.TestCase):
    def detector(self,n):
        d=PoseTracker.__new__(PoseTracker);d.view='side';d.player_count=4;d.person_imgsz=960;d.det_model=object();d.det_classes=[0]
        d.player_conf=.15;d.topdown_tiles=False
        d.tracker=SimpleNamespace(new_track_conf=.3,tracks={},previous_gray=None,next_id=1);d.scene=object()
        d.prepare_frame=MagicMock();d._pose_people=MagicMock(return_value=people(n))
        d._scene_filter=lambda p:p;d._nms=lambda p:p;d._predict_views=MagicMock(return_value=people(4-n))
        d.track=lambda frame,p:p;d.recover=MagicMock(side_effect=lambda frame,p:p)
        return d
    def test_all_four_verified_pose_players_avoid_redundant_detector(self):
        d=self.detector(4);self.assertEqual(len(d.stream_frame(None)),4);d._predict_views.assert_not_called()
    def test_missing_pose_player_uses_general_detector_instead_of_hiding_person(self):
        d=self.detector(3);self.assertEqual(len(d.stream_frame(None)),4);d._predict_views.assert_called_once()
    def test_weak_pose_detection_does_not_count_as_all_players(self):
        d=self.detector(4);d._pose_people.return_value[3]['conf']=.1
        d.stream_frame(None);d._predict_views.assert_called_once()

    def test_unknown_court_keeps_general_detector_fallback(self):
        d=self.detector(4);d.scene=None;d.stream_frame(None);d._predict_views.assert_called_once()

    def test_pose_role_rejection_after_tracking_still_runs_general_fallback(self):
        d=self.detector(4);d.track=MagicMock(side_effect=[people(3),people(4)])
        self.assertEqual(len(d.stream_frame(None)),4);d._predict_views.assert_called_once()

    def test_top_specialist_skips_rotated_passes_only_when_all_players_survive(self):
        d=self.detector(4);d.view='topdown';d.specialist_model=object();d.top_imgsz=640
        d._predict_views.return_value=people(4)
        self.assertEqual(len(d.stream_frame(None)),4)
        self.assertEqual(d.live_person_path,'top_specialist_all_players')
        d._predict_views.assert_called_once_with(d.specialist_model,None,640,None)

    def test_top_missing_player_keeps_general_recovery_on_current_frame(self):
        d=self.detector(4);d.view='topdown';d.specialist_model=object();d.top_imgsz=640
        d._predict_views.side_effect=[people(3),people(4)]
        self.assertEqual(len(d.stream_frame(np.zeros((90,160,3),np.uint8))),4)
        self.assertIs(d._predict_views.call_args_list[1].args[0],d.det_model)


class ObservedTrackingTests(unittest.TestCase):
    def test_strong_unambiguous_observation_keeps_id_without_redundant_flow(self):
        tracker=PlayerTracker();tracker.skip_flow_when_observed=True
        frame=np.zeros((140,140,3),np.uint8)
        first=tracker.update(frame,[dict(bbox=[20,20,60,100],conf=.9)])[0]
        with patch('cv2.goodFeaturesToTrack') as flow:
            second=tracker.update(frame,[dict(bbox=[22,20,62,100],conf=.9)])[0]
        flow.assert_not_called();self.assertEqual(first['id'],second['id']);self.assertEqual(second['state'],'det')
        self.assertEqual(second['bbox'],[22,20,62,100])

    def test_weak_observation_keeps_existing_image_motion_fallback(self):
        tracker=PlayerTracker();tracker.skip_flow_when_observed=True
        frame=np.zeros((140,140,3),np.uint8)
        tracker.update(frame,[dict(bbox=[20,20,60,100],conf=.9)])
        with patch('cv2.goodFeaturesToTrack',return_value=None) as flow:
            tracker.update(frame,[dict(bbox=[22,20,62,100],conf=.1)])
        flow.assert_called()


class SlotRecoveryTests(unittest.TestCase):
    def test_unobserved_slot_cannot_block_a_real_player_after_motion_gap(self):
        tracker=PlayerTracker(max_players=4,max_missed=30,hold_missed=2)
        tracker.skip_flow_when_observed=True;tracker.prefer_observed_slots=True
        image=np.zeros((140,740,3),np.uint8)
        def box(x):return dict(bbox=[x,20,x+40,100],conf=.9)
        first=tracker.update(image,[box(x) for x in (20,180,340,500)])
        stable_ids={p['id'] for p in first[:3]}
        with patch('cv2.goodFeaturesToTrack',return_value=None):
            for _ in range(4):result=tracker.update(image,[box(x) for x in (20,180,340,660)])
        self.assertEqual(len(result),4)
        self.assertTrue(stable_ids.issubset({p['id'] for p in result}))
        self.assertTrue(any(p['bbox'][0]==660 and p['state']=='det' for p in result))
