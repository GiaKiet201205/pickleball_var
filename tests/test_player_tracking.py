"""Regression tests for player dropout recovery; no model/GPU required."""
import sys
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.detectors import PoseTracker
from pickvar.pipeline import _add_court_feet, analyze_camera
from pickvar.config import load_config
from pickvar.court import CourtHomography
from pickvar.tracker import PlayerTracker
from pickvar.player_recovery import CourtForeground
from pickvar.player_scene import PlayerScene, PlayerAppearance, SidePlayerScene
from pickvar.viz import Overlay
from backend.app.main import _assign_player_labels, _player_summary


def detection(box=(20, 20, 60, 60), conf=.8):
    return {'bbox': list(box), 'conf': conf, 'kpts': [[0., 0., 0.] for _ in range(17)]}


class PlayerTrackingTests(unittest.TestCase):
    def test_unknown_side_court_does_not_assign_roles_to_arbitrary_people(self):
        detector = PoseTracker.__new__(PoseTracker)
        detector.view, detector.scene = 'side', None
        detector.tracker = PlayerTracker()
        people = detector._scene_filter([detection(),detection((100,20,140,80))])
        self.assertEqual(detector.tracker.update(np.zeros((100,200,3),np.uint8),people),[])

    def test_side_uses_feet_to_exclude_sideline_official(self):
        scene = SidePlayerScene([[300, 100], [700, 100], [900, 500], [100, 500]])
        self.assertFalse(scene.accepts([920, 160, 980, 300]))
        self.assertTrue(scene.accepts([450, 400, 550, 580]))
        self.assertTrue(scene.accepts([480, 10, 520, 95]))

    def test_sideline_candidate_cannot_start_an_id_or_steal_a_player(self):
        tracker = PlayerTracker()
        frame = np.zeros((400, 400, 3), np.uint8)
        official = dict(detection((150,100,240,290)), player_candidate=False, scene_xy=[1.1,.4])
        self.assertEqual(tracker.update(frame,[official]),[])
        player = dict(detection((100,100,200,300)), court_player=True, scene_xy=[.7,-.2])
        first = tracker.update(frame,[player])[0]
        tracker.update(frame,[official])
        self.assertEqual(set(tracker.tracks),{first['id']})
        self.assertEqual(tracker.tracks[first['id']]['person']['bbox'],player['bbox'])

    def test_baseline_runoff_does_not_make_a_new_sideline_spectator_eligible(self):
        detector=PoseTracker.__new__(PoseTracker);detector.view='side';detector.tracker=PlayerTracker()
        detector.scene=SidePlayerScene([[300,100],[700,100],[900,500],[100,500]])
        # The old rule trusted anyone behind either baseline, even off to
        # the side. Such a detection must not acquire a player role.
        person=detection((970,450,1030,520))
        filtered=detector._scene_filter([person])
        self.assertEqual(len(filtered),1)
        self.assertFalse(filtered[0]['player_candidate'])
        self.assertEqual(detector.tracker.update(np.zeros((600,1100,3),np.uint8),filtered),[])

    def test_wide_association_cannot_promote_an_official_into_another_player_slot(self):
        detector=PoseTracker.__new__(PoseTracker);detector.view='side'
        detector.scene=SidePlayerScene([[300,100],[700,100],[900,500],[100,500]])
        person=dict(detection((940,160,1000,300)),id=8,court_player=True)
        detector.tracker=SimpleNamespace(tracks={8:{'person':person,'court_player':True}})
        filtered=detector._scene_filter([person])
        self.assertEqual(len(filtered),1)
        self.assertFalse(filtered[0]['player_candidate'])

    def test_known_player_can_run_wide_without_a_new_sideline_id(self):
        tracker = PlayerTracker()
        frame = np.zeros((400,400,3),np.uint8)
        player = dict(detection((100,100,200,300)),court_player=True,scene_xy=[.98,.4])
        first = tracker.update(frame,[player])[0]
        wide = dict(detection((105,100,205,300)),player_candidate=False,scene_xy=[1.05,.42])
        second = tracker.update(frame,[wide])[0]
        self.assertEqual(second['id'],first['id'])
        self.assertTrue(second['court_player'])

    def test_cached_official_prediction_is_removed_from_player_slots(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.scene = SidePlayerScene([[300,100],[700,100],[900,500],[100,500]])
        tracker.view = 'side'
        official = dict(detection((920,160,980,300)), id=4, state='pred')
        tracker.tracker = SimpleNamespace(tracks={4:{'person':official}}, update=lambda *args:[official])
        tracker.detect = lambda frame: []
        self.assertEqual(tracker(np.zeros((600,1000,3),np.uint8)),[])
        self.assertFalse(tracker.tracker.tracks)

    def test_side_score_graphic_is_not_part_of_the_court(self):
        frame = np.full((600, 1000, 3), (60, 80, 120), np.uint8)
        cv2.fillConvexPoly(frame, np.int32([[300,100],[700,100],[760,220],[240,220]]), (180,100,30))
        cv2.fillConvexPoly(frame, np.int32([[200,300],[800,300],[900,500],[100,500]]), (180,100,30))
        cv2.rectangle(frame, (10, 540), (200, 590), (180,100,30), -1)
        scene = SidePlayerScene.from_frame(frame)
        self.assertIsNotNone(scene)
        self.assertLess(scene.corners[:, 1].max(), 530)
        self.assertFalse(scene.accepts([920, 160, 980, 300]))

    def test_small_ball_candidate_cannot_create_player(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.scene, tracker.view = None, 'topdown'
        body = dict(detection((100, 100, 180, 200)), id=1)
        tracker.tracker = SimpleNamespace(tracks={1: {'person': body}})
        tracker._ball_detections = [(250, 250, .9)]
        ball = detection((240, 240, 260, 260))
        self.assertEqual(tracker._scene_filter([body, ball]), [body])
        tracker._ball_detections = [(140, 150, .9)]
        self.assertEqual(tracker._scene_filter([body]), [body])

    def test_top_court_rejects_ball_sized_box_but_accepts_person(self):
        scene = PlayerScene([[0, 0], [500, 0], [500, 1000], [0, 1000]])
        self.assertFalse(scene.plausible_person_size([250, 500, 262, 512]))
        self.assertTrue(scene.plausible_person_size([200, 400, 270, 480]))

    def test_existing_shadow_track_is_removed_and_slot_is_freed(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.scene, tracker.view = None, 'topdown'
        body = dict(detection((459, 155, 503, 258)), id=1)
        shadow = dict(detection((449, 231, 518, 365)), id=4)
        tracker.tracker = SimpleNamespace(tracks={1:{'person':body},4:{'person':shadow}},
                                         update=lambda *args: [body, shadow])
        tracker.detect = lambda frame: []
        tracker._appearance = SimpleNamespace(is_shadow=lambda box: box[1] > 200)
        result = tracker(np.zeros((400, 600, 3), np.uint8))
        self.assertEqual([p['id'] for p in result], [1])
        self.assertNotIn(4, tracker.tracker.tracks)

    def test_current_detections_outrank_old_predictions_after_camera_cut(self):
        def track(x, y, state):
            return {'image_x':[x]*3, 'image_y':[y]*3, 'samples':[], 'last_state':state}
        tracks = {1:track(20,80,'pred'),2:track(60,30,'pred'),
                  3:track(30,80,'det'),4:track(70,30,'det')}
        labels = _assign_player_labels(tracks,False,100,'singles',100,
                                      active_ids={1,2,3,4},previous_labels={1:'P1',2:'P2'})
        self.assertEqual(labels,{3:'P1',4:'P2'})

    def test_ball_stays_visible_without_a_ring(self):
        overlay = Overlay({'players':{},'ball':[{'f':0,'x':50,'y':50,'state':'det'}],'events':[]})
        source=np.zeros((120,120,3),np.uint8)
        source[50,50]=[10,150,200]
        image = overlay.draw(source, 0)
        np.testing.assert_array_equal(image[44:57,44:57],source[44:57,44:57])

    def test_alternate_view_cannot_turn_a_leg_shadow_into_an_extra_player(self):
        primary = [detection((459, 155, 503, 258), .44)]
        extra = [detection((467, 232, 508, 359), .8), detection((200, 100, 270, 200), .6)]
        result = PoseTracker._merge_views(primary, extra)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['bbox'], primary[0]['bbox'])

    def test_uniform_floor_shadow_rejected_but_colored_player_kept(self):
        frame = np.full((240, 180, 3), (180, 100, 30), np.uint8)
        frame[70:130, 40:70] = (90, 50, 15)
        frame[70:130, 110:140] = (80, 30, 190)
        appearance = PlayerAppearance(frame)
        self.assertTrue(appearance.is_shadow([40, 70, 70, 130]))
        self.assertFalse(appearance.is_shadow([110, 70, 140, 130]))

    def test_blue_person_is_not_discarded_from_floor_color_alone(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.scene = None
        tracker.tracker = SimpleNamespace(tracks={})
        tracker._appearance = SimpleNamespace(is_shadow=lambda box: True)
        person = detection()
        self.assertEqual(tracker._scene_filter([person]), [person])

    def test_floor_like_box_is_removed_when_it_duplicates_a_real_body(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.scene = None
        tracker.tracker = SimpleNamespace(tracks={})
        tracker._appearance = SimpleNamespace(is_shadow=lambda box: box[1] > 200)
        body = detection((459, 155, 503, 258))
        shadow = detection((449, 231, 518, 365))
        self.assertEqual(tracker._scene_filter([body, shadow]), [body])

    def test_court_position_is_recomputed_for_different_video_shapes(self):
        first = np.full((400, 200, 3), (50, 100, 50), np.uint8)
        second = np.full((500, 360, 3), (50, 100, 50), np.uint8)
        cv2.rectangle(first, (30, 60), (170, 360), (180, 100, 30), -1)
        cv2.rectangle(second, (80, 30), (280, 470), (180, 100, 30), -1)
        a, b = PlayerScene.from_frame(first), PlayerScene.from_frame(second)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        np.testing.assert_allclose(a.position([90, 300, 110, 320]),
                                   b.position([170, 375, 190, 395]), atol=.08)

    def test_old_top_checkpoint_cannot_replace_general_person_model(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'old_scene.pt'
            checkpoint.touch()
            with patch('ultralytics.YOLO') as model:
                tracker = PoseTracker(view='topdown', top_player_model=str(checkpoint))
            self.assertTrue(str(model.call_args_list[0].args[0]).endswith('yolo11m.pt'))
            self.assertEqual(tracker.det_classes, [0])
            self.assertIsNotNone(tracker.specialist_model)

    def test_teams_follow_new_scene_instead_of_saved_camera_coordinates(self):
        tracks = {
            1: {'image_x': [200]*3, 'image_y': [150]*3, 'samples': [], 'scene_samples': [[.2, .9]]*3},
            2: {'image_x': [400]*3, 'image_y': [320]*3, 'samples': [], 'scene_samples': [[.7, .7]]*3},
            3: {'image_x': [150]*3, 'image_y': [850]*3, 'samples': [], 'scene_samples': [[.2, .3]]*3},
            4: {'image_x': [450]*3, 'image_y': [850]*3, 'samples': [], 'scene_samples': [[.7, .3]]*3},
        }
        labels = _assign_player_labels(tracks, False, 1280, 'doubles', 720,
                                       active_ids={1, 2, 3, 4})
        self.assertEqual(labels, {1: 'P3', 2: 'P4', 3: 'P1', 4: 'P2'})

    def test_new_video_does_not_implicitly_load_saved_calibration(self):
        cfg = load_config()
        frame = np.zeros((100, 200, 3), np.uint8)
        cap = MagicMock()
        cap.read.return_value = (True, frame)
        ball = MagicMock(return_value=[])
        ball.note = 'test'
        with tempfile.TemporaryDirectory() as folder:
            cfg['paths']['calibration'] = folder
            (Path(folder) / 'top.json').write_text('old camera calibration')
            with patch('pickvar.pipeline.video_info', return_value={'fps': 30, 'n_frames': 1, 'width': 200, 'height': 100}), \
                 patch('pickvar.pipeline.cv2.VideoCapture', return_value=cap), \
                 patch('pickvar.pipeline.BallDetector', return_value=ball), \
                 patch('pickvar.pipeline._write_live_preview'), \
                 patch('pickvar.pipeline.CourtHomography.load', return_value=CourtHomography(np.eye(3))) as load:
                result = analyze_camera('a-new-video.webm', 'top', cfg, use_pose=False)
                self.assertFalse(result['meta']['calibrated'])
                load.assert_not_called()
                explicit = analyze_camera('a-new-video.webm', 'top', cfg, use_pose=False,
                                           calib_path=Path(folder) / 'top.json')
                self.assertTrue(explicit['meta']['calibrated'])
                load.assert_called_once()

    def test_nested_duplicate_is_removed_without_removing_teammate(self):
        people = [detection((476, 594, 570, 713), .8),
                  detection((463, 587, 655, 736), .4),
                  detection((583, 654, 677, 735), .7)]
        kept = PoseTracker._nms(people)
        self.assertEqual(len(kept), 2)
        self.assertEqual([person['conf'] for person in kept], [.8, .7])

    def test_retired_history_cannot_hide_a_visible_player(self):
        tracks = {
            1: {'image_x': [20, 60, 20] * 20, 'image_y': [80] * 60, 'samples': []},
            2: {'image_x': [60] * 3, 'image_y': [80] * 3, 'samples': []},
            3: {'image_x': [30] * 3, 'image_y': [80] * 3, 'samples': []},
        }
        labels = _assign_player_labels(tracks, False, 100, 'doubles', 100,
                                       active_ids={2, 3}, previous_labels={1: 'P1', 2: 'P2'})
        self.assertEqual(labels, {2: 'P2', 3: 'P1'})
        alone = _assign_player_labels(tracks, False, 100, 'doubles', 100,
                                      active_ids={2}, previous_labels=labels)
        self.assertEqual(alone, {2: 'P2'})

    def test_fragmented_ids_are_grouped_under_one_public_player(self):
        people = [dict(detection(), id=1), dict(detection(), id=2)]
        result = {'meta': {'calibrated': False, 'height': 100, 'width': 100},
                  'players': {0: [people[0]], 1: [people[1]]}, 'events': []}
        summary, _, _ = _player_summary(result, player_labels={1: 'P1', 2: 'P1'})
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]['tracked_frames'], 2)

    def test_reacquired_player_around_net_keeps_opposite_team_slot(self):
        def track(x, y):
            return {'image_x': [x] * 3, 'image_y': [y] * 3, 'samples': []}
        tracks = {1: track(20, 80), 2: track(60, 80), 3: track(50, 48),
                  4: track(55, 54), 5: track(70, 30)}
        labels = _assign_player_labels(tracks, False, 100, 'doubles', 100,
                                       active_ids={1, 2, 4, 5},
                                       previous_labels={1: 'P1', 2: 'P2', 3: 'P3', 5: 'P4'})
        self.assertEqual(labels, {1: 'P1', 2: 'P2', 4: 'P3', 5: 'P4'})

    def test_background_proposal_finds_stationary_foreground(self):
        background = np.full((240, 135, 3), (160, 110, 70), np.uint8)
        frame = background.copy()
        frame[70:90, 55:70] = (50, 60, 230)
        boxes = CourtForeground(background).boxes(frame)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]
        self.assertTrue(x1 <= 60 <= x2 and y1 <= 80 <= y2)

    def test_foreground_alone_cannot_create_a_person(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.foreground = SimpleNamespace(boxes=lambda frame: [[20, 20, 50, 50]])
        tracker.det_model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=[])])
        tracker.device, tracker.half, tracker.player_conf, tracker.det_classes = 'cpu', False, .15, None
        self.assertEqual(tracker.recover(np.zeros((100, 100, 3), np.uint8), []), [])

    def test_verified_local_crop_maps_back_to_original_image(self):
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.foreground = SimpleNamespace(boxes=lambda frame: [[30, 40, 50, 70]])
        coordinates = iter([[15, 15, 35, 45], [15, 15, 45, 35],
                            [15, 15, 35, 45], [15, 15, 45, 35]])
        def predict(*args, **kwargs):
            box = SimpleNamespace(xyxy=np.array([next(coordinates)]), conf=[.8])
            return [SimpleNamespace(boxes=[box])]
        tracker.det_model = SimpleNamespace(predict=predict)
        tracker.device, tracker.half, tracker.player_conf, tracker.det_classes = 'cpu', False, .15, None
        people = tracker.recover(np.zeros((100, 100, 3), np.uint8), [])
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]['bbox'], [30, 40, 50, 70])
        self.assertEqual(people[0]['source'], 'foreground_verified')

    def test_low_confidence_recovers_existing_id_only(self):
        tracker = PlayerTracker(max_missed=2)
        frame = np.zeros((100, 200, 3), np.uint8)
        self.assertEqual(tracker.update(frame, [detection(conf=.2)]), [])
        first = tracker.update(frame, [detection()])[0]['id']
        self.assertEqual(tracker.update(frame, []), [])
        recovered = tracker.update(frame, [detection(conf=.2)])[0]
        self.assertEqual(recovered['id'], first)
        for _ in range(3):
            tracker.update(frame, [])
        self.assertEqual(tracker.tracks, {})
        self.assertNotEqual(tracker.update(frame, [detection()])[0]['id'], first)

    def test_roster_does_not_replace_an_occluded_player_with_an_extra_detection(self):
        tracker = PlayerTracker(max_missed=2, max_players=2)
        frame = np.zeros((120, 300, 3), np.uint8)
        people = tracker.update(frame, [detection((10, 20, 40, 60)), detection((100, 20, 130, 60))])
        first_ids = {p['id'] for p in people}
        tracker.update(frame, [detection((10, 20, 40, 60)), detection((240, 20, 270, 60))])
        recovered = tracker.update(frame, [detection((10, 20, 40, 60)), detection((100, 20, 130, 60))])
        self.assertEqual({p['id'] for p in recovered}, first_ids)
        self.assertEqual(len(tracker.tracks), 2)

    def test_brief_hold_expires_without_image_support(self):
        tracker = PlayerTracker(max_missed=4, hold_missed=2)
        frame = np.zeros((100, 100, 3), np.uint8)
        first = tracker.update(frame, [detection()])[0]
        for _ in range(2):
            held = tracker.update(frame, [])[0]
            self.assertEqual(held['id'], first['id'])
            self.assertEqual(held['state'], 'pred')
        self.assertEqual(tracker.update(frame, []), [])

    def test_global_matching_does_not_depend_on_detection_order(self):
        tracker = PlayerTracker()
        frame = np.zeros((120, 200, 3), np.uint8)
        people = tracker.update(frame, [detection((0, 20, 40, 60)), detection((60, 20, 100, 60))])
        result = tracker.update(frame, [detection((35, 20, 75, 60)), detection((65, 20, 105, 60))])
        self.assertEqual([p['id'] for p in result], [p['id'] for p in people])
        self.assertEqual([p['bbox'][0] for p in result], [35, 65])

    def test_optical_flow_moves_box_and_expires(self):
        tracker = PlayerTracker(max_missed=2)
        frame = np.zeros((120, 160, 3), np.uint8)
        frame[20:60, 20:60] = np.random.default_rng(2).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        first = tracker.update(frame, [detection()])[0]
        moved = cv2.warpAffine(frame, np.float32([[1, 0, 4], [0, 1, 3]]), (160, 120))
        result = tracker.update(moved, [])[0]
        self.assertEqual(result['id'], first['id'])
        self.assertEqual(result['state'], 'pred')
        self.assertAlmostEqual(result['bbox'][0], 24, delta=1)
        self.assertAlmostEqual(result['bbox'][1], 23, delta=1)
        self.assertTrue(all(k[2] == 0 for k in result['kpts']))
        tracker.update(moved, [])
        self.assertEqual(tracker.update(moved, []), [])
        self.assertFalse(tracker.tracks)

    def test_rotated_detections_map_back_and_merge(self):
        tracker = PoseTracker.__new__(PoseTracker)
        coordinates = iter([[20, 30, 40, 50], [30, 160, 50, 180],
                            [160, 50, 180, 70], [50, 20, 70, 40]])
        def predict(source, **kw):
            box = SimpleNamespace(xyxy=np.array([next(coordinates)]), conf=[.8])
            return [SimpleNamespace(boxes=[box])]
        tracker.det_model = SimpleNamespace(predict=predict)
        tracker.pose_model = None
        tracker.tracker = SimpleNamespace(update=lambda frame, people: people)
        tracker.imgsz, tracker.player_conf, tracker.det_classes = 960, .15, None
        tracker.half, tracker.device, tracker.view, tracker.min_box_h = False, 'cpu', 'topdown', 12
        tracker.topdown_tiles = False
        tracker.foreground = None
        people = tracker.detect(np.zeros((100, 200, 3), np.uint8))
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]['bbox'], [20, 30, 40, 50])
        self.assertTrue(all(k[2] == 0 for k in people[0]['kpts']))

    def test_bbox_position_does_not_invent_ankles(self):
        person = detection((2, 2, 4, 4))
        result = _add_court_feet([person], CourtHomography(np.eye(3)), view='topdown')
        self.assertEqual(result[0]['court_xy'], [3, 3])
        self.assertEqual(result[0]['ankles_court'], [None, None])

    def test_overhead_player_chasing_outside_sideline_is_not_discarded(self):
        person = detection((7.5, 2, 8.5, 4))
        result = _add_court_feet([person], CourtHomography(np.eye(3)), view='topdown')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['court_xy'], [8, 3])

    def test_overhead_three_players_in_one_image_half_remain_visible(self):
        people = [dict(detection(box), id=i) for i, box in enumerate(
            [(1, 1, 2, 2), (3, 2, 4, 3), (6, 3, 7, 4), (2, 9, 3, 10)], 1)]
        result = _add_court_feet(people, CourtHomography(np.eye(3)), view='topdown')
        self.assertEqual({p['id'] for p in result}, {1, 2, 3, 4})

    def test_skipped_detection_frame_keeps_people_in_live_callback(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        person = dict(detection(), id=1)
        cap = MagicMock()
        cap.read.side_effect = [(True, frame)] * 4
        ball = MagicMock(return_value=[])
        ball.note = 'test'
        pose = MagicMock(return_value=[person])
        seen = []
        cfg = load_config();cfg["analyze"]["reuse_identical_frames"]=False
        cfg['analyze']['pose_stride'] = 2
        cfg['analyze']['player']['background_recovery'] = False
        with patch('pickvar.pipeline.video_info', return_value={'fps': 30, 'n_frames': 4, 'width': 200, 'height': 100}), \
             patch('pickvar.pipeline.cv2.VideoCapture', return_value=cap), \
             patch('pickvar.pipeline.BallDetector', return_value=ball), \
             patch('pickvar.pipeline.PoseTracker', return_value=pose), \
             patch('pickvar.pipeline._write_live_preview'):
            analyze_camera('test.mp4', 'top', cfg, calib_path='/tmp/missing_player_test_calibration.json',
                           on_frame=lambda f, ball, people, *args: seen.append((f, len(people))))
        self.assertEqual(seen, [(0, 1), (1, 1), (2, 1), (3, 1)])
        self.assertEqual(pose.call_count, 2)


if __name__ == '__main__':
    unittest.main()
