"""Contact, ownership and video synchronization regressions; no trained weights needed."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.events import paddle_hits, compute_events
from pickvar.paddles import PaddleDetector, attach_paddles
from pickvar.tracker import BallTracker
from pickvar.detectors import PoseTracker
from backend.app import main as api


def person(tid=1, bbox=(20, 0, 80, 100)):
    return {'id': tid, 'bbox': list(bbox), 'kpts': [[0., 0., 0.] for _ in range(17)],
            'state': 'det', 'conf': .9, 'scene_xy': [.3, .7]}


def face(owner=1, x=50, y=50):
    return {'bbox': [x-5, y-5, x+5, y+5], 'polygon': [[x-5,y-5],[x+5,y-5],[x+5,y+5],[x-5,y+5]],
            'state': 'det', 'conf': .9, 'owner_id': owner, 'owner_source': 'wrist'}


def trajectory(xs, ys=None):
    return [{'f': f, 'x': x, 'y': ys[f] if ys else 50., 'seg': 1, 'state': 'det', 'conf': .9}
            for f, x in enumerate(xs)]


class ContactTests(unittest.TestCase):
    def test_one_reversal_counts_once_for_owner(self):
        ball = trajectory([10,30,50,30,10])
        players = {f: [dict(person(), paddles=[face()])] for f in range(5)}
        hits = paddle_hits(ball, players, 30)
        self.assertEqual([(h['frame'],h['player_id']) for h in hits], [(2,1)])
        events = compute_events(ball, players, None, 30, 'side', load_config())
        self.assertEqual(sum(e['type']=='hit' for e in events),1)

    def test_no_paddle_no_hit_even_with_wrist(self):
        p = person(); p['kpts'][9] = [50,50,.99]
        self.assertEqual(paddle_hits(trajectory([10,30,50,30,10]), {2:[p]}, 30), [])

    def test_motion_passing_face_without_change_not_counted(self):
        self.assertEqual(paddle_hits(trajectory([10,30,50,70,90]),
                                    {2:[dict(person(),paddles=[face()])]},30), [])

    def test_forecast_only_ball_cannot_confirm_contact(self):
        for state in ('pred','interp'):
            ball = trajectory([10,30,50,30,10])
            for point in ball:point['state']=state
            self.assertEqual(paddle_hits(ball, {2:[dict(person(),paddles=[face()])]},30), [])

    def test_occluded_ball_contact_can_be_bracketed_by_real_measurements(self):
        for state in ('pred','interp'):
            ball=trajectory([10,30,50,30,10]);ball[2]['state']=state
            hits=paddle_hits(ball,{2:[dict(person(),paddles=[face()])]},30)
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0]['motion_evidence'],'bracketed_contact')
            self.assertEqual(hits[0]['frame'],2)
        self.assertEqual(paddle_hits(ball,{},30),[])

    def test_paddle_observed_in_adjacent_frame_can_confirm_fast_contact(self):
        hits=paddle_hits(trajectory([10,30,50,30,10]),{1:[dict(person(),paddles=[face()])]},30)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['paddle_frame'],1)

    def test_long_missing_ball_interval_is_not_invented_as_a_contact(self):
        ball=trajectory([10,30,50,30,10])
        for point in ball[2:]:point['f']+=20
        self.assertEqual(paddle_hits(ball,{2:[dict(person(),paddles=[face()])]},30),[])

    def test_both_views_count_contact_with_brief_occlusion_once(self):
        ball=trajectory([10,30,50,30,10]);ball[2]['state']='interp'
        persons={1:[dict(person(),paddles=[face()])],2:[dict(person(),paddles=[face()])]}
        for view in ('side','topdown'):
            events=compute_events(ball,persons,None,30,view,load_config())
            hits=[event for event in events if event['type']=='hit']
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0]['player_id'],1)

    def test_forward_accelerating_stroke_does_not_require_reversal(self):
        ball=trajectory([20,30,50,90,130])
        hits=paddle_hits(ball,{2:[dict(person(),paddles=[face()])]},30)
        self.assertEqual(len(hits),1)

    def test_duplicate_encoded_frame_near_paddle_is_not_a_hit(self):
        ball=trajectory([10,30,50,50,70,90])
        persons={f:[dict(person(),paddles=[face()])] for f in range(6)}
        self.assertEqual(paddle_hits(ball,persons,30),[])

    def test_wrist_bridge_requires_recent_paddle_and_swing_and_is_marked_low(self):
        ball=trajectory([10,30,50,30,10]);persons={}
        for f in range(5):
            p=person();p['kpts'][9]=[30+10*f,50,.95]
            p['paddles']=[face(x=20,y=20)] if f in (0,1) else []
            persons[f]=[p]
        hits=paddle_hits(ball,persons,30)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['confidence'],'low')
        self.assertEqual(hits[0]['motion_evidence'],'wrist_swing_with_recent_paddle')
        for ps in persons.values():ps[0]['kpts'][9]=[50,50,.95]
        self.assertEqual(paddle_hits(ball,persons,30),[])
        for ps in persons.values():ps[0]['paddles']=[]
        self.assertEqual(paddle_hits(ball,persons,30),[])

    def test_generic_racket_requires_a_strong_turn_and_remains_low_confidence(self):
        proposal=dict(face(),source='generic_racket')
        persons={2:[dict(person(),paddles=[proposal])]}
        hits=paddle_hits(trajectory([10,30,50,30,10]),persons,30)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['confidence'],'low')
        self.assertEqual(paddle_hits(trajectory([10,30,50,70,90],[50,50,50,70,90]),persons,30),[])

    def test_wrong_owner_or_old_paddle_cannot_count(self):
        for paddle in (face(owner=2), dict(face(),state='pred')):
            self.assertEqual(paddle_hits(trajectory([10,30,50,30,10]),
                                        {2:[dict(person(),paddles=[paddle])]},30), [])

    def test_distant_face_and_camera_cut_cannot_count(self):
        ball = trajectory([10,30,50,30,10])
        self.assertEqual(paddle_hits(ball,{2:[dict(person(),paddles=[face(x=200)])]},30),[])
        ball[3]['seg']=2
        self.assertEqual(paddle_hits(ball,{2:[dict(person(),paddles=[face()])]},30),[])

    def test_adjacent_contact_candidates_merge(self):
        ball=trajectory([20,40,50,50,40,20], [50,50,50,60,60,60])
        players={f:[dict(person(),paddles=[face(y=55)])] for f in range(6)}
        self.assertEqual(len(paddle_hits(ball,players,30)),1)

    def test_opponents_fast_hits_not_globally_suppressed(self):
        ball=trajectory([0,20,40,20,0,20,40])
        players={2:[dict(person(),paddles=[face(x=40)])],
                 4:[dict(person(2),paddles=[face(owner=2,x=0)])]}
        self.assertEqual([h['player_id'] for h in paddle_hits(ball,players,30)],[1,2])

    def test_ownership_reach_and_ambiguity(self):
        attached=attach_paddles([person()], [face()])
        self.assertEqual(attached[0]['paddles'][0]['owner_id'],1)
        self.assertEqual(attach_paddles([person(),person(2)], [face()])[0]['paddles'],[])
        self.assertEqual(attach_paddles([person()], [face(x=500)])[0]['paddles'],[])
        self.assertEqual(attach_paddles([dict(person(),state='pred')], [face()])[0]['paddles'],[])

    def test_missing_model_explicitly_disables_contact_detection(self):
        detector=PaddleDetector('/tmp/no_such_paddle_model_9327.pt')
        self.assertFalse(detector.status['ready'])
        self.assertEqual(detector(None),[])

    def test_generic_body_box_preserves_pose_wrists(self):
        generic=dict(person(),conf=.95)
        pose=dict(person(),conf=.8); pose['kpts']=[k.copy() for k in pose['kpts']]
        pose['kpts'][9]=[50,50,.9]
        kept=PoseTracker._nms([generic,pose])
        self.assertEqual(len(kept),1)
        self.assertEqual(kept[0]['kpts'][9],[50,50,.9])

    def test_fast_reversal_retains_raw_measurements(self):
        tracker=BallTracker(gate_px=80)
        xs=[0,60,120,180,120,60,0]
        out=[tracker.update(f,[(x,50,.95)]) for f,x in enumerate(xs)]
        self.assertTrue(all(o['state']=='det' for o in out))
        self.assertEqual([o['x'] for o in out],xs)

    def test_return_visits_are_not_permanently_static(self):
        tracker=BallTracker(static_thresh=2)
        for f in range(20):
            out=tracker.update(f,[(20 if f%2 else 50,50,.9)])
            self.assertEqual(out['state'],'det')

    def test_api_stores_every_frame_and_uses_final_track(self):
        ball=trajectory(list(range(30)))
        people={f:[person()] for f in range(30)}
        def analyze(video, camera, cfg, progress, on_frame, check_cancelled=None):
            for f,b in enumerate(ball):
                on_frame(f,b,people[f],30,{'height':100,'width':100,
                         'paddle_status':{'ready':False,'note':'missing'}},None,None)
            return {'meta':{'calibrated':False,'height':100,'width':100,'fps':30,
                            'n_frames_processed':30},'players':people,'ball':ball,
                    'events':[{'type':'hit','player_id':1,'frame':2,'t':2/30},
                              {'type':'hit','player_id':999,'frame':4,'t':4/30}]}
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)/'video.mp4';video.touch()
            api._jobs['contact-test']={}
            try:
                with patch.object(api,'analyze_camera',side_effect=analyze):
                    api._run_analysis('contact-test',video,'side','test.mp4','singles')
                result=api._jobs['contact-test']['result']
                self.assertEqual(len(result['annotations']),30)
                self.assertEqual(result['annotations'][1]['ball'],[1,50.])
                self.assertAlmostEqual(result['annotations'][29]['time'],29/30)
                self.assertEqual(result['summary']['total_hits'],sum(p['hit_count'] for p in result['summary']['players']))
                self.assertEqual(result['summary']['total_hits'],1)
                self.assertEqual(result['summary']['unassigned_hits'],1)
            finally:
                api._jobs.pop('contact-test',None)

    def test_new_player_ids_are_visible_between_label_refresh_frames(self):
        visible=[]
        people={0:[]}
        for f in range(1,12):
            people[f]=[dict(person(f*10+i),scene_xy=[x,y])
                       for i,(x,y) in enumerate([(.25,.25),(.75,.25),(.25,.75),(.75,.75)])]
        def analyze(video,camera,cfg,progress,on_frame,check_cancelled=None):
            for f,persons in people.items():
                on_frame(f,None,persons,30,{'height':100,'width':100},None,None)
                visible.append(len(api._jobs['visibility-test']['_annotations'][-1]['players']))
            return {'meta':{'calibrated':False,'height':100,'width':100,'fps':30,
                            'n_frames_processed':12},'players':people,'ball':[],'events':[]}
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)/'video.mp4';video.touch();api._jobs['visibility-test']={}
            try:
                with patch.object(api,'analyze_camera',side_effect=analyze):
                    api._run_analysis('visibility-test',video,'top','top.mp4','doubles')
                self.assertEqual(visible,[0]+[4]*11)
                annotations=api._jobs['visibility-test']['result']['annotations']
                self.assertTrue(all(len(a['players'])==4 for a in annotations[1:]))
            finally:api._jobs.pop('visibility-test',None)

    def test_pipeline_detects_paddles_every_frame_without_reusing_faces(self):
        import numpy as np
        from pickvar.pipeline import analyze_camera
        cfg=load_config();cfg['analyze']['pose_stride']=2;cfg['analyze']['side_primary_view_only']=False;cfg['analyze']['reuse_identical_frames']=False
        cap=MagicMock();cap.read.return_value=(True,np.zeros((100,100,3),np.uint8))
        cap.get.side_effect=[0.,33.333,66.666,100.]
        detector=MagicMock(return_value=[]);detector.note='test'
        paddle=MagicMock();paddle.status={'ready':True,'note':'test'}
        paddle.side_effect=[[face()],[face(x=60)],[],[face(x=55)]]
        pose=MagicMock(return_value=[person()])
        with patch('pickvar.pipeline.video_info',return_value={'fps':30,'n_frames':4,'width':100,'height':100}), \
             patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap), \
             patch('pickvar.pipeline.BallDetector',return_value=detector), \
             patch('pickvar.pipeline.PaddleDetector',return_value=paddle), \
             patch('pickvar.pipeline.PoseTracker',return_value=pose), \
             patch('pickvar.pipeline._write_live_preview'):
            result=analyze_camera('fake.mp4','side',cfg,max_frames=4)
        self.assertEqual(paddle.call_count,4)
        self.assertEqual(pose.call_count,2)
        self.assertEqual(result['players'][0][0]['paddles'][0]['bbox'],face()['bbox'])
        self.assertEqual(result['players'][1][0]['paddles'][0]['bbox'],face(x=60)['bbox'])
        self.assertEqual(result['players'][2][0]['paddles'],[])

    def test_contact_evaluation_is_one_to_one_and_checks_owner(self):
        spec=importlib.util.spec_from_file_location('contact_evaluation',Path(__file__).parents[1]/'scripts/15_evaluate_contacts.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        truth=[{'t':1.,'player_label':'P1'},{'t':2.,'player_label':'P2'}]
        predicted=[{'t':1.01,'player_label':'P1'},{'t':1.02,'player_label':'P1'},
                   {'t':2.,'player_label':'P1'}]
        metrics=module.evaluate(truth,predicted)
        self.assertEqual(metrics['true_positives'],1)
        self.assertEqual(metrics['false_positives'],2)
        self.assertEqual(metrics['false_negatives'],1)
        self.assertEqual(metrics['recall'],.5)

    def test_dataset_validation_requires_reviewed_labels_and_separate_sources(self):
        spec=importlib.util.spec_from_file_location('paddle_training',Path(__file__).parents[1]/'scripts/14_paddle.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); entries=[]
            for split in ('train','val'):
                (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
                image=root/f'images/{split}/a.jpg';image.write_bytes(b'image')
                label=root/f'labels/{split}/a.txt';label.write_text('0 .1 .1 .2 .1 .2 .2\n')
                entries.append({'image':str(image.relative_to(root)),'label':str(label.relative_to(root)),
                                'split':split,'group':split,'reviewed':True,
                                'image_hash':module.digest(image),'label_hash':module.digest(label)})
            def save(): (root/'manifest.json').write_text(json.dumps({'images':entries}))
            save();self.assertEqual(module.validate(root),{'train':1,'val':1})
            entries[1]['group']='train';save()
            with self.assertRaisesRegex(ValueError,'Rò rỉ'):module.validate(root)
            entries[1]['group']='val';entries[1]['reviewed']=False;save()
            with self.assertRaisesRegex(ValueError,'chưa được duyệt'):module.validate(root)


if __name__=='__main__':unittest.main()
