"""Unseen strikes require measured flight on both sides and a unique owner."""
import unittest
import json
from pathlib import Path
from collections import Counter
import numpy as np
from backend.app.main import LiveEventSummary
from pickvar.viz import draw_ball_trail
from pickvar.events import paddle_hits, compute_events
from pickvar.config import load_config


def ball_path(xs=(10,30,50,30,10),ys=None):
    return [dict(f=f,x=x,y=50 if ys is None else ys[f],state='det',seg=1,conf=.9)
            for f,x in enumerate(xs)]


def player(pid=1,bbox=(20,0,80,100),hand=(50,50,.9)):
    kpts=[[0,0,0] for _ in range(17)];kpts[9]=list(hand)
    return dict(id=pid,bbox=list(bbox),kpts=kpts,state='det',paddles=[])


class MotionHitsTests(unittest.TestCase):
    def test_fitted_contact_results_can_be_sent_as_websocket_json(self):
        import json
        from pathlib import Path
        from pickvar.events import compute_events
        from pickvar.config import load_config
        source=json.loads((Path(__file__).parent/'fixtures/top_occluded_return.json').read_text())
        people={int(k):v for k,v in source['players'].items()}
        events=compute_events(source['ball'],people,None,source['fps'],source['view'],load_config())
        self.assertTrue(any(e['type']=='hit' for e in events))
        json.dumps(events,allow_nan=False)

    def test_short_real_intervals_are_not_rejected_as_less_than_one_sample(self):
        points=ball_path()
        for p in points:p['t']=p['f']/45
        hits=paddle_hits(points,{2:[player()]},30,infer_unseen=True,view='top')
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['player_id'],1)

    def infer(self,ball=None,players=None,view='side'):
        return paddle_hits(ball if ball is not None else ball_path(),
                           players if players is not None else {2:[player()]},30,
                           infer_unseen=True,view=view)

    def test_recorded_top_gap_and_side_strike_are_recovered_without_counting_ground_bounce(self):
        for name in ('top_occluded_return','side_strike_and_ground_bounce'):
            case=json.loads((Path(__file__).parent/'fixtures'/f'{name}.json').read_text())
            people={int(k):v for k,v in case['players'].items()}
            hits=paddle_hits(case['ball'],people,case['fps'],infer_unseen=True,view=case['view'])
            self.assertEqual(len(hits),1,name)
            self.assertEqual(hits[0]['player_id'],case['expected_owner'])
            self.assertLess(abs(hits[0]['frame_exact']-case['expected_frame']),1.)
            if 'excluded_frame' in case:
                self.assertFalse(any(abs(h['frame_exact']-case['excluded_frame'])<3 for h in hits))
            # Player identifiers are arbitrary; the count must not depend on P1.
            for persons in people.values():
                for p in persons:p['id']+=100
            renamed=paddle_hits(case['ball'],people,case['fps'],infer_unseen=True,view=case['view'])
            self.assertEqual(len(renamed),1)
            self.assertEqual(renamed[0]['player_id'],case['expected_owner']+100)

    def test_recorded_swing_miss_is_not_counted_despite_detected_paddle(self):
        case=json.loads((Path(__file__).parent/'fixtures'/'top_swing_miss.json').read_text())
        people={int(k):v for k,v in case['players'].items()}
        self.assertTrue(any(p.get('paddles') for persons in people.values() for p in persons))
        self.assertEqual(paddle_hits(case['ball'],people,case['fps'],infer_unseen=True,view=case['view']),[])

    def test_duplicated_frames_and_hidden_contact_recover_one_owned_hit(self):
        case=json.loads((Path(__file__).parent/'fixtures/side_occluded_duplicated_contact.json').read_text())
        people={int(k):v for k,v in case['players'].items()}
        for offset in (0,100):
            renamed={f:[dict(p,id=p['id']+offset,paddles=[dict(face,owner_id=face['owner_id']+offset) for face in p['paddles']]) for p in ps] for f,ps in people.items()}
            hits=paddle_hits(case['ball'],renamed,case['fps'],infer_unseen=True,view=case['view'])
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0]['player_id'],case['expected_owner']+offset)
            self.assertLess(abs(hits[0]['frame_exact']-case['expected_frame']),2)
            self.assertTrue(hits[0]['occlusion_bridge'])

    def test_slowing_flight_passing_a_face_is_not_a_hit(self):
        p=player();p['paddles']=[dict(bbox=[45,45,55,55],polygon=[[45,45],[55,45],[55,55],[45,55]],state='det',owner_id=1)]
        self.assertEqual(self.infer(ball_path((10,30,50,60,70)),{2:[p]}),[])

    def test_unseen_paddle_reversal_counts_once_for_both_views(self):
        for view in ('side','top'):
            hits=self.infer(view=view)
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0]['player_id'],1)
            self.assertEqual(hits[0]['source'],'trajectory_inference')
            self.assertTrue(hits[0]['needs_review'])
            events=compute_events(ball_path(),{2:[player()]},None,30,view,load_config())
            self.assertEqual(sum(e['type']=='hit' for e in events),1)

    def test_missing_contact_frame_still_uses_two_real_flight_legs(self):
        ball=ball_path();ball[2]['state']='interp'
        self.assertEqual(len(self.infer(ball)),1)

    def test_short_occlusion_can_bridge_a_ball_tracker_restart(self):
        ball=[dict(f=f,x=x,y=50,state='det',seg=seg,conf=.9)
              for f,x,seg in [(0,0,1),(1,10,1),(2,20,1),(13,-70,2),(14,-80,2),(15,-90,2)]]
        people={f:[player(bbox=(0,0,60,100),hand=(30,50,.9))] for f in range(16)}
        hits=self.infer(ball,people)
        self.assertEqual(len(hits),1)
        self.assertAlmostEqual(hits[0]['frame_exact'],3,places=1)
        self.assertTrue(hits[0]['occlusion_bridge'])
        # A retired ID / camera cut must not join unrelated trajectories.
        for f in (13,14,15):people[f][0]['id']=2
        self.assertEqual(self.infer(ball,people),[])

    def test_unrelated_track_restart_is_not_a_contact(self):
        ball=[dict(f=f,x=x,y=50 if seg==1 else 100,state='det',seg=seg,conf=.9)
              for f,x,seg in [(0,0,1),(1,10,1),(2,20,1),(13,-70,2),(14,-80,2),(15,-90,2)]]
        people={f:[player(bbox=(0,0,60,100),hand=(30,50,.9))] for f in range(16)}
        self.assertEqual(self.infer(ball,people),[])

    def test_occlusion_window_uses_seconds_at_different_frame_rates(self):
        for fps in (24,30,60):
            fs=[round(fps*t) for t in (0,1/30,2/30,13/30,14/30,15/30)]
            ball=[dict(f=f,x=600*f/fps if i<3 else 120-600*f/fps,y=50,
                       state='det',seg=1 if i<3 else 2,conf=.9) for i,f in enumerate(fs)]
            people={f:[player(bbox=(30,0,90,100),hand=(60,50,.9))] for f in range(fs[-1]+1)}
            hits=paddle_hits(ball,people,fps,infer_unseen=True,view='topdown')
            self.assertEqual(len(hits),1,f'fps={fps}')
            self.assertAlmostEqual(hits[0]['t'],.1,places=2)

    def test_long_loss_and_large_player_jump_are_not_bridged(self):
        ball=[dict(f=f,x=x,y=50,state='det',seg=seg,conf=.9)
              for f,x,seg in [(0,0,1),(1,10,1),(2,20,1),(13,-70,2),(14,-80,2),(15,-90,2)]]
        people={f:[player(bbox=(0,0,60,100),hand=(30,50,.9))] for f in range(40)}
        for f in (13,14,15):people[f][0]['bbox']=[500,0,560,100]
        self.assertEqual(self.infer(ball,people),[])
        for point in ball[3:]:point['f']+=20
        self.assertEqual(self.infer(ball,people),[])

    def test_duplicated_encoded_frames_do_not_hide_a_real_return(self):
        ball=ball_path((0,0,20,20,40,40,60,60,40,40,20,20,0,0))
        people={f:[player(bbox=(30,0,90,100),hand=(60,50,.9))] for f in range(len(ball))}
        hits=self.infer(ball,people)
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['motion_evidence'],'fitted_flight_turn')

    def test_brief_pose_miss_can_use_adjacent_observed_player(self):
        p=player();missing=player();missing['state']='pred'
        hits=self.infer(players={0:[p],2:[missing],4:[p]})
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['player_id'],1)
        self.assertEqual(self.infer(players={0:[missing],2:[missing],4:[missing]}),[])

    def test_image_supported_body_flow_can_own_hidden_strike_but_forecast_cannot(self):
        for view in ('side','top'):
            p=player(hand=(0,0,0));p.update(state='pred',image_supported=True)
            self.assertEqual(len(self.infer(players={2:[p]},view=view)),1)
            p['image_supported']=False
            self.assertEqual(self.infer(players={2:[p]},view=view),[])

    def test_measured_wrist_swing_can_support_blurred_side_contact_without_face(self):
        ball=[dict(f=f,x=x,y=y,state='det',seg=1,conf=.9) for f,x,y in
              [(0,0,0),(1,10,0),(5,50,0),(9,10,-40),(10,0,-50)]]
        previous=player(bbox=(20,-50,80,50),hand=(43,0,.95))
        current=player(bbox=(20,-50,80,50),hand=(50,0,.95))
        hits=self.infer(ball,{4:[previous],5:[current]})
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['motion_evidence'],'wrist_swing_at_measured_turn')
        self.assertTrue(hits[0]['needs_review'])
        previous['kpts'][9]=[50,0,.95]
        self.assertEqual(self.infer(ball,{4:[previous],5:[current]}),[])

    def test_no_contact_when_flight_is_straight_or_far_from_players(self):
        self.assertEqual(self.infer(ball_path((10,30,50,70,90))),[])
        self.assertEqual(self.infer(players={2:[player(bbox=(500,0,560,100),hand=(520,50,.9))]}),[])

    def test_ambiguous_owner_is_not_assigned_arbitrarily(self):
        self.assertEqual(self.infer(players={2:[player(),player(pid=2)]}),[])

    def test_side_ground_level_rebound_is_not_a_hit(self):
        self.assertEqual(self.infer(ball_path((50,50,50,50,50),(60,80,100,80,60)),
                                    {2:[player(hand=(50,100,.9))]}),[])
        before=player(hand=(50,94,.95));current=player(hand=(50,100,.95))
        self.assertEqual(self.infer(ball_path((50,50,50,50,50),(60,80,100,80,60)),
                                    {1:[before],2:[current]}),[])

    def test_distant_ground_bounce_is_not_given_to_large_foreground_player(self):
        p=player(bbox=(663,196,768,433),hand=(696,307,.9))
        ball=ball_path((617,612,607,603,602),(175,185,195,191,179))
        self.assertEqual(self.infer(ball,{2:[p]}),[])

    def test_ground_pattern_projected_over_body_needs_hand_evidence(self):
        ball=ball_path((40,45,50,55,60),(30,40,50,40,30))
        self.assertEqual(self.infer(ball,{2:[player(hand=(0,0,0))]}),[])

    def test_inference_can_be_disabled_without_affecting_measured_paddle_path(self):
        cfg=load_config();cfg['analyze']['events']['infer_unseen_hits']=False
        events=compute_events(ball_path(),{2:[player()]},None,30,'top',cfg)
        self.assertFalse(any(e['type']=='hit' for e in events))

    def test_top_ground_speed_drop_with_same_direction_is_not_a_hit(self):
        self.assertEqual(self.infer(ball_path((0,20,40,50,60)),view='top'),[])

    def test_no_prediction_only_or_insufficient_support(self):
        for state in ('pred','interp'):
            ball=ball_path()
            for b in ball:b['state']=state
            self.assertEqual(self.infer(ball),[])
        self.assertEqual(self.infer(ball_path()[1:4]),[])

    def test_existing_visible_paddle_takes_priority(self):
        p=player();p['paddles']=[dict(bbox=[45,45,55,55],polygon=[[45,45],[55,45],[55,55],[45,55]],state='det',owner_id=1)]
        hits=self.infer(players={2:[p]})
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]['source'],'paddle_contact')

    def test_reversal_without_reliable_wrist_can_use_unique_body_reach(self):
        self.assertEqual(len(self.infer(players={2:[player(hand=(0,0,0))]})),1)

    def test_live_repeated_updates_do_not_double_count_inferred_hits(self):
        cfg=load_config();ball=[];persons={};summary=LiveEventSummary()
        for f in range(180):
            phase=f%20
            ball.append(dict(f=f,x=phase*10 if phase<=10 else (20-phase)*10,
                             y=50,state='det',seg=1,conf=.9))
            persons[f]=[player(1,(80,0,120,100),(100,50,.9)),player(2,(-20,0,20,100),(0,50,.9))]
        expected=Counter(e['player_id'] for e in compute_events(ball,persons,None,30,'top',cfg) if e['type']=='hit')
        self.assertGreater(sum(expected.values()),10)
        for frame in (60,90,120,150,179,179):
            counts,_,_=summary.update(ball[:frame+1],{f:p for f,p in persons.items() if f<=frame},
                                     frame,30,None,'top',cfg,{1:'P1',2:'P2'},Counter())
        self.assertEqual({p['id']:p['hit_count'] for p in counts},
                         {f'P{pid}':expected[pid] for pid in (1,2)})


class BallTrailTests(unittest.TestCase):
    def test_tail_does_not_paint_over_current_ball(self):
        img=np.zeros((100,100,3),np.uint8)
        ball=ball_path((10,25,40,55,70))
        img[50,70]=[20,200,250]
        draw_ball_trail(img,ball)
        self.assertTrue(img[50,25].any())
        self.assertEqual(img[50,70].tolist(),[20,200,250])

    def test_missing_measurement_breaks_exported_trail(self):
        img=np.zeros((100,100,3),np.uint8);ball=ball_path((10,25,40,55,70))
        ball[3]['state']='pred'
        draw_ball_trail(img,ball)
        self.assertFalse(img.any())


if __name__=='__main__':unittest.main()
