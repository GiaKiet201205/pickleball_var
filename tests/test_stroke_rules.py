import unittest
from pickvar.stroke_rules import adjudicate_strokes,observed_stroke_continuity
from pickvar.rally_rules import rally_outcomes


def hit(f,label='P1',**kwargs):
    return dict(type='hit',frame=f,frame_exact=float(f),t=f/30,player_label=label,player_id=1 if label=='P1' else 2,
                source='paddle_contact',paddle_evidence='custom_face',**kwargs)


def people(centres):
    return {f:[dict(id=1,paddles=[dict(bbox=[x-2,10,x+2,14])])] for f,x in enumerate(centres)}


class StrokeRulesTests(unittest.TestCase):
    def test_both_partners_hit_before_return_is_fault_and_keeps_both_contacts(self):
        events=adjudicate_strokes([hit(0),hit(10,'P2')])
        self.assertEqual(events[-1]['rule'],'10.D.2');self.assertTrue(events[-1]['fault'])
        self.assertEqual(len(events),2)
        self.assertEqual(rally_outcomes(events,automatic=True)[0]['winner'],'B')

    def test_different_singles_players_or_opposing_team_are_valid(self):
        self.assertNotIn('fault',adjudicate_strokes([hit(0),hit(10,'P2')],'singles')[-1])
        self.assertNotIn('fault',adjudicate_strokes([hit(0),hit(10,'P3')])[-1])

    def test_inferred_unseen_partner_contact_is_review_candidate_not_proven_fault(self):
        e=hit(10,'P2');e['source']='trajectory_inference'
        e=adjudicate_strokes([hit(0),e])[-1]
        self.assertNotIn('fault',e);self.assertEqual(e['rule_candidate'],'two_partners_hit')

    def test_same_player_continuous_same_direction_is_legal(self):
        e=adjudicate_strokes([hit(0),hit(6)],players=people([10,12,14,16,18,20,22]))[-1]
        self.assertEqual(e['stroke_rule'],'legal_continuous_double_contact');self.assertNotIn('fault',e)

    def test_same_player_separate_reversing_swings_is_fault(self):
        e=adjudicate_strokes([hit(0),hit(6)],players=people([10,14,18,22,18,14,10]))[-1]
        self.assertEqual(e['rule'],'10.D.1');self.assertTrue(e['fault'])

    def test_missing_paddle_motion_does_not_prove_double_hit_fault(self):
        e=adjudicate_strokes([hit(0),hit(6)])[-1]
        self.assertEqual(e['rule_candidate'],'possible_double_hit');self.assertNotIn('fault',e)

    def test_scene_change_or_next_serve_does_not_join_two_partner_strokes(self):
        a=hit(0,scene_id=1);b=hit(10,'P2',scene_id=2)
        self.assertNotIn('fault',adjudicate_strokes([a,b])[-1])
        self.assertNotIn('fault',adjudicate_strokes([hit(0),hit(10,'P2',shot_kind='serve')])[-1])


class StrokeCountingOnlyTests(unittest.TestCase):
    def test_disabled_stroke_rules_keep_counts_and_remove_existing_hit_faults(self):
        from pickvar.stroke_rules import adjudicate_strokes
        events=[dict(type='hit',frame_exact=i,t=i*.1,player_label='P1',fault=True,verdict='OUT',rule_reason='two_partners_hit',rule_candidate='possible_double_hit') for i in range(2)]
        result=adjudicate_strokes(events,detect_faults=False)
        self.assertEqual(len(result),2)
        self.assertTrue(all('fault' not in e and 'rule_candidate' not in e and 'verdict' not in e for e in result))
