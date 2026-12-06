import unittest
import numpy as np
from pickvar.player_identity import PlayerIdentity


class IdentityTests(unittest.TestCase):
    def scene(self,positions):
        frame=np.full((300,400,3),(120,80,30),np.uint8);people=[]
        for raw,x,y,color in positions:
            frame[y:y+30,x:x+24]=color
            people.append(dict(id=raw,bbox=[x,y,x+24,y+30],state='det',conf=.9))
        return frame,people

    def test_detector_ids_reversed_do_not_exchange_public_people(self):
        identity=PlayerIdentity('doubles')
        first=[(10,60,220,(255,255,255)),(20,280,220,(0,0,220)),(30,60,40,(0,220,0)),(40,280,40,(200,0,200))]
        image,people=self.scene(first);before=identity.update(image,people,0)
        image,people=self.scene([(20,65,220,(255,255,255)),(10,275,220,(0,0,220)),(40,65,40,(0,220,0)),(30,275,40,(200,0,200))])
        after=identity.update(image,people,.1)
        self.assertEqual({p['id']:p['bbox'][0]<200 for p in before},{p['id']:p['bbox'][0]<200 for p in after})

    def test_same_team_crossing_preserves_clothing_identity(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(1,60,220,(255,255,255)),(2,280,220,(0,0,220))])
        identity.update(image,people,0)
        image,people=self.scene([(90,260,220,(255,255,255)),(91,80,220,(0,0,220))])
        after=identity.update(image,people,.2)
        self.assertEqual(next(p for p in after if p['id']==1)['bbox'][0],260)

    def test_seek_reidentifies_without_reusing_old_motion_or_position_sort(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(1,60,220,(255,255,255)),(2,280,220,(0,0,220))]);identity.update(image,people,1)
        identity.reset_motion()
        image,people=self.scene([(9,275,220,(255,255,255)),(8,65,220,(0,0,220))])
        after=identity.update(image,people,10)
        self.assertEqual(next(p for p in after if p['id']==1)['bbox'][0],275)

    def test_brief_flow_prediction_keeps_slot_but_does_not_update_appearance(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(10,60,220,(255,255,255))]);identity.update(image,people,0)
        person=dict(people[0],state='pred')
        self.assertEqual(identity.update(image,[person],.1)[0]['id'],1)
        self.assertEqual(identity.update(image,[person],.6),[])

    def test_identical_jerseys_follow_motion_through_a_detector_id_swap(self):
        identity=PlayerIdentity('doubles');red=(0,0,220)
        for t,left,right in ((0,100,200),(.1,120,180),(.2,140,160)):
            image,people=self.scene([(1,left,220,red),(2,right,220,red)])
            identity.update(image,people,t)
        image,people=self.scene([(2,160,220,red),(1,140,220,red)])
        after=identity.update(image,people,.3)
        self.assertEqual(next(p for p in after if p['id']==1)['bbox'][0],160)

    def test_sideline_spectator_cannot_fill_an_empty_public_slot(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(10,60,220,(255,255,255)),(20,280,220,(0,0,220))])
        people[1]['player_candidate']=False
        after=identity.update(image,people,0)
        self.assertEqual([p['detector_track_id'] for p in after],[10])

    def test_same_jersey_cannot_teleport_to_distant_new_detection(self):
        identity=PlayerIdentity('singles');red=(0,0,220)
        image,people=self.scene([(10,40,220,red)]);identity.update(image,people,0)
        image,people=self.scene([(20,320,220,red)])
        self.assertEqual(identity.update(image,people,.03),[])

    def test_existing_player_can_step_outside_court_without_losing_number(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(10,60,220,(255,255,255))]);identity.update(image,people,0)
        image,people=self.scene([(10,65,220,(255,255,255))]);people[0]['player_candidate']=False
        self.assertEqual(identity.update(image,people,.1)[0]['id'],1)

    def test_official_inherits_raw_tracker_id_but_not_the_player_identity(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(10,60,220,(20,20,20))]);identity.update(image,people,0)
        image,people=self.scene([(10,65,220,(255,255,255))]);people[0]['player_candidate']=False
        self.assertEqual(identity.update(image,people,.1),[])
        image,people=self.scene([(90,68,220,(20,20,20))])
        self.assertEqual(identity.update(image,people,.2)[0]['id'],1)

    def test_torso_clothing_rejects_official_even_when_floor_dominates_box(self):
        identity=PlayerIdentity('doubles')
        image,people=self.scene([(10,60,220,(100,100,100))])
        kpts=[[0,0,0] for _ in range(17)]
        for i,xy in zip((5,6,12,11),((68,228),(76,228),(76,237),(68,237))):kpts[i]=[*xy,.95]
        people[0]['kpts']=kpts;image[228:238,68:77]=[15,15,15]
        identity.update(image,people,0)
        image[228:238,68:77]=[245,245,245];people[0]['player_candidate']=False
        self.assertEqual(identity.update(image,people,.1),[])
