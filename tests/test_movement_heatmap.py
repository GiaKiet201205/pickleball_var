"""Movement heatmaps can use relative court coordinates without asserting calibration."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.main import _player_summary

class HeatmapTests(unittest.TestCase):
    def result(self,calibrated=False):
        return {'meta':{'calibrated':calibrated,'width':1080,'height':1920},'events':[],
                'players':{0:[{'id':1,'bbox':[300,600,400,700],'scene_xy':[.2,.8],'state':'det'}],
                           1:[{'id':1,'bbox':[310,610,410,710],'scene_xy':[.25,.75],'state':'det'}]}}
    def test_both_camera_views_show_relative_positions_without_enabling_calibration(self):
        for view in ['side','topdown']:
            r=self.result();r['meta']['view']=view
            _,_,heat=_player_summary(r,player_labels={1:'P3'})
            self.assertEqual(sum(c['count'] for c in heat),2)
            self.assertTrue(all(0<c['x']<1 and 0<c['y']<1 for c in heat))
            self.assertFalse(r['meta']['calibrated'])
    def test_viewport_bbox_is_not_faked_into_a_court_position(self):
        r=self.result()
        for ps in r['players'].values():ps[0].pop('scene_xy')
        self.assertEqual(_player_summary(r,player_labels={1:'P1'})[2],[])
    def test_calibrated_heatmap_prefers_metric_positions(self):
        r=self.result(True)
        for ps in r['players'].values():ps[0]['court_xy']=[3.,10.]
        heat=_player_summary(r,player_labels={1:'P1'})[2]
        self.assertEqual(sum(c['count'] for c in heat),2)
        self.assertTrue(all(2<c['x']<4 and 9<c['y']<11 for c in heat))
    def test_predictions_and_invalid_scene_coordinates_do_not_create_hotspots(self):
        for coords,state in [([float('nan'),.5],'det'),([9.,9.],'det'),([.2,.8],'pred')]:
            r=self.result()
            for ps in r['players'].values():ps[0].update(scene_xy=coords,state=state)
            self.assertEqual(_player_summary(r,player_labels={1:'P1'})[2],[])

if __name__=='__main__':unittest.main()
