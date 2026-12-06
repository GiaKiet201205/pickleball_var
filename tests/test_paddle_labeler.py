"""Mouse interactions and saving, without opening a GUI or starting training."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('paddle_labeler',ROOT/'scripts/14_paddle.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
Canvas=module.PaddleLabelCanvas


def drag(canvas,start,end,flags=0):
    canvas.mouse(cv2.EVENT_LBUTTONDOWN,*start,flags)
    canvas.mouse(cv2.EVENT_MOUSEMOVE,*end,flags)
    canvas.mouse(cv2.EVENT_LBUTTONUP,*end,flags)


class PaddleLabelerTests(unittest.TestCase):
    def test_drag_any_direction_has_ordered_corners_without_enter(self):
        for start,end in [((10,20),(40,60)),((40,60),(10,20)),((10,60),(40,20))]:
            canvas=Canvas(100,100,1)
            drag(canvas,start,end)
            self.assertEqual(canvas.polygons,[[[10.,20.],[40.,20.],[40.,60.],[10.,60.]]])
            self.assertIsNone(canvas.box_start)
            self.assertEqual(canvas.preview,[])

    def test_live_preview_is_not_committed_before_release(self):
        canvas=Canvas(100,100,1)
        canvas.mouse(cv2.EVENT_LBUTTONDOWN,10,10,0)
        canvas.mouse(cv2.EVENT_MOUSEMOVE,40,50,cv2.EVENT_FLAG_LBUTTON)
        self.assertEqual(len(canvas.preview),4)
        self.assertEqual(canvas.polygons,[])
        with self.assertRaises(ValueError):canvas.rows()
        canvas.mouse(cv2.EVENT_LBUTTONUP,40,50,0)
        self.assertEqual(len(canvas.polygons),1)

    def test_shift_square_clips_at_image_edge_without_changing_aspect(self):
        canvas=Canvas(100,80,1)
        drag(canvas,(90,60),(200,100),cv2.EVENT_FLAG_SHIFTKEY)
        bounds=np.asarray(canvas.polygons[0])
        self.assertEqual(bounds.max(0).tolist(),[100.,70.])
        self.assertEqual((bounds.max(0)-bounds.min(0)).tolist(),[10.,10.])

    def test_zoom_and_pan_save_original_image_coordinates(self):
        canvas=Canvas(200,100,.5)
        canvas.mouse(cv2.EVENT_MOUSEWHEEL,20,20,120)
        canvas.mouse(cv2.EVENT_RBUTTONDOWN,30,30,0)
        canvas.mouse(cv2.EVENT_MOUSEMOVE,50,40,0)
        canvas.mouse(cv2.EVENT_RBUTTONUP,50,40,0)
        start=np.array([40,30])*canvas.scale+canvas.offset
        end=np.array([100,70])*canvas.scale+canvas.offset
        drag(canvas,start,end)
        row=list(map(float,canvas.rows()[0].split()))
        np.testing.assert_allclose(row,[0,.2,.3,.5,.3,.5,.7,.2,.7],atol=1e-6)

    def test_outside_release_is_clipped_and_click_is_not_a_label(self):
        canvas=Canvas(100,100,1)
        drag(canvas,(10,10),(200,-40))
        self.assertEqual(canvas.polygons[0],[[10.,0.],[100.,0.],[100.,10.],[10.,10.]])
        drag(canvas,(20,20),(20,20))
        self.assertEqual(len(canvas.polygons),1)
        drag(canvas,(-1,-1),(50,50))
        self.assertEqual(len(canvas.polygons),1)

    def test_old_polygons_undo_and_clear(self):
        old=[[[10,10],[30,12],[20,40]]]
        canvas=Canvas(100,100,1,old)
        drag(canvas,(50,50),(70,70))
        canvas.undo()
        self.assertEqual(canvas.polygons,old)
        self.assertEqual(old,[[[10,10],[30,12],[20,40]]])
        canvas.clear()
        self.assertEqual(canvas.rows(),[])
        self.assertEqual(old,[[[10,10],[30,12],[20,40]]])

    def test_polygon_mode_still_accepts_points(self):
        canvas=Canvas(100,100,1,mode='polygon')
        for x,y in [(10,10),(30,10),(20,30)]:
            canvas.mouse(cv2.EVENT_LBUTTONDOWN,x,y,0)
            canvas.mouse(cv2.EVENT_LBUTTONUP,x,y,0)
        self.assertEqual(canvas.pending,[[10.,10.],[30.,10.],[20.,30.]])
        self.assertEqual(canvas.polygons,[])
        canvas.undo()
        self.assertEqual(len(canvas.pending),2)

    def run_editor(self,root,save,concurrent_add=False):
        root=Path(root)
        image=root/'image.jpg';label=root/'label.txt'
        cv2.imwrite(str(image),np.zeros((100,100,3),np.uint8))
        label.write_text('0 .1 .1 .3 .1 .2 .3\n')
        manifest={'images':[{'image':'image.jpg','label':'label.txt','reviewed':False}]}
        (root/'manifest.json').write_text(json.dumps(manifest))
        callback={};step=[0]
        def set_callback(window,handler):callback['mouse']=handler
        def key(delay):
            step[0]+=1
            if step[0]==1:
                if concurrent_add:
                    latest=json.loads((root/'manifest.json').read_text())
                    latest['images'].append({'image':'new_video.jpg','label':'new_video.txt','reviewed':False})
                    (root/'manifest.json').write_text(json.dumps(latest))
                return ord('c')
            drag(SimpleNamespace(mouse=callback['mouse']),(20,30),(40,50))
            return ord('s') if save else ord('n')
        with patch.object(module.cv2,'namedWindow'),patch.object(module.cv2,'setMouseCallback',side_effect=set_callback), \
             patch.object(module.cv2,'imshow'),patch.object(module.cv2,'waitKey',side_effect=key), \
             patch.object(module.cv2,'destroyAllWindows'):
            module.label(SimpleNamespace(dataset=root,review_all=True,label_mode='box'))
        return json.loads((root/'manifest.json').read_text()),label.read_text()

    def test_save_updates_labels_and_review_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest,text=self.run_editor(tmp,save=True)
            self.assertEqual(text,'0 0.200000 0.300000 0.400000 0.300000 0.400000 0.500000 0.200000 0.500000\n')
            item=manifest['images'][0]
            self.assertTrue(item['reviewed'])
            self.assertEqual(item['editor_mode'],'box')
            self.assertEqual(item['label_hash'],module.digest(Path(tmp)/'label.txt'))

    def test_saving_open_label_window_retains_newly_appended_video_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest,text=self.run_editor(tmp,save=True,concurrent_add=True)
            self.assertEqual(len(manifest['images']),2)
            self.assertEqual(manifest['images'][1]['image'],'new_video.jpg')
            self.assertFalse(manifest['images'][1]['reviewed'])

    def test_skip_does_not_write_edited_labels_or_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest,text=self.run_editor(tmp,save=False)
            self.assertEqual(text,'0 .1 .1 .3 .1 .2 .3\n')
            self.assertFalse(manifest['images'][0]['reviewed'])


if __name__=='__main__':unittest.main()
