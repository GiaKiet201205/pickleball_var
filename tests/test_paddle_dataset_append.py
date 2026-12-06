"""Appending source videos must never discard a user's reviewed labels."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('paddle_append_tool',ROOT/'scripts/14_paddle.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class PaddleDatasetAppendTests(unittest.TestCase):
    def setup_dataset(self,tmp):
        root=Path(tmp)/'dataset';videos=Path(tmp)/'videos';videos.mkdir()
        items=[]
        for split in ('train','val'):
            video=videos/f'{split}.mp4';video.write_bytes(split.encode())
            (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
            image=root/f'images/{split}/old.jpg';cv2.imwrite(str(image),np.zeros((20,20,3),np.uint8))
            label=root/f'labels/{split}/old.txt';label.write_text('0 .1 .1 .2 .1 .2 .2\n')
            items.append({'image':str(image.relative_to(root)),'label':str(label.relative_to(root)),
                          'group':module.digest(video),'source':str(video),'split':split,'reviewed':True,
                          'image_hash':module.digest(image),'label_hash':module.digest(label)})
        (root/'manifest.json').write_text(json.dumps({'images':items}))
        args=SimpleNamespace(dataset=root,videos=videos,val_video=None,append_split='train',max_per_video=3,append=True)
        return root,videos,args,items

    def capture(self):
        cap=MagicMock();cap.isOpened.return_value=True;cap.get.return_value=3
        cap.read.return_value=(True,np.zeros((20,20,3),np.uint8))
        return cap

    def test_append_preserves_old_files_reviews_and_splits_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            snapshots={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file() and p.suffix!='.json'}
            (videos/'new.mkv').write_bytes(b'new video')
            cap=self.capture()
            with patch.object(module.cv2,'VideoCapture',return_value=cap) as create:
                module.prepare(args)
                module.prepare(args)
                self.assertEqual(create.call_count,1)
            current=json.loads((root/'manifest.json').read_text())['images']
            self.assertEqual(current[:2],old)
            self.assertEqual(len(current),5)
            self.assertTrue(all(not item['reviewed'] and item['split']=='train' for item in current[2:]))
            for relative,content in snapshots.items():self.assertEqual((root/relative).read_bytes(),content)
            self.assertEqual(len(list(root.glob('manifest.before_append_*.json'))),1)

    def test_explicit_val_split_keeps_existing_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            (videos/'new.mp4').write_bytes(b'new');args.append_split='val'
            with patch.object(module.cv2,'VideoCapture',return_value=self.capture()):module.prepare(args)
            items=json.loads((root/'manifest.json').read_text())['images']
            self.assertEqual(items[:2],old)
            self.assertTrue(all(item['split']=='val' for item in items[2:]))

    def test_renamed_existing_video_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            (videos/'duplicate.mp4').write_bytes((videos/'train.mp4').read_bytes())
            with patch.object(module.cv2,'VideoCapture') as create:
                module.prepare(args);create.assert_not_called()
            self.assertEqual(json.loads((root/'manifest.json').read_text())['images'],old)

    def test_add_more_frames_from_one_known_video_preserves_split_and_does_not_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            old[0]['frame']=1
            (root/'manifest.json').write_text(json.dumps({'images':old}))
            args.video=videos/'train.mp4';args.add_frames=3;args.append_split='val'
            cap=self.capture();cap.get.return_value=12
            with patch.object(module.cv2,'VideoCapture',return_value=cap):
                module.prepare(args)
                first=json.loads((root/'manifest.json').read_text())['images']
                module.prepare(args)
            final=json.loads((root/'manifest.json').read_text())['images']
            self.assertEqual(first[:2],old)
            self.assertEqual(final[:5],first)
            self.assertEqual(len(final),8)
            additions=final[2:]
            self.assertTrue(all(item['group']==old[0]['group'] and item['split']=='train' for item in additions))
            self.assertTrue(all(not item['reviewed'] for item in additions))
            chosen=[item['frame'] for item in additions]
            self.assertEqual(len(set(chosen)),6)
            self.assertNotIn(1,chosen)

    def test_frame_sampling_fills_gaps_and_stops_at_available_frames(self):
        frames=module.additional_frame_indices(100,[0,50,99],3)
        self.assertEqual(len(frames),3)
        self.assertTrue(all(0<f<99 and f!=50 for f in frames))
        self.assertEqual(module.additional_frame_indices(4,[0,2],30),[1,3])
        self.assertEqual(module.additional_frame_indices(3,[0,1,2],30),[])

    def test_unreadable_video_does_not_publish_partial_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            (videos/'new.mp4').write_bytes(b'new')
            before=(root/'manifest.json').read_bytes()
            cap=self.capture();cap.read.return_value=(False,None)
            with patch.object(module.cv2,'VideoCapture',return_value=cap):
                with self.assertRaisesRegex(ValueError,'Không trích được'):module.prepare(args)
            self.assertEqual((root/'manifest.json').read_bytes(),before)
            self.assertEqual(len(list((root/'images').rglob('*.jpg'))),2)
            cap.release.assert_called_once()

    def test_review_saved_during_extraction_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,videos,args,old=self.setup_dataset(tmp)
            (videos/'new.mp4').write_bytes(b'new')
            cap=self.capture()
            def concurrent_review():
                data=json.loads((root/'manifest.json').read_text());data['edited_during_append']=True
                (root/'manifest.json').write_text(json.dumps(data))
                return True,np.zeros((20,20,3),np.uint8)
            cap.read.side_effect=concurrent_review
            with patch.object(module.cv2,'VideoCapture',return_value=cap):
                with self.assertRaisesRegex(ValueError,'Nhãn vừa được cập nhật'):module.prepare(args)
            self.assertTrue(json.loads((root/'manifest.json').read_text())['edited_during_append'])
            self.assertEqual(len(list((root/'images').rglob('*.jpg'))),2)


if __name__=='__main__':unittest.main()
