import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography
from pickvar.calibration_registry import register_calibration,find_calibration

class CalibrationRegistryTests(unittest.TestCase):
    def test_confirmed_video_matches_even_after_upload_renames_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'original.webm';video.write_bytes(b'original video')
            h=CourtHomography(np.eye(3),{'image_size':[1080,1920],'cam':'top','rms_cm':2.2})
            folder=root/'calibration';folder.mkdir();original=folder/'top.json';h.save(original);before=original.read_bytes()
            registered=register_calibration(h,video,'top',[1080,1920],folder)
            upload=root/'random-upload.webm';upload.write_bytes(video.read_bytes())
            self.assertEqual(find_calibration(upload,'top',[1080,1920],folder),registered)
            self.assertEqual(original.read_bytes(),before)
            self.assertNotIn('video_sha256',h.meta)

    def test_other_camera_resolution_or_video_cannot_reuse_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'video.webm';video.write_bytes(b'video A');folder=root/'calibration'
            register_calibration(CourtHomography(np.eye(3)),video,'top',[1080,1920],folder)
            self.assertIsNone(find_calibration(video,'side',[1080,1920],folder))
            self.assertIsNone(find_calibration(video,'top',[720,1280],folder))
            video.write_bytes(b'video B with same filename')
            self.assertIsNone(find_calibration(video,'top',[1080,1920],folder))

    def test_unbound_legacy_calibration_remains_available_but_is_not_applied_implicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'video.webm';video.write_bytes(b'video');folder=root/'calibration';folder.mkdir()
            CourtHomography(np.eye(3),{'cam':'top','image_size':[1080,1920]}).save(folder/'top.json')
            self.assertIsNone(find_calibration(video,'top',[1080,1920],folder))

class CalibrationQualityTests(unittest.TestCase):
    def test_high_fit_error_blocks_line_calls_but_keeps_bounce_evidence(self):
        from pickvar.events import compute_events
        from pickvar.config import load_config
        ball=[{'f':f,'x':100.+f,'y':100.-10*abs(f-15.3),'seg':1,'state':'det','conf':.9} for f in range(32)]
        for error,enabled in [(2.2,True),(13.1,False)]:
            h=CourtHomography(np.eye(3),{'rms_cm':error})
            events=compute_events(ball,{},h,30,'side',load_config())
            bounce=next(event for event in events if event['type']=='bounce')
            self.assertEqual('verdict' in bounce,enabled)
            if not enabled:
                self.assertTrue(bounce['needs_review'])
                self.assertEqual(bounce['line_call_reason'],'calibration_fit_error')

if __name__=='__main__':unittest.main()
