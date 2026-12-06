import unittest
import cv2
import numpy as np
from pickvar.frame_cache import ExactFrameCache


class FrameCacheTests(unittest.TestCase):
    def test_only_identical_pixels_reuse_model_inference(self):
        cache=ExactFrameCache();im=np.zeros((64,64,3),np.uint8)
        self.assertFalse(cache.update(im));self.assertTrue(cache.update(im.copy()))
        # A single changed ball pixel must force new inference, even with a
        # negligible whole-image mean difference.
        im[32,32,1]=1
        self.assertFalse(cache.update(im));self.assertEqual(cache.unique_id,2)
        self.assertTrue(cache.update(im))
        self.assertFalse(cache.update(np.zeros((32,32,3),np.uint8)))

    def test_reused_decoder_buffer_cannot_hide_changed_pixels(self):
        cache=ExactFrameCache();frame=np.zeros((20,20,3),np.uint8);cache.update(frame)
        frame[0,0]=[10,20,30];self.assertFalse(cache.update(frame))
