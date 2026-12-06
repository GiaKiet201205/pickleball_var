"""Reuse inference only for pixel-identical source frames, never optical guesses."""
import cv2


class ExactFrameCache:
    def __init__(self):self.previous=None;self.unique_id=0
    def update(self,frame):
        duplicate=self.previous is not None and self.previous.shape==frame.shape and cv2.norm(self.previous,frame,cv2.NORM_INF)==0
        if not duplicate:self.unique_id+=1
        self.previous=frame.copy()
        return duplicate
