"""Lance asl.run avec un faux détecteur de main (MediaPipe indisponible hors ligne)."""
import sys
import numpy as np
import asl.keypoints as K

class FakeDetector:
    def __init__(self, *a, **k): self.n = 0; self.last_step = ""
    def __call__(self, img):
        self.n += 1
        if self.n % 4 == 0:
            return None, None, ""
        lm = np.random.default_rng(self.n).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
        return lm, (0.3, 0.3, 0.7, 0.7), "Right"
    def close(self): pass

K.HandDetector = FakeDetector
from asl.run import main
main(sys.argv[1:])
