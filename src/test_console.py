import unittest
from test_lab import Desk,app
import numpy as np
class TestPanel(unittest.TestCase):
    def test_camera(self):
        d=Desk(False);d.timer.stop();self.addCleanup(d.close)
        d.live.click();self.assertEqual(d.col.phase,2)
        d.col.step(6,90);d.tick();self.assertEqual(d.col.phase,4)
        d.col.step(4,90);d.tick();self.assertTrue(d.col.camera)
        d.job.result();d.tick()
        raw=d.frame.copy()
        self.assertEqual(d.hist.sum(),512*512)
        d.auto.click();d.invert.click()
        np.testing.assert_array_equal(d.frame,raw)
        d.reset_lut();np.testing.assert_array_equal(d.lut,np.arange(256))
        d.digital(1);self.assertEqual(d.zoomfactor,2)
        d.record.click();self.assertTrue(d.locked)
        d.next=0;d.tick();d.record.click();self.assertTrue(d.frozen)
        d.live.click();self.assertFalse(d.frozen)
