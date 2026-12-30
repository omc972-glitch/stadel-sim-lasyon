import unittest,tempfile
from unittest.mock import patch
from stadel3 import *

app=QApplication.instance() or QApplication([])
app.setStyle('Fusion');app.setStyleSheet(STYLE)

class Lab(unittest.TestCase):
    def setUp(self):
        self.d=Desk(False);self.d.timer.stop();self.addCleanup(self.d.close)
    def start(self):
        d=self.d
        d.advance();d.advance();d.advance()
        self.assertEqual(d.col.phase,2)
        d.col.step(6,100);d.advance();d.col.step(4,100);d.advance()
        d.tick();d.job.result(timeout=20);d.tick()
        self.assertEqual(d.frame.ndim,3)
        d.camera();d.tick()
        self.assertEqual(d.frame.ndim,2)
    def test_molecule(self):
        d=self.d
        for ext in ['xyz','pdb','sdf','mol2']:
            file=ROOT/'examples'/('su.'+ext)
            with patch.object(QFileDialog,'getOpenFileName',return_value=(str(file),'')),patch.object(QMessageBox,'warning',side_effect=AssertionError):
                d.load()
            self.assertEqual(d.sample['name'],file.name)
        self.start()
        d.tilt.setValue(40);d.tick();d.job.result();d.tick()
        d.fft.click();d.tick()
        self.assertAlmostEqual(d.scale,1/(512*d.pitch))
        self.assertGreater(d.frame.std(),2)
    def test_capture(self):
        d=self.d;self.start();d.capture()
        for i in range(8):d.next=0;d.tick()
        self.assertTrue(d.frozen);self.assertEqual(d.meta['frames'],8)
        old=d.frame.copy();d.tick();np.testing.assert_array_equal(old,d.frame)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ölçüm.png';d.line=[10,20,100,20];d.export(path)
            with Image.open(path) as im:
                self.assertEqual(json.loads(im.info['STADEL'])['line_px'],d.line)
                np.testing.assert_array_equal(old,np.asarray(im))
            d.capture();d.advance();d.eject.click()
            with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'')),patch.object(QInputDialog,'getDouble',return_value=(.3,True)):
                d.load()
            self.start();d.capture();d.next=0;d.tick();d.capture()
            self.assertTrue(d.frozen);self.assertEqual(d.meta['frames'],1)
    def test_focus(self):
        f=eng.project(eng.gold_sample(),200000,0,0,0,0)
        self.assertGreater(np.asarray(eng.optics(f,0,0,0,False)).std(),np.asarray(eng.optics(f,120,20,10,False)).std())

