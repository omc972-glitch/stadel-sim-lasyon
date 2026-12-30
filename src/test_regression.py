import unittest,tempfile
from pathlib import Path
import numpy as np
import molecule,instrument,gold,specimen

class Regression(unittest.TestCase):
    def test_water(self):
        fmt,parts=molecule.records(Path(__file__).resolve().parents[1]/'examples/su.pdb')
        s=molecule.sample(molecule.read_atoms(fmt,parts[0]),'water')
        for mag in (200000,1000000,2000000):
            pitch=molecule.extent(s)*50000/mag/512
            im=molecule.projection(s,pitch,[0,0])[24:536,224:736]
            print('water',mag,im.mean(),im.std())
            self.assertGreater(im.std(),.01)
        self.assertGreater(specimen.section(np.array([0.]),np.array([0.]),s,pitch)[0],0)
    def test_xyz(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'movie.xyz'
            p.write_bytes(b'1\r\n\r\nC 0 0 0\r\n\n2\nframe2\nH 0 0 0\nH 0 1 0')
            fmt,parts=molecule.records(p)
            self.assertEqual([len(molecule.read_atoms(fmt,a)) for a in parts],[1,2])
            p.write_bytes(p.read_bytes()+b'\n2\nmissing\nH 0 0 0')
            with self.assertRaises(ValueError):molecule.records(p)
    def test_contrast(self):
        for u in [470,495]:
            b=molecule.scattering(np.array([0.,u]),np.zeros(2),np.array([6,79]),.01,960,560)
            self.assertAlmostEqual(b[280,480],6**1.3,places=4)
    def test_gold(self):
        for pitch in (15.,2.):
            a,b=[gold.brightfield(0,0,pitch+v) for v in (-.00001,.00001)]
            self.assertLess(abs(a.std()-b.std()),.05)
    def test_focus_scale(self):
        f=instrument.project(instrument.gold_sample(),200000,0,0,0,0)
        def im(p,z):return np.asarray(instrument.optics(f,z,0,0,False,pitch=p),float)
        self.assertGreater(abs(im(.1,72)-im(.1,-72)).mean(),.1)
        self.assertGreater(abs(im(.1,72)-im(100,72)).mean(),.1)

    def test_downsample(self):
        from PIL import Image
        img=Image.fromarray(np.tile(np.array([0,255],np.uint8),(1024,512)))
        sample=dict(data=img,pixel=1.,span=1024,type='L')
        raw=np.fft.irfft2(instrument.project(sample,1,0,0,0,0))
        self.assertLess(abs(raw[256,256]-127.5),2)
        self.assertLess(raw[100:-100,100:-100].std(),1)

    def test_alpha(self):
        from PIL import Image
        from unittest.mock import patch
        from test_lab import Desk,QFileDialog,QInputDialog
        with tempfile.TemporaryDirectory() as folder:
            fn=Path(folder)/'alpha.png'
            im=Image.new('RGBA',(32,32),(0,0,0,0))
            im.putpixel((5,5),(255,255,255,0))
            im.save(fn)
            d=Desk(False);d.timer.stop();self.addCleanup(d.close)
            with patch.object(QFileDialog,'getOpenFileName',return_value=(str(fn),'')),patch.object(QInputDialog,'getDouble',return_value=(1.,True)):
                d.load()
            self.assertEqual(d.sample['data'].getextrema(),(230,230))
