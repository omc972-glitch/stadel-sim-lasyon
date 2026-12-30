import unittest,zipfile,tempfile,time
from pathlib import Path
from test_lab import Desk,app
from tutu_ui import Tutu
import tutu_engine as h
import numpy as np
class Transfer(unittest.TestCase):
    def test_export(self):
        d=Desk(False);d.timer.stop();self.addCleanup(d.close)
        d.live.click();d.col.step(6,90);d.tick();d.col.step(4,90);d.tick();d.job.result();d.tick()
        d.frames.setCurrentIndex(0);d.capture();d.next=0;d.tick()
        d.line=[10,20,13,24];d.sendbtn.click();app.processEvents()
        w=d.findChild(Tutu);self.assertIsNotNone(w)
        self.assertEqual(w.energy.value(),120)
        self.assertTrue(w.tabs.isTabVisible(4))
        self.assertAlmostEqual(w.profile[-1,0],5*d.scale)
        np.testing.assert_array_equal(w.frame,d.frame)
        w.n.setValue(100);w.go.click()
        t=time.monotonic()
        while w.timer.isActive() and time.monotonic()-t<15:app.processEvents();time.sleep(.01)
        self.assertIsNotNone(w.mc,w.status.text())
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'a.zip'
            h.archive(p,w.frame,w.meta,w.mc)
            with zipfile.ZipFile(p) as z:
                self.assertIsNone(z.testzip());z.extract('stadel.png',folder)
            a,m=h.read_png(Path(folder)/'stadel.png')
            np.testing.assert_array_equal(a,d.frame);self.assertEqual(m,w.meta)
        w.energy.setValue(5);self.assertIsNone(w.mc);w.close()
    def test_balance(self):
        args=([({'H':2,'O':1},1,80),({'C':1},2.26,5)],10,500,42)
        a=h.run(*args);b=h.run(*args)
        np.testing.assert_array_equal(a[2],b[2])
        r=a[0];self.assertEqual(sum(r[k] for k in ['back','through','stopped','pending']),500)
        self.assertAlmostEqual(r['balance_keV'],0)
        self.assertEqual(h.run(*args,maxsteps=0)[0]['pending'],500)
        for e in [0,201,float('nan')]:
            with self.assertRaises(ValueError):h.run(args[0],e,100,42)
        with self.assertRaises(ValueError):h.run([({'Xx':1},5,10)],10,20,42)

class Physics(unittest.TestCase):
    def _synthetic_table(self):
        e=np.geomspace(.02,30.,26)
        sigma=np.geomspace(10.,.1,26)
        t=np.column_stack((e,sigma))
        a=np.tile(np.linspace(0.,180.,200,dtype='f4'),(26,1))
        a[:,0]=0.;a[:,-1]=180.
        return t,a
    def test_grid(self):
        t,a=self._synthetic_table()
        np.testing.assert_allclose(h.polar_angle(t,a,np.full(201,t[-1,0]),h.PROB),
                                   np.deg2rad(np.r_[0.,a[-1].astype(float)]),atol=1e-10)
        np.testing.assert_allclose(h.PROB[[100,150,199,200]],[.9,.98,.9996,1])
        m=[(t,a,13,1.)]
        e=np.sqrt(t[1:,0]*t[:-1,0])
        np.testing.assert_allclose(h.collision_rates(m,e)[0],6.02214076*np.sqrt(t[1:,1]*t[:-1,1]))
    def test_flight(self):
        t,a=self._synthetic_table()
        t[:,1]=1/6.02214076
        x,e,hit=h.flight(np.full(3,10.),[(t,a,13,1.)],np.array([0.,.25,.5]),np.full(3,.3))
        np.testing.assert_allclose(x,[0,.25,.3])
        np.testing.assert_array_equal(hit,[False,False,True])
        self.assertTrue(np.all(np.diff(e)<0))

class TEMandEDS(unittest.TestCase):
    def test_high_energy(self):
        for e,wave in [(120,3.3492),(160,2.851),(200,2.50793)]:
            info,tracks,end=h.run([({'Cu':1},8.96,50),({'Fe':1},7.87,15)],e,2000,42)
            tem=info['tem'];d=info['eds'];a=d['data']
            self.assertAlmostEqual(tem['wavelength_pm'],wave,delta=.002)
            self.assertEqual(sum(tem['angular_counts']),info['through'])
            self.assertEqual(tem['bf']+tem['outside_aperture'],info['through'])
            np.testing.assert_allclose(np.linalg.norm(end[:,5:],axis=1),1,atol=1e-10)
            self.assertEqual(info['pending'],0);self.assertAlmostEqual(info['balance_keV'],0)
            self.assertTrue(np.isfinite(a).all() and (a>=0).all())
            np.testing.assert_allclose(a[:,1:7].sum(1),a[:,7])
            self.assertTrue((a[:,1:7].sum(0)>0).all())
            self.assertAlmostEqual(a[780+np.argmax(a[780:830,1]),0],8.04,delta=.025)
            self.assertTrue(any(l['transition']=='KL3' and l['element']=='Fe' and l['fluorescence']>0 for l in d['lines_per_electron']))
            self.assertEqual(len(a),e*100+1)

    def test_thresholds_and_detector(self):
        args=([({'Cu':1},8.96,100)],8,300,43)
        a=h.run(*args,detector=dict(pair_us=0))[0]['eds']
        b=h.run(*args,detector=dict(pair_us=0,duration_s=20))[0]['eds']
        self.assertFalse(any(l['shell']=='K' for l in a['lines_per_electron']))
        np.testing.assert_allclose(a['data'][:,7]*2,b['data'][:,7])
        self.assertEqual(a['data'][:,6].sum(),0)
        self.assertRaises(ValueError,h.run,*args,detector={'takeoff_deg':0})
        self.assertRaises(ValueError,h.run,*args,aperture=0)
        from tutu_eds import vacancy
        self.assertEqual(vacancy(8.,8.,2),0)

    def test_small_angles(self):
        t,a,_=h.table('C')
        angles=h.scatter_angle(t,a,6,np.full(3,200.),np.array([.01,.5,.9999]))
        self.assertTrue(0<angles[0]<angles[1]<angles[2]<np.pi)
        sig=h.sigma_nm2(t,6,np.array([30.,120.,200.]))
        self.assertTrue(sig[0]>sig[1]>sig[2]>0)
        if t is not None:
            np.testing.assert_allclose(sig[0],.01*t[-1,1])

    def test_spectrum_zip(self):
        result=h.run([({'Au':1},19.32,20)],120,200,2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.zip'
            h.archive(path,None,None,result)
            with zipfile.ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                self.assertIn('angles.csv',z.namelist())
                self.assertIn(b'sum_peak',z.read('eds.csv').splitlines()[0])
                self.assertIn(b'Au',z.read('transport.json'))
