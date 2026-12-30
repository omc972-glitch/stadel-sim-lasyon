import unittest,zipfile,tempfile,io,json
from pathlib import Path
import numpy as np
import tutu_engine as h
from tutu_calibration import zeta_net,zeta_wt,composition
from photon_events import deflect

class PhotonTests(unittest.TestCase):
    def test_events(self):
        args=([({'Cu':1},8.96,50),({'Fe':1},7.87,15)],200,500,42)
        d=dict(tutu_200=True,photons=True,duration_s=.5)
        run=h.run(*args,detector=d)
        eds=run[0]['eds'];ev=eds['events']
        self.assertTrue(ev['enabled'])
        self.assertEqual(ev['outcomes']['limit'],0)
        self.assertEqual(ev['detected'],eds['data'][:,-1].sum())
        self.assertGreater(ev['children'],0)
        self.assertGreater(ev['detected'],0)
        self.assertAlmostEqual(eds['detector']['dead_us'],19.3840233,places=5)
        alt=h.run(*args,detector=d)[0]['eds']
        np.testing.assert_array_equal(eds['data'],alt['data'])
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'events.zip'
            h.archive(p,None,None,run)
            with zipfile.ZipFile(p) as f:
                a=np.load(io.BytesIO(f.read('photons.npy')),allow_pickle=False)
                self.assertEqual(len(a),ev['segments'])
                self.assertIn('pulses.csv',f.namelist())
                self.assertEqual(json.loads(f.read('transport.json'))['eds']['events']['primary'],ev['primary'])
                terminal=~np.isin(a['event'],[0,3,4])
                np.testing.assert_array_equal(np.sort(a['id'][terminal]),np.arange(ev['primary']+ev['children']))
                parents=a[a['parent']>=0]
                self.assertTrue(np.all(parents['parent']<parents['id']))
                self.assertTrue(np.all(a['end_keV']<=a['start_keV']))
                self.assertTrue(np.isfinite(a['z1']).all())

    def test_geometry(self):
        v=np.tile([0.,0.,1.],(500,1))
        e=np.full(500,80.)
        c=np.arange(500)%2==0
        w,f=deflect(v,e,c,np.random.default_rng(13))
        np.testing.assert_allclose(np.linalg.norm(w,axis=1),1.)
        np.testing.assert_allclose(1/f-1/e,c*(1-w[:,2])/511)
        self.assertTrue(np.all(f[c]<80))

    def test_limits(self):
        args=([({'Fe':1},7.87,100)],15,20,12)
        self.assertRaises(ValueError,h.run,*args,detector={'tutu_200':True})
        with self.assertRaisesRegex(ValueError,'disk'):
            h.run(*args,detector=dict(photons=True,current_pA=1e5,duration_s=1e4))


    def test_calibration(self):
        layers=[({'Fe':1,'Mn':1},7.5,100)]
        det=dict(current_pA=970,duration_s=60)
        z=zeta_net(layers,200,det)
        self.assertTrue(z['reference_conditions'])
        self.assertAlmostEqual(zeta_wt(z['net_Ka'])['Fe'],100*55.85/(55.85+54.94))
        self.assertIsNone(zeta_net(layers,120,det))
        self.assertIsNone(zeta_net([({'Cu':1},8.96,50)],200,det))
        self.assertAlmostEqual(composition({'Si':146,'Fe':100})['Fe'],50)
        self.assertRaises(ValueError,composition,{'Si':10,'Cu':1})
        self.assertRaises(ValueError,zeta_wt,{'Fe':0,'Mn':0})

class StreamingAndStandards(unittest.TestCase):
    def test_cross_batch_pileup(self):
        from photon_store import Electronics
        d=dict(noise_eV=1.,pair_us=.2,dead_us=2.)
        electronics=Electronics(d,1000,np.random.default_rng(4))
        electronics.process([np.array([[0.,0,1.]])])
        electronics.process([np.array([[1e-7,1,1.],[5e-7,2,1.],[4e-6,3,1.]])])
        electronics.complete();electronics.flush()
        p=np.vstack(list(electronics.out))
        self.assertEqual(electronics.hist.sum(),2)
        self.assertEqual(sorted(p[:,3]),[0,0,1,2])
        self.assertAlmostEqual(p[p[:,1]==0,4][0],2.,delta=.2)

    def test_oxide(self):
        import tutu_oxide
        data=tutu_oxide.reference()
        for el,rec in data['profiles'].items():
            self.assertAlmostEqual(tutu_oxide.percent(100.,100.*rec['k'],rec['k']),50.0)
            self.assertIn(el,tutu_oxide.SAMPLES)
        det=dict(oxide='Fe',current_pA=1000)
        self.assertRaises(ValueError,h.run,[({'Cu':1},8.96,50)],15,1,1,detector=det)
        self.assertRaises(ValueError,h.run,[(*tutu_oxide.SAMPLES['Fe'],10000)],200,1,1,detector=det)

    def test_relaxation(self):
        from relaxation import Relaxation
        stats={};a=Relaxation([({'Au':1},19.32,10)],stats)
        rng=np.random.default_rng(7)
        e=np.full(5000,100.)
        ids=[];ph=[]
        a.cascade('Au','K',np.arange(len(e)),e,rng,ids,ph)
        self.assertGreater(stats['Auger'],0);self.assertGreater(stats['CK'],0)
        total=sum(q for k,q in stats.items() if k.endswith('_keV'))
        self.assertAlmostEqual(total,e.sum(),places=6)
        radiated=np.bincount(np.concatenate(ids),np.concatenate(ph),minlength=len(e))
        self.assertTrue(np.all(radiated<=e))

    def test_batch_files(self):
        from photon_store import Blocks
        from photon_events import FIELDS
        data=Blocks(FIELDS)
        for k in range(3):
            block=np.zeros(40000,dtype=FIELDS)
            block['id']=2**32+40000*k+np.arange(40000)
            data.append(block)
        self.assertEqual(len(list(data.find(2**32+95555))),1)
        self.assertEqual(sum(len(b) for b in data),120000)
        data.close()
