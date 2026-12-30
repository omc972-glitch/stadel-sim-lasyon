"""Bounded-size disk-backed event batches. Owned temporary files close with result."""
import tempfile,shutil
import numpy as np
from tutu_calibration import response
from tutu_eds import STEP

class Blocks:
    def __init__(self,dtype,ncol=1):
        self.file=tempfile.TemporaryFile()
        self.dtype=np.dtype(dtype)
        self.ncol=ncol
        self.count=0
    def append(self,data):
        self.file.write(data.tobytes())
        self.count+=len(data)
    def __bool__(self):return self.count>0
    def __iter__(self):
        self.file.seek(0)
        while True:
            b=self.file.read(65536*self.dtype.itemsize*self.ncol)
            if not b:break
            a=np.frombuffer(b,self.dtype)
            yield a if self.ncol==1 else a.reshape(-1,self.ncol)
    def find(self,ident):
        for block in self:
            rows=block[block['id']==ident] if self.ncol==1 else block[block[:,1]==ident]
            yield from rows
    def close(self):self.file.close()
    def __del__(self):
        if hasattr(self,'file'):self.close()

def space(required):
    if shutil.disk_usage(tempfile.gettempdir()).free<required+128*1024**2:
        raise ValueError(f'Geçici disk alanı yetersiz. En az {required/1e9:.2f} GB gerekiyor.')

class Electronics:
    def __init__(self,d,m,rng):
        self.d=d;self.rng=rng
        self.hist=np.zeros(m,np.int64)
        self.out=Blocks('f8',6)
        self.pending=None
        self.dead=-1.
        self.buf=[]
    def flush(self):
        if not self.buf:return
        self.out.append(np.asarray(self.buf,dtype=float));self.buf.clear()
    def complete(self):
        if self.pending is None:return
        t,p,e=self.pending
        mu,sigma=response(self.energy,self.d)
        measured=self.rng.normal(mu,sigma)
        ch=round(measured/STEP)
        valid=0<=ch<len(self.hist)
        if valid:self.hist[ch]+=1
        self.buf.append((t,p,e,0 if valid else 3,measured,ch))
        self.pending=None
    def process(self,hits):
        if not hits:return
        a=np.vstack(hits)
        for t,p,e in a[np.argsort(a[:,0],kind='stable')]:
            if self.pending is not None and t-self.pending[0]<self.d['pair_us']*1e-6:
                self.energy+=e
                self.buf.append((t,p,e,1,-1,-100))
            else:
                self.complete()
                if t<self.dead:self.buf.append((t,p,e,2,-1,-100))
                else:
                    self.pending=(t,p,e);self.energy=e
                    self.dead=t+self.d['dead_us']*1e-6
            if len(self.buf)>=8192:self.flush()
        self.flush()
