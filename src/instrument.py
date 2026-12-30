"""STADEL 3.0 • synthetic instrument and camera, distances in nm."""
import math
import numpy as np
from PIL import Image
import gold, molecule

N=512
q=np.fft.fftfreq(N).astype('f')
fy,fx=q[:,None],q[:257]
radius=gold.R
rng=np.random.default_rng()

class Column:
    def __init__(self):
        self.phase=0
        self.elapsed=self.dose=self.stability=0.
        self.pressure=1.
        self.camera=False

    def advance(self):
        if self.phase in (0,1,3,5,6):
            self.phase=5 if self.phase==6 else self.phase+1
            self.elapsed=0
            if self.phase==5:self.camera=False

    def step(self,dt,intensity):
        self.elapsed+=dt
        if self.phase==2:
            self.pressure=10**(-6*min(1,self.elapsed/5))
            if self.elapsed>=5:self.phase=3;self.elapsed=0
        if self.phase==4:
            self.stability=min(1,self.elapsed/3)
            if self.elapsed>=3:self.phase=5;self.elapsed=0
        if self.phase==6:self.dose+=dt*intensity/100

def project(sample,mag,x,y,tilt,turn):
    pitch=sample['span']/mag/N
    if sample['type']=='Au':
        raw=gold.brightfield(x,y,pitch)
    elif sample['type']=='XYZ':
        s=dict(sample['data'],tilt=tilt,turn=turn)
        raw=molecule.projection(s,pitch,[x,y])[24:536,224:736]
    else:
        im=sample['data']
        scale=pitch/sample['pixel']
        trans=(scale,0,im.width/2+x/sample['pixel']-256*scale,
               0,scale,im.height/2+y/sample['pixel']-256*scale)
        if scale>1.5:
            ratio=min(scale,max(im.size))
            thumb=im.resize(tuple(max(1,round(n/ratio)) for n in im.size),Image.Resampling.LANCZOS)
            trans=tuple(a*(thumb.width/im.width if i<3 else thumb.height/im.height) for i,a in enumerate(trans))
            im=thumb
        raw=np.asarray(im.transform((N,N),Image.Transform.AFFINE,trans,Image.Resampling.BILINEAR,fillcolor=230))
    return np.fft.rfft2(raw.astype('f'))

def optics(field,focus,ax,ay,fft,pitch=.39):
    # Approximate 120 kV weak-phase transfer plus finite angular spread.
    k2=fx*fx+fy*fy
    chi=np.pi*.00335*(focus*k2+ax*(fx*fx-fy*fy)+2*ay*fx*fy)/pitch**2
    sigma=math.hypot(.32,.0006*(abs(focus)+math.hypot(ax,ay))/pitch)
    transfer=(np.cos(chi)-.25*np.sin(chi))*np.exp(-2*np.pi**2*sigma**2*k2)
    im=np.fft.irfft2(field*transfer)
    if fft:
        mask=np.clip((180-radius)/15,0,1)
        power=np.log1p(abs(np.fft.fftshift(np.fft.fft2((im-np.average(im,weights=mask))*mask)))**2)
        power[radius<3]=0
        im=235*power/max(1,power.max())
    return Image.fromarray(im.clip(0,255).astype('uint8'))

def expose(im,light,diameter,ms,drift,fft):
    dx,dy=drift if not fft else (0,0)
    shifted=im.transform(im.size,Image.Transform.AFFINE,(1,0,dx,0,1,dy),Image.Resampling.BILINEAR)
    val=np.asarray(shifted,dtype='f')*(light/100)
    if not fft:val*=np.clip((diameter*2.56-radius)/7+.5,0,1)
    return rng.normal(val,np.sqrt(val*(24/ms)+2)).clip(0,255).astype('f')

def gold_sample():
    return dict(type='Au',name='Au / C   ·   Cu ızgara',span=40000000.)

