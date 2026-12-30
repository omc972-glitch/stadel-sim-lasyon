"""Analytic ray intersections with oriented ellipsoids. Coordinates in nm."""
import numpy as np
from PIL import Image,ImageFilter
from functools import lru_cache

KINDS=('3B Küme','3B Pul','3B Çekirdek')
def rotation(x,y,z=0):
    a,b,c=np.radians([x,y,z])
    i,j,k=np.cos([a,b,c]);u,v,w=np.sin([a,b,c])
    return np.array([[j,0,v],[0,1,0],[-v,0,j]])@np.array([[1,0,0],[0,i,-u],[0,u,i]])@np.array([[k,-w,0],[w,k,0],[0,0,1]])

@lru_cache(32)
def cloud(kind,seed,r,count,texture):
    rng=np.random.default_rng(seed)
    parts=[]
    for j in range(count):
        center=np.array([np.sin(j*2.4)*4.7,np.cos(j*1.82)*2.3,np.sin(j*3.7)*2.6])*r
        for _ in range(6 if kind==KINDS[1] else (7 if kind==KINDS[2] else 29)):
            pos=center+r*rng.normal(size=3)*[1.32,1.02,1.05]
            size=r*rng.uniform(.27,.85)
            axes=size*np.array([1,.88,.78])*rng.uniform(.86,1.14,3)
            if kind==KINDS[1]:axes*= [3.4,2.25,.34]
            if kind==KINDS[2]:axes*=1.12
            rot=rotation(*rng.uniform(-85,85,3))
            def add(p,rad,phase):
                parts.append((p,rot@np.diag(rad**2)@rot.T,phase))
            add(pos,axes,0)
            if kind==KINDS[2]:add(pos,axes*.52,1)
            elif rng.random()<.23:add(pos,axes*.77,1)
            for _ in range(round(texture/20)):
                direction=rng.normal(size=3)
                add(pos+rot@(axes*direction/np.linalg.norm(direction)*.9),axes*rng.uniform(.15,.44),0)
    return parts

def project(s,pixel,offset,weights,shaded):
    if not shaded:
        from voxel import build
        grid,_=build(s,pixel,offset,70,12,'Otomatik')
        a,b,c=weights
        return np.array([.21*c,1.9*a,2.4*b],dtype='f')[grid].mean(axis=0)
    R=rotation(s.get('tilt',0),s.get('turn',0),s.get('spin',0))
    depth=np.full((560,960),-1e5,dtype='f')
    for p,C,phase in cloud(s['shape'],s['seed'],s['size'],s['count'],s['texture']):
        x,y,z=R@p
        Q=R@C@R.T
        rx,ry=np.sqrt([Q[0,0],Q[1,1]])
        x0=int(max(0,479+(x-rx-offset[0])/pixel));x1=int(min(960,482+(x+rx-offset[0])/pixel))
        y0=int(max(0,279+(y-ry-offset[1])/pixel));y1=int(min(560,282+(y+ry-offset[1])/pixel))
        if x1<=x0 or y1<=y0:continue
        dx=(np.arange(x0,x1,dtype='f')-480)*pixel+offset[0]-x
        dy=(np.arange(y0,y1,dtype='f')[:,None]-280)*pixel+offset[1]-y
        det=Q[0,0]*Q[1,1]-Q[0,1]**2
        a,b,c=Q[1,1]/det,-Q[0,1]/det,Q[0,0]/det
        u=a*dx+b*dy;v=b*dx+c*dy
        h=1-dx*u-dy*v
        variance=Q[2,2]-Q[2,0]*(a*Q[2,0]+b*Q[2,1])-Q[2,1]*(b*Q[2,0]+c*Q[2,1])
        chord=np.sqrt(np.maximum(0,h)*variance)
        sl=np.s_[y0:y1,x0:x1]
        front=z+Q[2,0]*u+Q[2,1]*v+chord
        np.maximum(depth[sl],front,out=depth[sl],where=h>0)
    mask=depth>-1e4
    total=np.zeros_like(depth)
    padded=np.pad(depth,32,mode='edge')
    def shift(n,axis):
        y,x=(32-n,32) if axis==0 else (32,32-n)
        return padded[y:y+560,x:x+960]
    for axis in (0,1):
        left=shift(1,axis);right=shift(-1,axis)
        grad=np.where(abs(right-left)<6*pixel,(right-left)/(2*pixel),0)
        if not axis:gy=grad
        else:gx=grad
    diffuse=np.clip((.57*gx+.55*gy+.61)/np.sqrt(1+gx*gx+gy*gy),0,1)
    for radius in (3,12,32):
        for axis in (0,1):
            for sign in (-1,1):
                other=shift(sign*radius,axis)
                total+=np.clip((other-depth)/(pixel*radius)-.4,0,1)/12
    lum=(49+164*diffuse+28*diffuse**9)*(1-.85*total)*np.clip(.87+depth/420,.52,1.1)
    return Image.fromarray(np.clip(np.where(mask,lum,24),0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(.55))

