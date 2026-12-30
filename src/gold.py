import numpy as np, math
from PIL import Image,ImageFilter
N=512
MAG=(150,400,1000,3000,6000,10000,20000,30000,40000,50000,60000,75000,80000,100000,120000,150000,200000,300000,500000,800000,1000000,1500000,2000000)
LATTICE=.408
YX=np.arange(N,dtype='f')-N/2
Y,X=YX[:,None],YX[None,:]
R=np.hypot(X,Y)
def support(x,y):
    return (abs((x+42000)%84000-42000)<34000)&(abs((y+42000)%84000-42000)<34000)

def sites(x,y,width):
    # Fixed, spatially indexed specimen. Revisit a position without resampling it.
    half=width/2+20
    i,j=np.meshgrid(np.arange(math.floor((x-half)/17),math.ceil((x+half)/17)+1),
                    np.arange(math.floor((y-half)/17),math.ceil((y+half)/17)+1))
    def rand(k):
        a=(i*73856093+j*19349663+k*83492791)&0xffffffff
        a=((a^(a>>16))*0x45d9f3b)&0xffffffff
        a=((a^(a>>16))*0x45d9f3b)&0xffffffff
        return (a^(a>>16))/4294967296.
    u=i*17+(rand(1)-.5)*16;v=j*17+(rand(2)-.5)*16
    origin=(i==0)&(j==0)
    u[origin]=v[origin]=0
    chance=.46+.19*np.cos(u/330)+.18*np.sin(v/170+u/450)
    keep=support(u,v)&((rand(3)<chance)|origin)&(abs(u-x)<=half)&(abs(v-y)<=half)
    return np.column_stack([a[keep] for a in (u,v,4.3+1.4*rand(4),np.pi*rand(5),rand(6))])

def selected(x,y,d):
    p=sites(x,y,d)
    return p[np.hypot(p[:,0]-x,p[:,1]-y)<=d/2]

def brightfield(x,y,pitch):
    xx=x+X*pitch;yy=y+Y*pitch
    film=support(xx,yy)
    val=198+4*np.cos(xx/330)+3*np.sin(yy/170+xx/450)
    def smooth(t):
        t=min(1,max(0,t))
        return t*t*(3-2*t)
    coarse=smooth((pitch-5)/7)
    raster=smooth((pitch-1)/.9)
    if coarse:
        val-=coarse*(14+6*np.cos(xx/330)+5*np.sin(yy/170+xx/450))
    if coarse<1:
        points=sites(x,y,N*pitch)
        if raster:
            # Integrate projected particle strength in float before sampling.
            pad=20;size=N+2*pad
            a=np.zeros((size,size),'f')
            u=(points[:,0]-x)/pitch+size/2
            v=(points[:,1]-y)/pitch+size/2
            i=np.floor(u).astype(int);j=np.floor(v).astype(int)
            mass=(99+45*points[:,4])*.78*np.pi*(points[:,2]/pitch)**2
            for dx in (0,1):
                for dy in (0,1):
                    ok=(i+dx>=0)&(j+dy>=0)&(i+dx<size)&(j+dy<size)
                    np.add.at(a,(j[ok]+dy,i[ok]+dx),(mass*(1-abs(u-i-dx))*(1-abs(v-j-dy)))[ok])
            k2=np.fft.fftfreq(size)[:,None]**2+np.fft.rfftfreq(size)**2
            blur=np.exp(-2*np.pi**2*((2.7/pitch)**2+.16)*k2)
            val-=raster*(1-coarse)*np.fft.irfft2(np.fft.rfft2(a)*blur,s=a.shape)[pad:-pad,pad:-pad]
        if raster<1:
            for u,v,r,theta,k in points:
                a=(u-x)/pitch+N/2;b=(v-y)/pitch+N/2
                w=r/pitch+2
                l=max(0,int(a-w));h=min(N,int(a+w)+1)
                t=max(0,int(b-w));z=min(N,int(b+w)+1)
                if l>=h or t>=z:continue
                dx=xx[:,l:h]-u;dy=yy[t:z]-v
                depth=np.sqrt(np.maximum(0,1-(dx*dx+dy*dy)/(r*r)))
                contrast=(99+45*k)*(1-np.exp(-2.6*depth))
                spacing=LATTICE/np.sqrt(3)
                if pitch<spacing/2:
                    contrast+=27*depth*np.cos((dx*np.cos(theta)+dy*np.sin(theta))*(2*np.pi/spacing))*(1-2*pitch/spacing)
                val[t:z,l:h]-=(1-raster)*contrast
    return np.where(film,val,3).clip(0,255).astype('f')


