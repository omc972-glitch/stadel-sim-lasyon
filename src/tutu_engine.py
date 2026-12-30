"""STADEL tutu. Independent slab electron transport and EDS analysis."""
from pathlib import Path
from collections import Counter
import csv,io,json,sys,hashlib,zipfile,os,tempfile
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from specimen import ELEMENTS
ROOT=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
DATA=Path(os.environ['STADEL_MOTT_DIR']) if os.environ.get('STADEL_MOTT_DIR') else ROOT/'data'/'mott'
PROB=np.r_[np.arange(100)*.009,.9+np.arange(50)*.0016,.98+np.arange(50)*.0004]
# 200 piecewise-uniform inverse-CDF probability intervals with implicit left endpoint 0.
PROB=np.append(PROB,1.)

def interp_positive(x,x0,x1,y0,y1):
    """Power-law interpolation, linear only where a logarithm is undefined."""
    valid=(x0>0)&(y0>0)&(y1>0)&(x>0)
    result=y0+(y1-y0)*((x-x0)/(x1-x0))
    if valid.any():
        f=np.log(x[valid]/x0[valid])/np.log(x1[valid]/x0[valid])
        result[valid]=y0[valid]*np.exp(f*np.log(y1[valid]/y0[valid]))
    return result

def polar_angle(t,a,e,q):
    hi=np.clip(np.searchsorted(t[:,0],e),1,len(t)-1)
    b=np.clip(np.searchsorted(PROB,q,side='right'),1,200)
    def row(r):
        left=np.where(b==1,0.,a[r,b-2])
        return interp_positive(q,PROB[b-1],PROB[b],left,a[r,b-1].astype(float))
    deg=interp_positive(e,t[hi-1,0],t[hi,0],row(hi-1),row(hi))
    return np.deg2rad(np.clip(deg,0,180))

def table(el,folder=None):
    if el not in ELEMENTS:raise ValueError('Bilinmeyen element')
    folder=DATA if folder is None else Path(folder)
    name='R'+(el*2 if len(el)==1 else el).upper()
    tot_path=folder/(name+'.TOT')
    ang_path=folder/(name+'.R')
    if not (tot_path.is_file() and ang_path.is_file()):
        return None,None,dict(source='analytic-screened-rutherford')
    try:
        raw=[tot_path.read_bytes(),ang_path.read_bytes()]
    except OSError as e:raise ValueError(f'{el} için elastik saçılma tablosu okunamadı. Hesap yapılmadı.') from e
    if list(map(len,raw))!=[416,20800]:raise ValueError(el+' tablo boyutu geçersiz')
    t=np.frombuffer(raw[0],'<f8').reshape(26,2)
    a=np.frombuffer(raw[1],'<f4').reshape(26,200)
    if not (np.isfinite(t).all() and np.all(t>0) and np.all(np.diff(t[:,0])>0)
            and t[0,0]<=.05 and t[-1,0]>=30 and np.all((0<=a)&(a<=180))
            and np.all(a[:,0]==0) and np.all(a[:,-1]==180)):
        raise ValueError(el+' tablosu geçersiz')
    diff=np.diff(a)
    if diff.min() < -1:raise ValueError(el+' açı tablosu sıralı değil')
    # Rearrange only the in-memory inverse CDF, retaining all original samples.
    return t,np.sort(a,axis=1),dict(reversals=int((diff<0).sum()),sha256=hashlib.sha256(b''.join(raw)).hexdigest())

def measurement(frame,meta):
    if frame.dtype!=np.uint8 or frame.shape!=(512,512):raise ValueError('512 × 512 gri kamera kaydı gerekli.')
    if not isinstance(meta,dict) or meta.get('simulation') is not True or meta.get('unit') not in ('nm','nm⁻¹'):
        raise ValueError('STADEL ölçüm bilgisi eksik.')
    scale=meta.get('scale')
    if type(scale) not in (int,float) or not 0<scale<1e12:raise ValueError('Ölçek geçersiz')
    line=meta.get('line_px')
    if line is not None:
        line=np.array(line,float)
        if line.shape!=(4,) or not np.all((0<=line)&(line<=511)):raise ValueError('Ölçüm koordinatı geçersiz')
    if line is None or meta.get('annotation') in ('Ellipse','Rectangle'):line=[0,256,511,256]
    x,y,u,v=line
    length=np.hypot(u-x,v-y)
    f=np.linspace(0,1,max(2,int(np.ceil(length))+1))
    values=frame[np.rint(y+(v-y)*f).astype(int),np.rint(x+(u-x)*f).astype(int)]
    return np.column_stack((f*length*scale,values)),np.bincount(frame.ravel(),minlength=256)

def read_png(path):
    with Image.open(path) as im:
        if im.format!='PNG' or im.size!=(512,512) or im.mode!='L':raise ValueError('STADEL kamera PNG dosyası seçin.')
        m=json.loads(im.info.get('STADEL','null'))
        a=np.array(im)
    measurement(a,m)
    return a,m

def excitation(z):
    # Empirical mean ionization potential (keV).
    return .00976*z+.0588*z**(-.19)

def loss_rate(mix,e):
    beta2=1-(1+e/511.)**-2
    result=np.zeros_like(e,dtype=float)
    for _,_,z,w in mix:
        j=excitation(z)
        low=.00785*np.log(1.166*(e/j+.85))/e
        high=.0157*(np.log(297.91*beta2/(j*(1-beta2)))-beta2)/(511*beta2)
        result+=w*z*np.where(e>30,high,low)
    return result

def sigma_nm2(t,z,e):
    # Screened Rutherford cross section (nm^2); uses optional Mott table at <= 30 keV.
    e=np.asarray(e,dtype=float)
    out=np.empty_like(e,dtype=float)
    if t is None:
        alpha=.0034*z**(2/3)/e
        return 4*np.pi*5.21e-7*z*z*((e+511)/(e+1022))**2/(e*e*alpha*(1+alpha))
    low=e<=30
    out[low]=.01*np.exp(np.interp(np.log(e[low]),np.log(t[:,0]),np.log(t[:,1])))
    u=e[~low]
    alpha=.0034*z**(2/3)/u
    out[~low]=4*np.pi*5.21e-7*z*z*((u+511)/(u+1022))**2/(u*u*alpha*(1+alpha))
    return out

def collision_rates(mix,e):
    return np.array([602.214076*w*sigma_nm2(t,z,e) for t,a,z,w in mix])

def scatter_angle(t,a,z,e,q):
    e=np.asarray(e,dtype=float)
    q=np.asarray(q,dtype=float)
    if t is None:
        alpha=.0034*z**(2/3)/e
        return 2*np.arcsin(np.sqrt(np.clip(alpha*q/(1-q+alpha),0,1)))
    result=np.empty_like(e)
    low=e<=30
    if low.any():result[low]=polar_angle(t,a,e[low],q[low])
    alpha=.0034*z**(2/3)/e[~low]
    u=q[~low]
    result[~low]=2*np.arcsin(np.sqrt(np.clip(alpha*u/(1-u+alpha),0,1)))
    return result

def tem_summary(E,state,vec,en,aperture):
    angles=np.arccos(np.clip(vec[state==2,2],-1,1))*1000
    bf=int((angles<=aperture).sum())
    bins=np.r_[np.arange(0,100,1),np.arange(100,1571,10),np.pi*500]
    return dict(wavelength_pm=1239.841984/np.sqrt(E*(E+1021.9979)),
                aperture_mrad=aperture,bf=bf,outside_aperture=len(angles)-bf,
                mean_loss_keV=float(E-en[state==2].mean()) if len(angles) else None,
                bins_mrad=bins.tolist(),angular_counts=np.histogram(angles,bins)[0].tolist())

def flight(e,mix,limit,tau):
    # Approximate the hazard linearly over one bounded energy interval.
    # Solve integrated rate = optical depth using the stable quadratic root.
    start=loss_rate(mix,e)
    length=np.minimum(limit,.08*e/start)
    end=e-length*loss_rate(mix,e-.5*length*start)
    r0=collision_rates(mix,e).sum(0)
    r1=collision_rates(mix,end).sum(0)
    depth=.5*(r0+r1)*length
    event=tau<depth
    fraction=np.divide(tau,depth,out=np.ones_like(e),where=event)
    local=np.sqrt((1-fraction)*r0**2+fraction*r1**2)
    travel=np.where(event,2*tau/(r0+local),length)
    remaining=e-travel*loss_rate(mix,e-.5*travel*start)
    return travel,remaining,event

def run(layers,E,N,seed,cancel=None,maxsteps=1800,aperture=10.,detector=None):
    # Mass fractions derived from atom counts; microscopic cross sections in Å².
    if type(N)!=int or not 1<=N<=50000 or type(seed)!=int or not 0<=seed<2**32 or not 1<=E<=200 or not .1<=aperture<=1500:
        raise ValueError('1–200 keV ve 1–50000 elektron gerekli')
    if not 1<=len(layers)<=2:raise ValueError('Bir veya iki katman seçin')
    edges=[0.];models=[];audit={}
    for counts,rho,nm in layers:
        if not .01<=rho<=30 or not .1<=nm<=10000:raise ValueError('Yoğunluk veya kalınlık geçersiz')
        if not isinstance(counts,dict) or not counts or any(k not in ELEMENTS or type(v)!=int or not 1<=v<=250000 for k,v in counts.items()):
            raise ValueError('Atom sayıları geçersiz')
        mass=sum(ELEMENTS[k][1]*v for k,v in counts.items())
        mix=[]
        for el,count in sorted(counts.items()):
            t,a,audit[el]=table(el);Z=ELEMENTS[el][0]
            mix.append((t,a,Z,count*rho/mass))
        models.append(mix);edges.append(edges[-1]+nm)
    from tutu_eds import Score
    score=Score(layers,E,N,detector,seed)
    rng=np.random.default_rng(seed)
    pos=np.zeros((N,3));vec=np.zeros_like(pos);vec[:,2]=1.
    en=np.full(N,float(E));state=np.zeros(N,int);layer=np.zeros(N,int)
    tracks=[[(0.,0.,0.,float(E))] for _ in range(min(N,48))]
    deposited=np.zeros(len(layers))
    for _ in range(maxsteps):
        if cancel is not None and cancel.is_set():raise InterruptedError()
        if not np.any(state==0):break
        before=layer.copy()
        for k,mix in enumerate(models):
            ids=np.flatnonzero((state==0)&(before==k))
            if not len(ids):continue
            e=en[ids];v=vec[ids];mu=v[:,2]
            wall=np.where(mu>0,edges[k+1],edges[k])
            limit=np.divide(abs(wall-pos[ids,2]),abs(mu),out=np.full_like(e,np.inf),where=mu!=0)
            travel,en[ids],event=flight(e,mix,limit,rng.exponential(size=len(ids)))
            score.tally(k,e,en[ids],pos[ids,2]-edges[k],mu,travel)
            pos[ids]+=v*travel[:,None]
            stop=en[ids]<=.05
            state[ids[stop]]=3;en[ids[stop]]=0
            deposited[k]+=np.sum(e-en[ids])
            hit=~event&(travel==limit)&~stop
            cross=ids[hit]
            pos[cross,2]=wall[hit]
            layer[cross]+=np.where(mu[hit]>0,1,-1)
            state[cross[layer[cross]<0]]=1
            state[cross[layer[cross]>=len(models)]]=2
            for j in ids[ids<len(tracks)]:tracks[j].append((*pos[j],en[j]))
            scatter=event&~stop
            sid=ids[scatter]
            if not len(sid):continue
            cum=np.cumsum(collision_rates(mix,en[sid]),axis=0)
            pick=(cum<rng.random(len(sid))*cum[-1]).sum(0)
            theta=np.zeros(len(sid))
            for h,(t,a,z,w) in enumerate(mix):
                ix=np.flatnonzero(pick==h)
                if not len(ix):continue
                ee=en[sid[ix]]
                theta[ix]=scatter_angle(t,a,z,ee,rng.random(len(ix)))
            old=vec[sid];basis=np.zeros_like(old)
            basis[:,0]=1;basis[abs(old[:,0])>.9]=[0,1,0]
            p=np.cross(old,basis);p/=np.linalg.norm(p,axis=1)[:,None]
            az=rng.uniform(0,2*np.pi,(len(sid),1))
            vec[sid]=old*np.cos(theta[:,None])+np.sin(theta[:,None])*(p*np.cos(az)+np.cross(old,p)*np.sin(az))
    pending,back,through,stopped=map(int,np.bincount(state,minlength=4))
    balance=float(E*N-deposited.sum()-en.sum())
    if not np.isfinite(balance) or abs(balance)>1e-7*N:raise ArithmeticError('Enerji bilançosu geçersiz')
    info=dict(model='STADEL tutu • slab',interpolation='log-log/linear-at-zero',transport='midpoint-linear-hazard',cutoff_keV=.05,energy_keV=E,seed=seed,N=N,layer_inputs=layers,
              back=back,through=through,stopped=stopped,pending=pending,step_limit=maxsteps,
              deposited_keV=deposited.tolist(),remaining_keV=float(en.sum()),balance_keV=balance,tables=audit)
    info['tem']=tem_summary(E,state,vec,en,aperture)
    info['eds']=score.finish(ROOT/'data'/'atomic43.npz',cancel)
    return info,tracks,np.column_stack((state,pos,en,vec))

def archive(path,frame,meta,mc):
    # Atomic file replacement so interrupted exports cannot corrupt a good archive.
    if frame is not None:profile,hist=measurement(frame,meta)
    elif not mc:raise ValueError("Ölçüm veya hesap gerekli")
    def encode(data):return json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)
    def numbers(rows,header):
        buf=io.StringIO();np.savetxt(buf,rows,delimiter=',',header=header,comments='',fmt='%.12g')
        return buf.getvalue()
    tmp=tempfile.NamedTemporaryFile(dir=Path(path).parent,delete=False);tmp.close()
    try:
        with zipfile.ZipFile(tmp.name,'w',compression=zipfile.ZIP_DEFLATED) as z:
            if frame is not None:
                b=io.BytesIO();p=PngInfo();p.add_text('STADEL',encode(meta))
                Image.fromarray(frame).save(b,format='PNG',pnginfo=p)
                z.writestr('stadel.png',b.getvalue());z.writestr('measurement.json',encode(meta))
                z.writestr('profile.csv',numbers(profile,'distance_'+meta['unit']+',intensity'))
                z.writestr('histogram.csv',numbers(np.column_stack((np.arange(256),hist)),'intensity,pixels'))
            if mc:
                info,tracks,end=mc
                eds=info['eds']
                summary={k:v for k,v in eds.items() if k!='data'}
                events=eds['events']
                summary['events']={k:v for k,v in events.items() if k not in ('blocks','pulses')}
                z.writestr('transport.json',encode({**info,'eds':summary}))
                if events['enabled']:
                    from photon_events import FIELDS
                    with z.open('pulses.csv','w',force_zip64=True) as stream:
                        stream.write(b'time_s,id,energy_keV,status_0_count_1_pair_2_dead_3_range,measured_keV,channel\n')
                        for pulse in events['pulses']:
                            np.savetxt(stream,pulse,fmt=['%.17g','%.0f','%.10g','%.0f','%.12g','%.0f'],delimiter=',')
                    with z.open(zipfile.ZipInfo('photons.npy'),'w',force_zip64=True) as stream:
                        np.lib.format.write_array_header_1_0(stream,dict(descr=np.dtype(FIELDS).descr,
                            fortran_order=False,shape=(events['segments'],)))
                        for block in events['blocks']:stream.write(block.tobytes())
                    if events['blocks']:
                        preview=next(iter(events['blocks']))[:2000]
                        z.writestr('photon_preview.csv',numbers(np.column_stack([preview[k] for k in preview.dtype.names]),','.join(preview.dtype.names)))
                z.writestr('eds.csv',numbers(eds['data'],','.join(eds['columns'])))
                a=info['tem'];bins=a['bins_mrad']
                z.writestr('angles.csv',numbers(np.column_stack((bins[:-1],bins[1:],a['angular_counts'])),'lower_mrad,upper_mrad,transmitted'))
                z.writestr('electrons.csv',numbers(end,'status_0_pending_1_back_2_through_3_stopped,x_nm,y_nm,z_nm,energy_keV,ux,uy,uz'))
                z.writestr('paths.csv',numbers(np.vstack([np.column_stack((np.full(len(t),i),t)) for i,t in enumerate(tracks)]),'id,x_nm,y_nm,z_nm,energy_keV'))
        os.replace(tmp.name,path)
    finally:Path(tmp.name).unlink(missing_ok=True)

