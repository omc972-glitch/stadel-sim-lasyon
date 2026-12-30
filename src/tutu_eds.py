"""Offline, weighted TEM/SEM spectrum estimator. keV, nm, cm²/g.
The emitted photon estimates are scores on electron losses, not extra losses.
"""
import hashlib,json
import numpy as np
from specimen import ELEMENTS

STEP=.01
SLICES=4
DEFAULT=dict(takeoff_deg=35.,solid_sr=.1,current_pA=100.,duration_s=10.,
             silicon_um=450.,carbon_nm=30.,noise_eV=32.,dead_us=1.,pair_us=.1)
COLUMNS=['keV','characteristic','bremsstrahlung','fluorescence','scattered',
         'Si_escape','sum_peak','expected','sampled']

def check(cancel):
    if cancel is not None and cancel.is_set():raise InterruptedError()

def vacancy(e,b,n):
    # Lotz estimate, 4.5e-14 cm² eV² = 4.5e-6 nm² keV²
    return 4.5e-6*n*np.maximum(0,np.log(e/b))/(e*b)

def escape(tau):
    return -np.expm1(-tau)/np.maximum(tau,1.e-300)

def redistribute(source,x,d):
    # Gaussian response, accumulated only within five sigma per channel.
    out=np.zeros_like(source)
    from tutu_calibration import response
    center,sigma=response(x,d)
    sigma=sigma/STEP
    shift=(center-x)/STEP
    for first in range(0,len(x),256):
        sl=slice(first,first+256)
        j=np.arange(first,min(first+256,len(x)))
        r=int(np.ceil(5*sigma[sl].max()+np.abs(shift[sl]).max()))
        offset=np.arange(-r,r+1)
        weights=np.exp(-.5*((offset[None,:]-shift[sl,None])/sigma[sl,None])**2)
        weights/=weights.sum(axis=1,keepdims=True)
        idx=j[:,None]+offset
        keep=(idx>=0)&(idx<len(x))
        for row,target in zip(source,out):
            target+=np.bincount(idx[keep],(weights*row[sl,None])[keep],minlength=len(x))
    return out

def interaction(source,tau):
    # Isotropic, spatially uniform emission within each slice. Integrate both hemispheres.
    absorbed=np.zeros_like(source)
    for mu,wt in ((.112701665,5/18),(.5,8/18),(.887298335,5/18)):
        trans=np.exp(-tau/mu)
        leaving=escape(tau/mu)
        absorbed+=wt*source*(1-leaving)
        for indices in (range(len(tau)),reversed(range(len(tau)))):
            incoming=0.
            for j in indices:
                absorbed[j]+=.5*wt*incoming*(1-trans[j])
                incoming=incoming*trans[j]+leaving[j]*source[j]
    return absorbed

class Score:
    def __init__(self,layers,E,N,detector,seed):
        self.seed=seed
        self.layers,self.E,self.N=layers,E,N
        self.det={**DEFAULT,**(detector or {})}
        for key,(lo,hi) in zip(DEFAULT,[(1,90),(.0001,1),(.001,1e5),(.001,1e5),
                                        (1,5000),(0,5000),(1,200),(0,100),(0,10)]):
            if not lo<=self.det[key]<=hi:raise ValueError('EDS parametresi geçersiz: '+key)
        if self.det.get('oxide'):
            from tutu_oxide import reference,SAMPLES
            el=self.det['oxide']
            if (el not in SAMPLES or len(layers)!=1 or tuple(layers[0])!=(*SAMPLES[el],10000)
                    or E!=15 or self.det['current_pA']!=1000 or self.det.get('tutu_200')):
                raise ValueError('Tutu oksit profili için 15 kV, 1 nA ve eşleşen oksit seçimi gerekli.')
            rec=reference()['profiles'][el]
            self.det.update(DEFAULT,duration_s=self.det['duration_s'],current_pA=1000,
                            solid_sr=rec['effective_sr'],dead_us=rec['dead_us'],pair_us=0.,
                            reference_time=self.det['duration_s']==rec['real_s'])
        if self.det.get('tutu_200'):
            if E!=200:raise ValueError('Tutu-200F profili sadece 200 kV içindir.')
            self.det.update(dead_us=19.38402329630061,pair_us=0.,offset=.005171597232932737)
        self.m=int(np.floor(E/STEP+1e-8))+1
        self.path=np.zeros((len(layers)*SLICES,self.m))
        self.loss=np.zeros_like(self.path)
        self.weighted=np.zeros_like(self.path)
    def tally(self,k,e,end,z,mu,ds):
        # Four-point spatial quadrature over each flight. Preserve path and energy loss.
        mid=.5*(e+end)
        idx=np.minimum((mid/STEP).astype(int),self.m-1)
        length=self.layers[k][2]
        for p in (.125,.375,.625,.875):
            sl=np.clip(((z+p*ds*mu)*SLICES/length).astype(int),0,SLICES-1)+k*SLICES
            np.add.at(self.path,(sl,idx),ds*.25)
            np.add.at(self.loss,(sl,idx),(e-end)*.25)
            np.add.at(self.weighted,(sl,idx),ds*mid*.25)

    def finish(self,file,cancel):
        check(cancel)
        x=np.arange(self.m)*STEP
        energy=np.maximum(.1,x)
        count=len(self.path)
        prim=np.zeros_like(self.path)
        cont=np.zeros_like(prim)
        tau=np.zeros_like(prim)
        shells=[];lines=[];missing=[]
        ray=np.zeros_like(prim);compt=np.zeros_like(prim)
        with np.load(file,allow_pickle=False) as db:
            def values(table):
                return np.array([np.interp(energy,table[0],row) for row in table[1:]])
            si=values(db['Si'])
            carbon=values(db['C'])
            for k,(counts,rho,nm) in enumerate(self.layers):
                check(cancel)
                group=slice(k*SLICES,(k+1)*SLICES)
                mass=sum(ELEMENTS[el][1]*n for el,n in counts.items())
                zeff=0.
                photo_sum=np.zeros_like(x)
                total=np.zeros_like(x)
                rayleigh=np.zeros_like(x);incoherent=np.zeros_like(x)
                local=[]
                for el,n in sorted(counts.items()):
                    z,atomic=ELEMENTS[el]
                    w=n*atomic/mass
                    zeff+=w*z
                    photo,r,c,*parts=values(db[el])
                    total+=w*(photo+r+c)
                    photo_sum+=w*photo
                    rayleigh+=w*r
                    incoherent+=w*c
                    entries=json.loads(str(db[el+'_shells']))
                    if not entries:missing.append(el)
                    for (name,b,occ,ll,i),part in zip(entries,parts):
                        if b>=self.E:continue
                        branch=[]
                        for label,ph,rate in ll:
                            line_id=len(lines)
                            lines.append(dict(element=el,shell=label[:1 if label[0]=="K" else 2],vacancy=name,transition=label,
                                              layer=k+1,keV=ph,edge_keV=b,
                                              primary=0.,fluorescence=0.))
                            branch.append((ph/STEP,rate,line_id))
                        partial=np.where(x>b,w*photo*part,0.)
                        local.append((b,occ,branch,partial,602.214076*rho*n/mass))
                tau[group]=total*rho*nm*1.e-7/SLICES
                ray[group]=rayleigh/total
                compt[group]=incoherent/total
                norm=np.maximum(photo_sum,sum((item[3] for item in local),np.zeros_like(x)))
                denom=total*np.maximum(1.,norm/np.maximum(photo_sum,1.e-300))
                for b,occ,branch,partial,density in local:
                    shells.append((group,partial/denom,branch))
                    for j in range(group.start,group.stop):
                        keep=self.path[j]>0
                        length=self.path[j,keep]
                        mid=self.weighted[j,keep]/length
                        vacancies=(length*vacancy(mid,b,occ)).sum()*density/self.N
                        emit(prim[j],branch,vacancies,lines,'primary')
                # Kramers-type soft continuum integrated over the local loss history.
                for j in range(group.start,group.stop):
                    tail=np.cumsum(self.loss[j,::-1])[::-1]-self.loss[j]
                    cont[j,10:]=1.2e-6*zeff*tail[10:]*STEP/x[10:]/self.N
        check(cancel)
        source=prim+cont
        secondary=np.zeros_like(prim)
        scatter=np.zeros_like(prim)
        residual=0.
        # Isotropic re-emission and angular quadrature for Compton recoil.
        for generation in range(6):
            check(cancel)
            absorbed=interaction(source,tau)
            fl=np.zeros_like(source)
            for group,ratio,branch in shells:
                for j in range(group.start,group.stop):
                    emit(fl[j],branch,(absorbed[j]*ratio).sum(),lines,'fluorescence')
            sc=absorbed*ray
            for cosine,weight in ((-.77459667,1/3),(0.,1/3),(.77459667,1/3)):
                bins=np.rint(x/(1+x*(1-cosine)/511)/STEP).astype(int)
                for j in range(count):
                    sc[j]+=weight*np.bincount(bins,absorbed[j]*compt[j],minlength=len(x))
            sc[:,:10]=0.
            scatter+=sc;secondary+=fl
            source=sc+fl
            residual=float(source.sum())
            if residual<1e-10*max(float(prim.sum()+cont.sum()),1e-24):break
        d=self.det
        optical=tau/np.sin(np.deg2rad(d['takeoff_deg']))
        visible=np.exp(-(np.cumsum(optical,axis=0)-optical))*escape(optical)
        arriving=np.array([(v*visible).sum(0) for v in (prim,cont,secondary,scatter)])
        window=np.exp(-2.26*carbon[:3].sum(0)*d['carbon_nm']*1e-7)
        attenuation=si[:3].sum(0)
        sensor=-np.expm1(-2.33*attenuation*d['silicon_um']*1e-4)*si[0]/attenuation
        emitted=arriving*window*sensor*(d['solid_sr']/(4*np.pi))
        # Approximate Si K escape for isotropic K-alpha radiation near the entrance.
        mu_k=np.interp(1.74,x,attenuation)
        probability=np.where(x>1.839,.5*.05*si[3]*attenuation/(attenuation+2*mu_k),0.)
        esc=np.zeros_like(x)
        if len(x)>174:esc[:-174]=(emitted.sum(0)*probability)[174:]
        raw=np.vstack((emitted*(1-probability),esc))
        check(cancel)
        cps=raw.sum()*d['current_pA']/1.602176634e-7
        # Non-paralyzable electronics, one extra unresolved pulse at most.
        pairs=-np.expm1(-cps*d['pair_us']*1e-6)
        single=raw.sum(0)
        pile=np.zeros_like(single)
        if single.sum()>0 and pairs>0:
            size=2*len(x)
            pile=np.maximum(0,np.fft.irfft(np.fft.rfft(single,n=size)**2,n=size)[:len(x)])*pairs/single.sum()
        raw=np.vstack((raw*(1-pairs),pile))
        live_fraction=1/(1+d.get("offset",0.)+pairs+cps*d['dead_us']*1e-6)
        counts=redistribute(raw,x,d)*(d['current_pA']*d['duration_s']*live_fraction/1.602176634e-7)
        expected=counts.sum(0)
        sampled=np.random.default_rng(self.seed).poisson(expected)
        data=np.column_stack((x,counts.T,expected,sampled))
        events=dict(enabled=False,reason='off')
        if d.get('photons'):
            from photon_events import trace
            self.lines=lines
            events=trace(self,prim,cont,tau,ray,compt,shells,window,sensor,probability,cancel)
            if events['enabled']:data=np.column_stack((data,events.pop('hist')))
        from tutu_calibration import zeta_net
        return dict(zeta=zeta_net(self.layers,self.E,d),events=events,raw_rate_cps=float(cps),model='weighted slab EDS / Lotz / xraylib 4.3.0',detector=d,
                    database_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    pair_probability=float(pairs),live_fraction=float(live_fraction),expected=float(expected.sum()),sampled=int(sampled.sum()),
                    channels=len(x),step_keV=STEP,columns=COLUMNS+(['tracked'] if events["enabled"] else []),data=data,
                    iterations=generation+1,last_generation_per_electron=residual,
                    lines_per_electron=lines,no_tabulated_lines=sorted(set(missing)))

def emit(out,branch,amount,lines,field):
    if not amount:return
    for pos,rate,i in branch:
        n=float(amount*rate)
        a=min(int(pos),len(out)-1);b=min(a+1,len(out)-1)
        fraction=min(1.,pos-a)
        out[a]+=n*(1-fraction);out[b]+=n*fraction
        lines[i][field]+=n
