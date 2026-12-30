"""Analog photon histories from the slab source. No statistical photon weights."""
import numpy as np
from tutu_eds import check,STEP,SLICES
from photon_store import Blocks,Electronics,space

# Each row ends at a collision or at a physical layer boundary.
CODES=['boundary','escaped','absorbed','Rayleigh','Compton','window','sensor_miss',
       'pulse','Si_escape','below_threshold','limit','timing_loss']
FIELDS=[('id','i8'),('parent','i8'),('time_s','f8'),('layer','i1'),('kind','i1'),
        ('event','i1'),('start_keV','f4'),('end_keV','f4')]
FIELDS+=[(k,'f4') for k in 'x0 y0 z0 x1 y1 z1'.split()]
BATCH=65536

def isotropic(n,rng):
    u=rng.uniform(-1,1,n)
    r=np.sqrt(1-u*u)
    a=rng.uniform(0,2*np.pi,n)
    return np.column_stack((r*np.cos(a),r*np.sin(a),u))

def deflect(v,e,compton,rng,cosine=None):
    # Rejection sampling of unpolarized Thomson / free-electron Klein-Nishina.
    left=np.arange(len(v)) if cosine is None else []
    if cosine is None:cosine=np.empty(len(v))
    while len(left):
        c=rng.uniform(-1,1,len(left))
        f=1/(1+(1-c)*e[left]*compton[left]/511.)
        take=rng.random(len(left))*2 < f*f*(f+1/f-1+c*c)
        cosine[left[take]]=c[take]
        left=left[~take]
    basis=np.zeros_like(v);basis[:,0]=1;basis[abs(v[:,0])>.9]=[0,1,0]
    p=np.cross(v,basis);p/=np.linalg.norm(p,axis=1)[:,None]
    a=rng.uniform(0,2*np.pi,(len(v),1))
    out=v*cosine[:,None]+(p*np.cos(a)+np.cross(v,p)*np.sin(a))*np.sqrt(1-cosine[:,None]**2)
    return out,e/(1+(1-cosine)*e*compton/511.)

def trace(score,prim,cont,tau,ray,compt,shells,window,sensor,escape_prob,cancel):
    d=score.det
    rng=np.random.default_rng(np.random.SeedSequence([score.seed,8721]))
    m=score.m
    source=np.stack((prim,cont)).ravel()
    mean=float(source.sum()*d['current_pA']*d['duration_s']/1.602176634e-7)
    space(mean*np.dtype(FIELDS).itemsize)
    n=int(rng.poisson(mean))
    dist=np.cumsum(source)
    edges=np.cumsum([0.]+[layer[2] for layer in score.layers])
    width=np.diff(edges)
    takeoff=np.deg2rad(d['takeoff_deg'])
    axis=np.array([np.cos(takeoff),0.,-np.sin(takeoff)])
    logs=Blocks(FIELDS);next_id=n;rows=0
    electronics=Electronics(d,m,np.random.default_rng([score.seed,9822]))
    summary=np.zeros(len(CODES),np.int64)
    start=0.
    stats={}
    from relaxation import Relaxation
    relax=Relaxation(score.layers,stats)
    for offset in range(0,n,BATCH):
        check(cancel)
        space(2*BATCH*np.dtype(FIELDS).itemsize)
        size=min(BATCH,n-offset)
        hits=[]
        # Conditional order statistic of the next batch maximum.
        last=start+(d['duration_s']-start)*rng.beta(size,n-offset-size+1)
        idx=np.searchsorted(dist,rng.random(size)*dist[-1],side='right')
        kind,slice_id,b=np.unravel_index(idx,(2,*prim.shape))
        k=slice_id//SLICES
        e=b*STEP
        t=rng.uniform(start,last,size);t[-1]=last;start=last
        ids=np.arange(offset,offset+size);parent=np.full(size,-1)
        v=isotropic(size,rng)
        pos=np.zeros_like(v)
        pos[:,2]=edges[k]+width[k]*(slice_id%SLICES+rng.random(size))/SLICES
        for step in range(128):
            if not len(ids):break
            check(cancel)
            j=k*SLICES
            b=np.minimum(m-1,np.rint(e/STEP).astype(int))
            cap=edges[k+(v[:,2]>0)]
            wall=np.abs(cap-pos[:,2])/np.maximum(1e-300,np.abs(v[:,2]))
            flight=rng.exponential(size=len(ids))*width[k]/(SLICES*tau[j,b])
            end=pos+np.minimum(wall,flight)[:,None]*v
            out=flight>=wall
            end[out,2]=cap[out]
            dest=k+np.sign(v[:,2]).astype(int)
            event=np.full(len(ids),2)
            event[out]=0
            event[out&((dest<0)|(dest>=len(width)))]=1
            detector=(event==1)&(dest<0)&((v*axis).sum(1)>1-d['solid_sr']/(2*np.pi))
            event[detector]=5
            passed=detector&(rng.random(len(ids))<window[b])
            event[passed]=6
            detected=passed&(rng.random(len(ids))<sensor[b])
            if d.get('tutu_200'):
                lost=detected&(rng.random(len(ids))<d['offset']/(1+d['offset']))
                event[lost]=11;detected&=~lost
            event[detected]=7
            event[detected&(rng.random(len(ids))<escape_prob[b])]=8
            r=rng.random(len(ids))
            event[~out&(r<ray[j,b])]=3
            event[~out&(r>=ray[j,b])&(r<ray[j,b]+compt[j,b])]=4
            post=e.copy()
            post[event==8]-=1.74
            if detected.any():
                hits.append(np.column_stack((t[detected],ids[detected],post[detected])))
            sc=(event==3)|(event==4)
            if sc.any():
                cosine=relax.cosine(e[sc],k[sc],event[sc]==4,rng)
                v[sc],post[sc]=deflect(v[sc],e[sc],event[sc]==4,rng,cosine)
                event[sc&(post<.1)]=9
            keep=(event==0)|(event==3)|(event==4)
            if step==127:event[keep]=10;keep[:]=False
            log=np.empty(len(ids),dtype=FIELDS)
            for name,value in zip(log.dtype.names,(ids,parent,t,k,kind,event,e,post,*pos.T,*end.T)):
                log[name]=value
            logs.append(log);rows+=len(log)
            summary+=np.bincount(event,minlength=len(CODES))
            # Select an absorbing shell using partial photoelectric coefficients.
            # Effective radiative branches include propagated vacancies.
            child=[];energies=[]
            for layer in range(len(width)):
                a=np.flatnonzero((event==2)&(k==layer))
                if not len(a):continue
                code=r[a]-ray[j[a],b[a]]-compt[j[a],b[a]]
                for group,prob,branch in shells:
                    if group.start!=layer*SLICES or not len(a):continue
                    code-=prob[b[a]]
                    choice=code<0
                    if not choice.any():continue
                    q=a[choice]
                    a=a[~choice];code=code[~choice]
                    element=score.lines[branch[0][2]]['element']
                    shell=score.lines[branch[0][2]]['vacancy']
                    relax.cascade(element,shell,q,e,rng,child,energies)
            k[event==0]=dest[event==0]
            if child:
                a=np.concatenate(child);count=len(a)
                parent=np.r_[parent[keep],ids[a]]
                ids=np.r_[ids[keep],np.arange(next_id,next_id+count)];next_id+=count
                pos=np.vstack((end[keep],end[a]))
                v=np.vstack((v[keep],isotropic(count,rng)))
                t=np.r_[t[keep],t[a]];k=np.r_[k[keep],k[a]]
                kind=np.r_[kind[keep],np.full(count,2)]
                e=np.r_[post[keep],np.concatenate(energies)]
            else:
                ids,parent,pos,v,t,k,kind,e=(arr[keep] for arr in (ids,parent,end,v,t,k,kind,post))
        electronics.process(hits)
        if cancel is not None and hasattr(cancel,'progress'):
            cancel.progress=(offset+size,n,rows)
    electronics.complete();electronics.flush()
    return dict(enabled=True,mean=mean,primary=n,children=next_id-n,segments=rows,
                outcomes=dict(zip(CODES,summary.tolist())),detected=int(electronics.hist.sum()),
                relaxation=stats,codes=CODES,kinds=['characteristic','continuum','fluorescence'],
                blocks=logs,pulses=electronics.out,hist=electronics.hist)
