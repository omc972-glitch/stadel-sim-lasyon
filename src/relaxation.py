"""Atomic relaxation after photoabsorption. Intermediate vacancies share one photon energy budget."""
import json,hashlib
import numpy as np
from specimen import ELEMENTS

class Relaxation:
    def __init__(self,layers,stats):
        from tutu_engine import ROOT
        file=ROOT/'data'/'relax43.npz'
        self.stats=stats
        stats['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
        self.rows={};self.factors=[]
        with np.load(file,allow_pickle=False) as db:
            self.grid=db['q']
            for counts,rho,nm in layers:
                f=np.zeros((2,len(self.grid)))
                for el,n in counts.items():
                    self.rows[el]=json.loads(str(db[el+'_decay']))
                    ff,sf=db[el]
                    f[0]+=n*ff**2
                    f[1]+=n*sf
                self.factors.append(f)

    def cascade(self,el,shell,idx,e,rng,child,energies):
        stats=self.stats;levels=self.rows[el]
        edge=levels[shell][0]
        remaining=np.minimum(e[idx],edge)
        stats['photoelectrons']=stats.get('photoelectrons',0)+len(idx)
        stats['photoelectron_keV']=stats.get('photoelectron_keV',0.)+float((e[idx]-remaining).sum())
        stack=[(shell,np.arange(len(idx)))]
        while stack:
            s,which=stack.pop()
            opts=levels[s][1]
            if not opts:continue
            cum=np.cumsum([option[0] for option in opts])
            pick=np.searchsorted(cum,rng.random(len(which))*max(1.,cum[-1]))
            for i in np.unique(pick):
                if i==len(opts):continue
                _,kind,en,daughters=opts[i]
                take=which[pick==i]
                take=take[remaining[take]>=en-1e-10]
                if not len(take):continue
                remaining[take]-=en
                stats[kind]=stats.get(kind,0)+len(take)
                stats[kind+'_keV']=stats.get(kind+'_keV',0.)+en*len(take)
                if kind=='radiative' and en>=.1:
                    child.append(idx[take]);energies.append(np.full(len(take),en))
                for dst in daughters:
                    if dst in levels and levels[dst][0]<levels[s][0]:stack.append((dst,take))
        stats['unresolved_keV']=stats.get('unresolved_keV',0.)+float(remaining.sum())

    def cosine(self,e,k,compton,rng):
        # Integrate over u=sin²(theta/2) to resolve the narrow forward lobe.
        u=np.linspace(0,1,385)**4
        center=.5*(u[:-1]+u[1:])
        cos=1-2*center
        result=np.empty_like(e)
        for z in np.unique(k):
            for mode in (0,1):
                ids=np.flatnonzero((k==z)&(compton==mode))
                for start in range(0,len(ids),512):
                    sel=ids[start:start+512]
                    energy=e[sel,None]
                    q=energy*np.sqrt(center)/12.39841984
                    factor=np.interp(q,self.grid,self.factors[z][mode])
                    ratio=1/(1+mode*energy*(1-cos)/511.)
                    kernel=ratio**2*(ratio+1/ratio-1+cos*cos)
                    cdf=np.cumsum(factor*kernel*np.diff(u),axis=1)
                    j=(cdf<rng.random((len(sel),1))*cdf[:,[-1]]).sum(1)
                    result[sel]=1-2*rng.uniform(u[j],u[j+1])
        return result
