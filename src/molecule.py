"""Local molecular coordinate import. Source xyz in angstroms, stored in nm."""
from pathlib import Path
import math,gzip,shutil,subprocess,re,os
import numpy as np
import volume
from specimen import default,ELEMENTS,check

KIND='Molekül'
NATIVE='pdb ent sdf sd mol mol2 xyz'.split()
EXTRA='pdbqt pqr cif mmcif mcif cml cdxml cdx mrv smi smiles can inchi exyz txyz unixyz gro hin mmd mmod mdl ml2 sy2 mop mopout mopcrt gzmat g03 g09 g98 gam gamout fch fchk molden car arc bgf cube cub xsf axsf poscar contcar vasp pos orca gamin dmol alc c3d1 c3d2 ins res pcjson cdjson'.split()
FORMATS=NATIVE+EXTRA

def symbol(s):
    el=s.strip().capitalize()
    if el in ('D','T'):el='H'
    if el not in ELEMENTS:raise ValueError('Bilinmeyen veya desteklenmeyen atom: '+el[:18])
    return el

def xyz(lines):
    n=int(lines[0])
    if not 1<=n<=250000 or len(lines)<n+2:raise ValueError('XYZ atom sayısı')
    atoms=[]
    for line in lines[2:n+2]:
        el,x,y,z,*_=line.split()
        if el.isdigit() and 1<=int(el)<=92:el=list(ELEMENTS)[int(el)-1]
        atoms.append([symbol(el),float(x),float(y),float(z)])
    return atoms

def babel(data,fmt,layout=False):
    exe=shutil.which('obabel')
    if not exe or not Path(exe).is_file():raise ValueError('Bu biçim için PATH üzerinde Open Babel (obabel) kurulumu gerekli.')
    fmt={'poscar':'POSCAR','contcar':'CONTCAR','vasp':'VASP'}.get(fmt,fmt)
    args=[exe,'-i'+fmt,'-oxyz','-f','1','-l','1']
    if layout:args+=['-h','--gen2d']
    proc=subprocess.run(args,input=data,capture_output=True,timeout=40,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=str(Path(exe).parent))
    if proc.returncode or not proc.stdout.strip():raise ValueError('Open Babel bu dosyadan atom koordinatları çıkaramadı.')
    return xyz(proc.stdout.decode('utf8','replace').splitlines())

def records(path):
    p=Path(path)
    compressed=p.suffix.lower()=='.gz'
    name=Path(p.stem) if compressed else p
    fmt=(name.suffix[1:] or name.name).lower()
    if fmt not in FORMATS:raise ValueError('Desteklenmeyen biçim. XYZ, PDB veya SDF olarak dışa aktarabilirsiniz.')
    with (gzip.open(p,'rb') if compressed else p.open('rb')) as f:
        data=f.read(64*1024**2+1)
    if len(data)>64*1024**2:raise ValueError('Dosya 64 MiB sınırını geçiyor.')
    if fmt in ('sdf','sd'):parts=[a for a in re.split(rb'(?m)^\$\$\$\$[ \t]*\r?\n?',data) if a.strip()]
    elif fmt=='mol2':parts=[b'@<TRIPOS>MOLECULE'+a for a in data.split(b'@<TRIPOS>MOLECULE')[1:]]
    elif fmt in ('pdb','ent'):parts=[a for a in data.split(b'ENDMDL') if b'ATOM  ' in a or b'HETATM' in a]
    elif fmt in ('smi','smiles','can','inchi'):parts=[a for a in data.splitlines() if a.strip() and not a.startswith(b'#')]
    elif fmt=='xyz':
        import io
        stream=io.BytesIO(data.removeprefix(b'\xef\xbb\xbf'))
        parts=[]
        while True:
            start=stream.tell()
            line=stream.readline()
            if not line:break
            if not line.strip():continue
            n=int(line)
            if not 1<=n<=250000 or not stream.readline():raise ValueError('XYZ atom sayısı veya başlık hatalı')
            for _ in range(n):
                if not stream.readline().strip():raise ValueError(f'XYZ kare {len(parts)+1} eksik')
            parts.append(stream.getvalue()[start:stream.tell()])
    else:parts=[data]
    if not parts:raise ValueError('Yapı kaydı bulunamadı.')
    return fmt,parts

def read_atoms(fmt,data):
    lines=data.decode('utf-8-sig','replace').splitlines()
    atoms=[]
    if not lines:raise ValueError('Boş yapı dosyası')
    if fmt=='xyz':atoms=xyz(lines)
    elif fmt in ('pdb','ent'):
        for line in lines:
            if not line.startswith(('ATOM  ','HETATM')):continue
            if line[16:17] not in (' ','A','1'):continue
            name=line[12:16]
            el=line[76:78].strip()
            if not el:
                letters=re.sub('[^A-Za-z]','',name)
                el=letters[:1] if name[:1].isspace() or name[:1].isdigit() else letters[:2]
                if el.capitalize() not in ELEMENTS:el=letters[:1]
            atoms.append([symbol(el),*(float(line[i:i+8]) for i in (30,38,46))])
    elif fmt in ('sdf','sd','mol'):
        idx=next((i for i,l in enumerate(lines) if 'V2000' in l or 'V3000' in l),3)
        if 'V3000' in lines[idx]:
            active=False
            for line in lines:
                if 'END ATOM' in line:break
                if active:
                    _,_,_,el,x,y,z,*_=line.split()
                    atoms.append([symbol(el),float(x),float(y),float(z)])
                if 'BEGIN ATOM' in line:active=True
        else:
            n=int(lines[idx][:3])
            if not 1<=n<=len(lines)-idx-1:raise ValueError('MOL atom sayısı')
            for line in lines[idx+1:idx+1+n]:
                x,y,z,el,*_=line.split()
                atoms.append([symbol(el),float(x),float(y),float(z)])
    elif fmt=='mol2':
        active=False
        for line in lines:
            if line.startswith('@<TRIPOS>'):
                active=line.strip()=='@<TRIPOS>ATOM'
            elif active and line.strip() and not line.startswith('#'):
                _,_,x,y,z,typ,*_=line.split()
                atoms.append([symbol(typ.split('.')[0]),float(x),float(y),float(z)])
    elif fmt in EXTRA:atoms=babel(data,fmt,fmt in ('smi','smiles','can','inchi'))
    if not 1<=len(atoms)<=250000:raise ValueError('1–250000 atom içeren yapı gerekli.')
    coords=np.array([a[1:] for a in atoms])
    if not np.isfinite(coords).all() or np.max(abs(coords))>1e7:raise ValueError('Geçersiz atom koordinatı')
    if len(atoms)>1 and not np.ptp(coords,axis=0).any():raise ValueError('Tüm koordinatlar aynı. Konum bilgili XYZ veya MOL yükleyin.')
    return atoms

def sample(atoms,name,rho=1.0):
    from collections import Counter
    counts=Counter(a[0] for a in atoms)
    masses={e:n*ELEMENTS[e][1] for e,n in counts.items()}
    text=' '.join(f'{e}:{100*m/sum(masses.values()):.10g}' for e,m in masses.items())
    xyz=np.array([a[1:] for a in atoms],float)/10
    xyz-=(xyz.max(0)+xyz.min(0))/2
    s=default()
    order=sorted(counts,key=lambda e:((0 if e=='C' else 1 if e=='H' else 2) if 'C' in counts else 0,e))
    s.update(shape=KIND,source=name,atoms=[a[0] for a in atoms],xyz=xyz.tolist(),
        tilt=0,turn=0,surface=False,formula=''.join(e+(str(n) if n>1 else '') for e in order for n in [counts[e]]))
    s['phases'][0]=['A',text,rho]
    return check(s)

def extent(s):
    return float(2*np.linalg.norm(np.asarray(s['xyz']),axis=1).max()+.44)

def pitch(s,mag):
    return extent(s)/470*60000/mag if s.get('shape')==KIND else 25000/mag

def points(s,pixel,offset,angle=0):
    xyz=np.asarray(s['xyz'])@volume.rotation(s['tilt'],s['turn'],angle).T
    xyz[:,:2]=(xyz[:,:2]-offset)/pixel+[480,280]
    z=np.array([ELEMENTS[e][0] for e in s['atoms']])
    return xyz,z

def projection(s,pixel,offset,surface=False):
    from PIL import Image,ImageDraw
    xyz,z=points(s,pixel,offset)
    if surface:
        im=Image.new('L',(960,560),18)
        d=ImageDraw.Draw(im)
        for j in xyz[:,2].argsort():
            x,y,_=xyz[j];r=max(1,min(.18,.046+.022*np.cbrt(z[j]))/pixel)
            if x<-r or x>960+r or y<-r or y>560+r:continue
            for k in range(10 if r>=5 else 1):
                q=r*(1-.09*k);u=x-r*.025*k;v=y-r*.025*k
                d.ellipse((u-q,v-q,u+q,v+q),fill=int(min(255,68+16*np.sqrt(z[j])+13*k)))
        return im
    return 230-208*(-np.expm1(-scattering(xyz[:,0]-480,xyz[:,1]-280,z,pixel,960,560)/12))

def scattering(x,y,z,pixel,width,height):
    # Bound FFT size by sampling broad Gaussians on a coarser lattice.
    sigma=math.hypot(.65,.042/pixel)
    step=max(1,math.ceil(sigma/12))
    sd=sigma/step
    pad=math.ceil(6*sd)+3
    h,w=[math.ceil(n/step)+2*pad+2 for n in (height,width)]
    u=(x+width//2)/step+pad;v=(y+height//2)/step+pad
    ok=(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
    a=np.zeros((h,w),'f')
    u=u[ok];v=v[ok];i=u.astype(int);j=v.astype(int)
    for dx in (0,1):
        for dy in (0,1):
            np.add.at(a,(j+dy,i+dx),z[ok]**1.3*(1-abs(u-i-dx))*(1-abs(v-j-dy)))
    def kernel(n):
        d=np.arange(n)
        return np.fft.fft(np.exp(-.5*(np.minimum(d,n-d)/sd)**2)).real.astype('f')
    b=np.fft.irfft2(np.fft.rfft2(a)*kernel(h)[:,None]*kernel(w)[:w//2+1],s=a.shape)
    b=np.maximum(b,0)
    if step==1:return b[pad:pad+height,pad:pad+width]
    def axis(n):
        t=np.arange(n)/step+pad
        return t.astype(int),t%1
    i,f=axis(width);j,g=axis(height)
    row=b[:,i]*(1-f)+b[:,i+1]*f
    return row[j]*(1-g[:,None])+row[j+1]*g[:,None]

def grid(s,pixel,offset,n,angle):
    xyz,z=points(s,pixel,offset,angle)
    dz=extent(s)/n
    out=np.zeros((n,560,960),np.uint8)
    for (u,v,h),num in zip(xyz,z):
        r=min(.21,.085+.035*np.cbrt(num))
        w=max(.8,r/pixel)
        l=max(0,int(np.ceil(u-w)));right=min(960,int(u+w)+1)
        top=max(0,int(np.ceil(v-w)));b=min(560,int(v+w)+1)
        if l>=right or top>=b:continue
        d=(np.arange(l,right)-u)**2+(np.arange(top,b)[:,None]-v)**2
        center=(n-1)/2-h/dz
        for i in range(max(0,int(center-r/dz)),min(n,int(center+r/dz)+2)):
            depth=max(0,abs(i-center)-.5)*dz
            if depth<r:out[i,top:b,l:right][d<=w*w*(1-(depth/r)**2)]=1
    return out
