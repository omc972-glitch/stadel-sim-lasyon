"""Parametric virtual sections. Coordinates in nm. Display model only."""
import volume
import numpy as np

ELEMENTS={'H': (1, 1.008), 'He': (2, 4.0), 'Li': (3, 6.94), 'Be': (4, 9.01), 'B': (5, 10.81), 'C': (6, 12.01), 'N': (7, 14.01), 'O': (8, 16), 'F': (9, 19.0), 'Ne': (10, 20.18), 'Na': (11, 23.0), 'Mg': (12, 24.32), 'Al': (13, 26.982), 'Si': (14, 28.085), 'P': (15, 31), 'S': (16, 32), 'Cl': (17, 35.46), 'Ar': (18, 39.94), 'K': (19, 39.1), 'Ca': (20, 40), 'Sc': (21, 44.96), 'Ti': (22, 47.9), 'V': (23, 50.94), 'Cr': (24, 52.0), 'Mn': (25, 54.94), 'Fe': (26, 55.85), 'Co': (27, 58.93), 'Ni': (28, 58.69), 'Cu': (29, 63.54), 'Zn': (30, 65.38), 'Ga': (31, 69.72), 'Ge': (32, 72.59), 'As': (33, 74.92), 'Se': (34, 78.96), 'Br': (35, 79.92), 'Kr': (36, 83.8), 'Rb': (37, 85.48), 'Sr': (38, 87.62), 'Y': (39, 88.9), 'Zr': (40, 91.22), 'Nb': (41, 92.91), 'Mo': (42, 95.95), 'Tc': (43, 99.0), 'Ru': (44, 101.07), 'Rh': (45, 102.91), 'Pd': (46, 106.4), 'Ag': (47, 107.88), 'Cd': (48, 112.41), 'In': (49, 114.82), 'Sn': (50, 118.69), 'Sb': (51, 121.76), 'Te': (52, 127.6), 'I': (53, 126.91), 'Xe': (54, 131.3), 'Cs': (55, 132.91), 'Ba': (56, 137.36), 'La': (57, 138.92), 'Ce': (58, 140.13), 'Pr': (59, 140.92), 'Nd': (60, 144.27), 'Pm': (61, 147.0), 'Sm': (62, 150.35), 'Eu': (63, 152.0), 'Gd': (64, 157.26), 'Tb': (65, 158.93), 'Dy': (66, 162.51), 'Ho': (67, 164.94), 'Er': (68, 167.27), 'Tm': (69, 167.27), 'Yb': (70, 173.04), 'Lu': (71, 174.99), 'Hf': (72, 178.5), 'Ta': (73, 180.95), 'W': (74, 183.92), 'Re': (75, 186.2), 'Os': (76, 190.2), 'Ir': (77, 192.2), 'Pt': (78, 195.09), 'Au': (79, 196.97), 'Hg': (80, 200.61), 'Tl': (81, 204.39), 'Pb': (82, 207.21), 'Bi': (83, 209.0), 'Po': (84, 209.0), 'At': (85, 210.0), 'Rn': (86, 222.0), 'Fr': (87, 223.0), 'Ra': (88, 226.02), 'Ac': (89, 227.0), 'Th': (90, 232.0), 'Pa': (91, 231.04), 'U': (92, 238.07)}
SHAPES=list(volume.KINDS)+['Miyelin','Parçacık','Gözenek','Lif','Taneler','Hücre','Düz katman','Mikroçip']
FIELDS={'count':('Katman / 3B grup sayısı',1,40),'pitch':('Katman aralığı (nm)',1,80),
        'bend':('Kıvrım (%)',0,100),'size':('Yarıçap (nm)',3,150),
        'texture':('Doku (%)',0,100),'seed':('Desen numarası',0,9999)}
def default():
    return dict(shape='Miyelin',count=11,pitch=4,bend=60,size=14,texture=40,seed=12,
        phases=[['Zar A','C:75 H:12 O:13',1.1],['Zar B','C:53 H:7 O:23 N:17',1.35],['Ortam','H:11 O:89',1.0]])

def factor(phase):
    name,text,rho=phase
    if not isinstance(name,str) or not name.strip() or len(name)>32 or type(rho) not in (int,float) or not .01<=rho<=30:
        raise ValueError('Ad ve yoğunluğu kontrol edin (0,01–30).')
    total=weight=0
    seen=set()
    for item in text.split():
        el,amount=item.split(':')
        amount=float(amount.replace(',','.'))
        if el in seen or el not in ELEMENTS or not 0<amount<=100:raise ValueError('Element ve oranları kontrol edin.')
        seen.add(el)
        z,m=ELEMENTS[el]
        total+=amount
        weight+=amount/100*(z/6)**1.35*12/m
    if abs(total-100)>.001:raise ValueError('Her satırın kütle yüzdeleri 100 olmalı.')
    return rho*weight

IMAGE='Görüntü'
def check(s):
    if s['shape']=='Molekül':
        atoms=s['atoms']
        if not isinstance(s.get('source'),str) or not isinstance(s.get('formula'),str):raise ValueError('Molekül bilgisi')
        xyz=np.asarray(s['xyz'],float)
        if (not 1<=len(atoms)<=250000 or xyz.shape!=(len(atoms),3) or not np.isfinite(xyz).all()
            or np.max(abs(xyz))>2e6 or not all(el in ELEMENTS for el in atoms)):
            raise ValueError('Molekül verisi')
        s.setdefault('tilt',0);s.setdefault('turn',0)
    elif s['shape']==IMAGE:
        if type(s['nm_px']) not in (int,float) or not .001<=s['nm_px']<=100000 or len(s['pixels'])!=960*560*2:raise ValueError('Görüntü ölçeği')
        if len(bytes.fromhex(s['pixels']))!=960*560:raise ValueError('Görüntü')
    elif s['shape'] not in SHAPES:raise ValueError('Numune')
    if len(s['phases'])!=3:raise ValueError('Numune')
    for k,(title,lo,hi) in FIELDS.items():
        if type(s[k])!=int or not lo<=s[k]<=hi:raise ValueError(title)
    for key in ('tilt','turn'):
        if type(s.get(key,0))!=int or abs(s.get(key,0))>180:raise ValueError(key)
    if type(s.get('surface',False))!=bool:raise ValueError('surface')
    for p in s['phases']:factor(p)
    return s

def heights(x,y,s):
    data=np.frombuffer(bytes.fromhex(s['pixels']),np.uint8).reshape(560,960)
    i=np.rint(x/s['nm_px']+480).astype(int)
    j=np.rint(y/s['nm_px']+280).astype(int)
    return np.where((i>=0)&(i<960)&(j>=0)&(j<560),data[j.clip(0,559),i.clip(0,959)],0)/255.

def section(x,y,s,pixel):
    if s['shape']=='Molekül':
        atoms=s['atoms']
        if not isinstance(s.get('source'),str) or not isinstance(s.get('formula'),str):raise ValueError('Molekül bilgisi')
        xyz=np.asarray(s['xyz'],float)
        if (not 1<=len(atoms)<=250000 or xyz.shape!=(len(atoms),3) or not np.isfinite(xyz).all()
            or np.max(abs(xyz))>2e6 or not all(el in ELEMENTS for el in atoms)):
            raise ValueError('Molekül verisi')
        s.setdefault('tilt',0);s.setdefault('turn',0)
        import volume,math
        pos=xyz@volume.rotation(s['tilt'],s['turn'],0).T
        x,y=np.broadcast_arrays(x,y)
        out=np.zeros(x.shape)
        width=math.hypot(.042,.65*pixel)
        for (a,b,_),el in zip(pos,atoms):
            out+=ELEMENTS[el][0]**1.3*np.exp(-.5*((x-a)**2+(y-b)**2)/width**2)
        return -np.expm1(-out/12)*factor(s['phases'][0])
    elif s['shape']==IMAGE:return heights(x,y,s)*factor(s['phases'][0])
    a,b,c=map(factor,s['phases'])
    p,n,r=s['pitch'],s['count'],s['size']
    scale=s['texture']/100
    gen=np.random.default_rng(s['seed'])
    tile=gen.standard_normal((512,512),dtype='f')
    def noise(step):
        u=x/step;v=y/step
        i=np.floor(u).astype('i');j=np.floor(v).astype('i')
        u-=i;v-=j
        def row(k):
            return tile[k%512,i%512]*(1-u)+tile[k%512,(i+1)%512]*u
        return row(j)*(1-v)+row(j+1)*v
    tex=noise(3.8)+.65*noise(1.4)+.5*noise(.65)
    warp=noise(16)
    u=x+scale*warp*1.8
    v=y-s['bend']*(.16*np.sin(x/48)+.08*np.sin(x/24)) +scale*(.8*noise(10)+.2*tex)
    kind=s['shape']
    base=.28*c
    if kind in ('Miyelin','Düz katman','Lif'):
        if kind=='Miyelin':
            # Curved fold with a rounded end and an outer wrap
            widening=(.5+.5*np.tanh((u-30)/35))*r*.95
            d=np.hypot(np.minimum(u+107,0),v)-r-widening+5*np.sin(u/42)+scale*warp
            outer=np.abs(v)-r-n*p-10-widening-3*np.sin(u/50)
            d=np.where(outer>0,outer,d)
        elif kind=='Lif':
            d=np.abs((v+1.5*r)%(3*r)-1.5*r)/r
            return np.maximum(.01,base+np.where(d<1,a*.48+b*.33*np.cos(d*7),0)+scale*.1*tex)
        else:d=v+n*p/2
        wave=np.cos(d*(2*np.pi/p))*np.clip((p/pixel-2)/2,0,1)
        mask=np.clip(np.minimum(d,n*p-d)/max(.35,pixel)+.5,0,1)
        field=base+mask*(a*.32+b*.58+wave*(b*.46-a*.08)*np.clip(.82+scale*warp,.18,1.12))
        field+=scale*(.14*warp+.12*np.abs(tex))
    else:
        period=r*2.7
        i=np.floor(u/period).astype('i');j=np.floor(v/period).astype('i')
        nearest=second=np.full_like(x,100000.)
        jitter=np.clip(.16*tile,-.49,.49)
        for di in (-1,0,1):
            for dj in (-1,0,1):
                h=(i+di)%512;k=(j+dj)%512
                dx=u/period-(i+di+.5+jitter[h,k])
                dy=v/period-(j+dj+.5+jitter[k,h])
                dist=np.hypot(dx,dy)*2.7
                second=np.minimum(second,np.maximum(nearest,dist))
                nearest=np.minimum(nearest,dist)
        d=nearest
        if kind=='Taneler':field=base+.35*a+.7*b*np.exp(-15*(second-d))+.2*a*d
        elif kind=='Hücre':field=base+.4*a*(d<1.1)+.75*b*(d<.38)+.9*a*(abs(d-1.1)<.065)
        elif kind=='Gözenek':field=base+.72*a*(d>1)+.35*b*np.exp(-((d-1)*9)**2)
        else:field=base+a*np.sqrt(np.maximum(0,1-d*d))+.25*b*(abs(d-1)<.06)
    return np.maximum(.01,field+scale*.19*tex)

def editor(app,materials):
    import tkinter as tk
    from tkinter import messagebox
    s=app.sample.copy()
    win=tk.Toplevel(app.w);win.transient(app.w);win.grab_set()
    bg='#242930';win.configure(bg=bg,padx=20,pady=16)
    title='TEM  /  Malzeme editörü' if materials else 'TEM  /  Numune editörü'
    win.title('STADEL    •    '+title);win.resizable(False,False)
    def label(text,row,col=0,span=1,color='#edf2f7'):
        tk.Label(win,text=text,bg=bg,fg=color,justify='left').grid(row=row,column=col,columnspan=span,sticky='w',pady=5)
    def field(value,row,col,width):
        e=tk.Entry(win,width=width,bg='#14171b',fg='white',insertbackground='white',relief='flat')
        e.insert(0,str(value));e.grid(row=row,column=col,padx=4,pady=5,ipady=5);return e
    label(title,0,0,4,'#66ceff')
    if materials:
        label('Bölge',1);label('Ad',1,1);label('Kütle %  /  toplam 100',1,2);label('g/cm³',1,3)
        rows=[]
        for i,phase in enumerate(s['phases']):
            label(['A','B','Ortam'][i],2+i)
            rows.append([field(x,i+2,j+1,[14,34,8][j]) for j,x in enumerate(phase)])
        label('Elementler   '+'H – U'+'\nÖrnek   C:60 O:40     •     Mikroçip ana ekrandaki elementi kullanır.',6,0,4)
    else:
        kind=tk.StringVar(value=s['shape'])
        label('Geometri',1)
        tk.OptionMenu(win,kind,*SHAPES).grid(row=1,column=1,sticky='ew')
        controls={}
        for i,(k,(name,lo,hi)) in enumerate(FIELDS.items(),2):
            label(name,i);controls[k]=field(s[k],i,1,12);label(f'{lo} – {hi}',i,2)
        label('3B için grup sayısı, yarıçap, doku ve desen kullanılır.\nKalınlık ve büyütme ana ekrandan ayarlanır.\nMikroçip sabit geometridir.',9,0,3)
    def apply():
        try:
            if materials:s['phases']=[[a.get(),b.get(),float(c.get().replace(',','.'))] for a,b,c in rows]
            else:
                s['shape']=kind.get()
                s.update({k:int(v.get()) for k,v in controls.items()})
            check(s)
        except Exception as e:
            messagebox.showerror('Girdileri kontrol edin',str(e),parent=win);return
        app.sample=s
        app.sync_view()
        if not materials:app.offset=[0,0]
        app.switch(app.mode if app.mode in ('SEM','STEM') else 'TEM');win.destroy()
    tk.Button(win,text='Uygula',bg='#0075ae',fg='white',relief='flat',pady=7,command=apply).grid(row=11,column=0,columnspan=4,sticky='ew',pady=10)


def chip_layer(x,y):
        r=np.random.default_rng(12)
        q=np.abs((x+24)%48-24)
        rough=r.normal(0,.22,x.shape)
        layer=np.where(y<-80,.46,np.where(y<-40,.65,np.where(y<70,.84,1.66)))
        layer+=np.where((y>-75)&(y<-54)&(q<8+rough),.65,0)
        layer+=np.where((y>-50)&(y<-8)&(q<3+rough),.86,0)
        layer+=np.where((y>-8)&(y<69-(q/15)**6*18+rough),-.27,0)
        layer+=np.where((y>0)&(y<98-(q/19)**8*27+rough),-.52,0)
        layer+=np.where((y>5+q*q*.5)&(y<78)&(q<3+rough),1.35,0)
        layer+=r.normal(0,.035,x.shape)
        return layer
