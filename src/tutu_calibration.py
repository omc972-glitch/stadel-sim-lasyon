"""Empirical thin-film EDS calibration helpers using published coefficients."""
import numpy as np
# Conconi et al., Ultramicroscopy 254, 113845 (2023), Table 2, K lines.
K=dict(Na=1.18,Mg=1.08,Al=1.04,Si=1.,P=1.11,S=1.11,K=1.17,Ca=1.17,
       Ti=1.37,Cr=1.58,Mn=1.49,Fe=1.46,Zn=1.56)
def composition(net):
    if len(net)<2 or 'Si' not in net or set(net)-set(K):
        raise ValueError('Si ve tablodan en az bir element gerekli. Desteklenmeyen elementleri dahil etmeyin.')
    if not all(np.isfinite(v) and v>0 for v in net.values()):
        raise ValueError('Pozitif net K çizgisi sayımları gerekli.')
    total=sum(K[z]*i for z,i in net.items())
    return {z:100*K[z]*i/total for z,i in net.items()}

def response(e,d):
    if d.get('tutu_200'):
        ref=np.clip(e,.5249,8.041050616)
        center=e+.0024416805411165*ref-.0038580809471046446
        var=.00010183797585168248+.00046966942425324926*ref+.115*.0036*(e-ref)
        return center,np.sqrt(var)
    return e,np.sqrt((d['noise_eV']*.001)**2+.115*.0036*e)

# 10.1380/ejssnt.2020.94, equations 1-3, Tables 4-5 (type 3).
# Effective empirical responses, kg/m², 200 kV Tutu-280 / 20 degree tilt.
ZETA={'Fe':227.,'Mn':202.}
def zeta_net(layers,E,d):
    if E!=200 or len(layers)!=1:return None
    from specimen import ELEMENTS
    counts,rho,nm=layers[0]
    if not counts or set(counts)-set(ZETA) or not 0<nm<=150:return None
    mass={z:ELEMENTS[z][1]*n for z,n in counts.items()}
    dose=d['current_pA']*d['duration_s']/1.602176634e-7
    # g/cm³ x nm -> kg/m². Thin film absorption factor A=1.
    net={z:dose*nm*rho*1.e-6*v/sum(mass.values())/ZETA[z] for z,v in mass.items()}
    return dict(model='Tutu-280 / 200 kV / 20 deg / type 3',doi='10.1380/ejssnt.2020.94',
                reference_conditions=d['current_pA']==970 and d['duration_s']==60,
                dose_electrons=dose,absorption_factor=1.,net_Ka=net,
                sigma_zeta_only={z:v*4.2/ZETA[z] for z,v in net.items()})

def zeta_wt(net):
    if set(net)!=set(ZETA) or not all(np.isfinite(v) and v>=0 for v in net.values()):
        raise ValueError('Fe ve Mn için net sayımlar gerekli.')
    corrected={z:ZETA[z]*i for z,i in net.items()}
    total=sum(corrected.values())
    if total<=0:raise ValueError('İki sayım da sıfır.')
    return {z:100*v/total for z,v in corrected.items()}
