"""Rebuild explicit relaxation channels and scattering factors from xraylib."""
from pathlib import Path
import re
import sys
import json
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0, str(root / 'src'))
import xraylib as x
from specimen import ELEMENTS


def safe(f, *args):
    try:
        return f(*args)
    except ValueError:
        return 0.


names = ['K'] + [g + str(i + 1) for g, m in zip('LMNOPQ', [3, 5, 7, 7, 5, 3]) for i in range(m)]
db = {}
q = np.geomspace(.001, 17, 400)


def channel(name, key):
    return getattr(x, name + key, None)


for el, (z, m) in ELEMENTS.items():
    levels = {s: safe(x.EdgeEnergy, z, getattr(x, s + '_SHELL')) for s in names if hasattr(x, s + '_SHELL')}
    rows = {}
    for name, b in levels.items():
        if b < .1 or name not in names[:9]:
            continue
        i = getattr(x, name + '_SHELL')
        fy = safe(x.FluorYield, z, i)
        ay = safe(x.AugerYield, z, i)
        options = []
        for dst, c in levels.items():
            if c >= b:
                continue
            key = channel(name, dst + '_LINE')
            if key is not None:
                p = fy * safe(x.RadRate, z, key)
                en = safe(x.LineEnergy, z, key)
                if p and 0 < en <= b:
                    options.append([p, 'radiative', en, [dst]])
            if name[0] == dst[0]:
                key = channel('F' + name, dst[1:] + '_TRANS')
                if key is not None:
                    p = safe(x.CosKronTransProb, z, key)
                    if p:
                        options.append([p, 'CK', b - c, [dst]])
        for key in dir(x):
            match = re.fullmatch(name + r'_([LMNOPQ]\d)([LMNOPQ]\d)_AUGER', key)
            if not match:
                continue
            dst = match.groups()
            en = b - sum(levels.get(s, 0.) for s in dst)
            p = ay * safe(x.AugerRate, z, getattr(x, key))
            if en > 0 and p:
                options.append([p, 'Auger', en, dst])
        rows[name] = [b, options]
    db[el + '_decay'] = json.dumps(rows)
    db[el] = np.array([[safe(f, z, float(a)) for a in q] for f in (x.FF_Rayl, x.SF_Compt)])
np.savez_compressed(out / 'relax43.npz', q=q, **db)
