"""Build the offline atomic database from an installed xraylib 4.3.0 package."""
from pathlib import Path
import sys
import json
import re
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0, str(root / 'src'))
from specimen import ELEMENTS
import xraylib as x

assert x.__version__ == '4.3.0'


def safe(fun, *args):
    try:
        return fun(*args)
    except ValueError:
        return 0.


db = {}
for el, (z, _) in ELEMENTS.items():
    shells = []
    grid = list(np.geomspace(.1, 200., 1400))
    for i, name in enumerate(('K', 'L1', 'L2', 'L3', 'M1', 'M2', 'M3', 'M4', 'M5')):
        edge = safe(x.EdgeEnergy, z, i)
        if edge < .1:
            continue
        grid.extend([edge, edge * 1.0001, max(.1, edge * .9999)])
        lines = []
        for key in sorted(dir(x)):
            if not re.fullmatch(name + r'[LMNOPQ]\d+_LINE', key):
                continue
            line = getattr(x, key)
            rate = safe(x.RadRate, z, line)
            energy = safe(x.LineEnergy, z, line)
            if rate > 0 and .1 <= energy <= edge:
                lines.append([key[:-5], energy, rate])
        fy = safe(x.FluorYield, z, i)
        if not lines or not fy:
            continue
        total = max(1., sum(l[2] for l in lines))
        for l in lines:
            l[2] *= fy / total
        shells.append([name, edge, [2, 2, 2, 4, 2, 2, 4, 4, 6][i], lines, i])
    # Effective emission per vacancy: propagate expected vacancies outward.
    # Missing Auger channels and unobserved outer shells terminate the chain.
    children = {}
    for name, edge, occ, lines, i in reversed(shells):
        rates = {}

        def add(dst, p):
            if dst in children:
                rates[dst] = rates.get(dst, 0.) + p

        for label, energy, rate in lines:
            add(label[len(name):], rate)
        for dest in children:
            if dest[0] == name[0]:
                key = 'F' + name + dest[1:] + '_TRANS'
                if hasattr(x, key):
                    add(dest, safe(x.CosKronTransProb, z, getattr(x, key)))
        ay = safe(x.AugerYield, z, i)
        for key in dir(x):
            match = re.fullmatch(name + r'_([LMNOPQ]\d)([LMNOPQ]\d)_AUGER', key)
            if not match:
                continue
            p = ay * safe(x.AugerRate, z, getattr(x, key))
            for dst in match.groups():
                add(dst, p)
        merged = {label: [energy, rate] for label, energy, rate in lines}
        for dst, p in rates.items():
            if p <= 0:
                continue
            for label, energy, rate in children[dst]:
                merged.setdefault(label, [energy, 0.])[1] += rate * p
        lines[:] = [[label, *v] for label, v in merged.items()]
        children[name] = lines
    grid = np.unique(grid)
    mu = [[func(z, float(e)) for e in grid] for func in (x.CS_Photo, x.CS_Rayl, x.CS_Compt)]
    tot = np.array([safe(x.CS_Photo_Total, z, float(e)) for e in grid])
    for name, edge, _, lines, i in shells:
        part = np.array([safe(x.CS_Photo_Partial, z, i, float(e)) if e > edge else 0 for e in grid])
        mu.append(np.divide(part, tot, out=np.zeros_like(part), where=tot > 0).clip(0, 1))
    db[el] = np.array([grid, *mu], dtype='f')
    db[el + '_shells'] = json.dumps(shells)
np.savez_compressed(out / 'atomic43.npz', **db)
print(len(db) // 2, 'elements')
