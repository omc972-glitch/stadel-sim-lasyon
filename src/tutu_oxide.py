"""Tutu oxide reference helper (15 kV binary oxide k-ratio preset)."""
import numpy as np

SAMPLES = {
    'Fe': ({'Fe': 2, 'O': 3}, 5.26),
    'Mg': ({'Mg': 1, 'O': 1}, 3.58),
    'Ti': ({'Ti': 1, 'O': 2}, 4.23),
}

# Illustrative preset coefficients for educational binary oxide calculations.
PROFILES = {
    'Fe': dict(real_s=30.0, effective_sr=0.1, dead_us=1.0, k=2.327, nominal_wt=69.94, total=0),
    'Mg': dict(real_s=30.0, effective_sr=0.1, dead_us=1.0, k=1.520, nominal_wt=60.32, total=0),
    'Ti': dict(real_s=30.0, effective_sr=0.1, dead_us=1.0, k=1.497, nominal_wt=59.93, total=0),
}


def net(x, y, el):
    # Local linear baseline from the two sidebands. keV.
    a, b, c, d, e, f = {
        'O': (.38, .42, .45, .60, .615, .635),
        'Fe': (6.08, 6.19, 6.22, 6.58, 6.63, 6.76),
        'Ti': (4.20, 4.30, 4.34, 4.66, 4.70, 4.78),
        'Mg': (.99, 1.08, 1.13, 1.38, 1.55, 1.62),
    }[el]
    bg = ((x >= a) & (x <= b)) | ((x >= e) & (x <= f))
    roi = (x >= c) & (x <= d)
    if bg.sum() < 4 or roi.sum() < 5:
        raise ValueError('Spektrum aralığı yetersiz.')
    return float((y[roi] - np.polyval(np.polyfit(x[bg], y[bg], 1), x[roi])).sum())


def percent(metal, oxygen, k):
    if not all(np.isfinite(v) and v > 0 for v in (metal, oxygen, k)):
        raise ValueError('Net pikler pozitif olmalı.')
    return 100 / (1 + oxygen / (k * metal))


def reference():
    return dict(profiles={el: dict(v) for el, v in PROFILES.items()})
