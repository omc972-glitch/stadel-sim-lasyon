# Third-Party Notices

This repository contains original Python source code licensed under the **MIT License** (see `LICENSE`), together with precomputed atomic cross-section/relaxation tables derived from open-source scientific libraries.

## Runtime Dependencies (not bundled in this repository)
- **PySide6-Essentials / Qt** — LGPL-3.0 (https://www.qt.io/licensing/)
- **NumPy** — BSD-3-Clause (https://numpy.org/)
- **Pillow** — HPND / MIT-CMU (https://python-pillow.org/)

## Precomputed Data Files in `data/`
- `data/atomic43.npz` and `data/relax43.npz` were generated offline from **xraylib 4.3.0** (https://github.com/tschoonj/xraylib), distributed under the **BSD-3-Clause License** (Copyright (c) Tom Schoonjans and contributors).
- Regeneration scripts are provided in `data/build_atomic.py` and `data/build_relax.py`.

## Optional External Tools (not bundled)
- **Open Babel (`obabel`)** — GPL-2.0 (https://openbabel.org/), invoked only as an external subprocess if the user chooses to import extra chemical formats beyond `.pdb`, `.ent`, `.sdf`, `.sd`, `.mol`, `.mol2`, and `.xyz`.
- **Optional elastic scattering tables** — Users may point `STADEL_MOTT_DIR` (or place compatible `.TOT`/`.R` tables under `data/mott/`) to their own lawfully obtained tables. Without them, `tutu_engine.py` uses its built-in analytic screened Rutherford model across `1–200 keV`.

## Published Scientific Literature References
- **Thin-film sensitivity (`zeta`) coefficients** in `src/tutu_calibration.py`: published values from *e-Journal of Surface Science and Nanotechnology* (2020), DOI: `10.1380/ejssnt.2020.94`.
- **Thin-film Cliff–Lorimer `k`-factors** in `src/tutu_calibration.py`: published values from Conconi et al., *Ultramicroscopy* 254, 113845 (2023).
- **Lotz shell ionization cross section** and **Kramers-type bremsstrahlung** approximations are standard textbook/literature models.
