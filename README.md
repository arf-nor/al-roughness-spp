# al-roughness-spp

Code and data for the manuscript

> **Hidden plasmonic absorption dominates roughness losses of aluminium mirrors in the far ultraviolet**
> E. Ghapanvari *et al.*, submitted to *Scientific Reports* (2026).

The code computes the complete specular-loss budget of a rough metal mirror –
total integrated scatter (TIS) **and** roughness-induced absorption through surface
plasmon polaritons – for isotropic, anisotropic and quasi-periodic (rippled)
roughness, using an energy-consistent second-order small-perturbation theory
(SPM2) validated against a rigorous Rayleigh–Fourier solver.

## Repository layout

| Folder | Content |
|---|---|
| `src/` | `rough_optics.py` (PSD models, Al optical constants, SPM1/SPM2 solver, `fast_budget`), `rayleigh1d.py` (rigorous solver), `rcwa1d.py` (RCWA cross-check), `validation_helpers.py` |
| `scripts/` | `run_all.py` (all data sets), `run_valid.py` (validation data), `figs.py` (Figures 1–6) |
| `data/optical_constants/` | Al optical constants of Rakić, *Appl. Opt.* **34**, 4755 (1995), via refractiveindex.info (CC0) |
| `results/` | All computed data sets used in the paper (JSON / NPZ) |
| `figures/` | Figures 1–6 (PDF and PNG) |
| `tests/` | Regression tests (Fresnel, Rayleigh–Rice, Davies limit, SPM2 vs rigorous) |

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                      # ~10 s
python scripts/figs.py fig1 fig2 fig3 fig4 fig5 fig6   # figures from stored results
```

Minimal example:

```python
import sys; sys.path.insert(0, "src")
from rough_optics import Surface, fast_budget
s = Surface(sigma=1.0, Lu=40, Lv=40, model="kcor", H=0.8, ell=1.0)   # nm
o = fast_budget(s, lam=121.6, theta_i=10, pol="p", nphi=32)
print(o["R0"], o["Rspec"], o["TIS"], o["dA"])
```

## Recomputing everything

```bash
python scripts/run_valid.py                      # validation data (Fig. 2)
python scripts/run_all.py spectra table azimuth ripple_orient ripple_maps corrmap
```
`corrmap` is resumable (it saves after each row); call it again until it prints `complete`.
The full recomputation takes about 1–2 h on two CPU cores.

## Licence and citation

Code: MIT licence. Data in `results/` and `figures/`: CC BY 4.0. Please cite the paper and
this repository (see `CITATION.cff`; a DOI is minted by Zenodo for each release).
