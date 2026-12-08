"""Compute all datasets for the manuscript. Usage: python run_all.py <task>"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
RES = os.path.join(_HERE, '..', 'results')
FIG = os.path.join(_HERE, '..', 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

import sys, json, time
import numpy as np
from rough_optics import Surface, fast_budget, eps_al, k_spp, SPM

H, ELL = 0.8, 1.0


def iso(sigma=1.0, L=40.0):
    return Surface(sigma, L, L, model='kcor', H=H, ell=ELL)


def aniso(psi, sigma=1.0, Lu=80.0, Lv=20.0):
    return Surface(sigma, Lu, Lv, psi=psi, model='kcor', H=H, ell=ELL)


def rec(o):
    return {k: (float(np.real(v)) if np.ndim(v) == 0 and not isinstance(v, str) else v)
            for k, v in o.items() if k not in ('eps', 'kspp')}


def spectra():
    lams = np.unique(np.round(np.geomspace(112, 1100, 36), 1))
    out = []
    for th in (10.0, 45.0):
        for lam in lams:
            for pol in 'sp':
                o = fast_budget(iso(), lam, th, 0, pol, nphi=32)
                out.append(rec(o))
    json.dump(out, open(os.path.join(RES, 'res_spectra.json'), 'w'))


def corrmap():
    import os
    lams = np.round(np.geomspace(112, 420, 16), 1)
    Ls = np.geomspace(5, 500, 16)
    fn = os.path.join(RES, 'res_corrmap_partial.npz')
    if os.path.exists(fn):
        res = np.load(fn)['res']; done = list(np.load(fn)['done'])
    else:
        res = np.zeros((len(Ls), len(lams), 2, 3)); done = []
    t0 = time.time()
    for i, L in enumerate(Ls):
        if i in done: continue
        if time.time() - t0 > 480: break
        for j, lam in enumerate(lams):
            for k, pol in enumerate('sp'):
                o = fast_budget(iso(1.0, L), lam, 10.0, 0, pol, nphi=32)
                res[i, j, k] = o['TIS'], o['dA'], o['R0']
        done.append(i)
        np.savez(fn, res=res, done=np.array(done))
        print(i, flush=True)
    if len(done) == len(Ls):
        np.savez(os.path.join(RES, 'res_corrmap.npz'), lams=lams, Ls=Ls, res=res)
        print('complete')


def azimuth():
    psis = np.arange(0, 181, 10.0)
    out = []
    for lam in (121.6, 193.0):
        for psi in psis:
            for pol in 'sp':
                o = fast_budget(aniso(psi), lam, 45.0, 0, pol, nphi=128)
                out.append(rec(o))
        print(lam, flush=True)
    json.dump(out, open(os.path.join(RES, 'res_azimuth.json'), 'w'))


def ripple_maps():
    # ripple-only contribution per unit (hpp = 1 nm); linear in hpp^2
    lams = np.round(np.linspace(150, 1100, 40), 1)
    Lams = np.linspace(150, 1100, 40)
    th = 30.0
    cases = [(0.0, 'p'), (0.0, 's'), (45.0, 'p'), (45.0, 's')]
    res = np.zeros((len(cases), len(Lams), len(lams), 3))
    for c, (psig, pol) in enumerate(cases):
        for i, Lam in enumerate(Lams):
            for j, lam in enumerate(lams):
                s = Surface(0.0, 40, 40, model='kcor', H=H, ell=ELL, hpp=1.0, Lam=Lam,
                            psi_g=psig, dk_rel=0.03)
                o = fast_budget(s, lam, th, 0, pol, stochastic=False, nang_peak=48)
                res[c, i, j] = o['TIS'], o['dA'], o['R0']
        print(c, flush=True)
    np.savez(os.path.join(RES, 'res_ripple.npz'), lams=lams, Lams=Lams, th=th, cases=np.array(cases, dtype=object),
             res=res)


def ripple_orient():
    # orientation scan of a fixed ripple at two wavelengths, theta=30
    psis = np.arange(0, 181, 3.0)
    out = {}
    for lam, Lam in ((532.0, 700.0), (193.0, 260.0)):
        for pol in 'sp':
            v = []
            for pg in psis:
                s = Surface(0.0, 40, 40, model='kcor', H=H, ell=ELL, hpp=1.0, Lam=Lam,
                            psi_g=pg, dk_rel=0.03)
                o = fast_budget(s, lam, 30.0, 0, pol, stochastic=False, nang_peak=48)
                v.append((o['TIS'], o['dA']))
            out[f'{lam}_{pol}'] = v
    json.dump(dict(psis=psis.tolist(), data=out), open(os.path.join(RES, 'res_orient.json'), 'w'))


def table():
    lines = [121.6, 157.6, 193.0, 248.0, 355.0, 532.0, 1064.0]
    surfs = {'iso_s1_L40': iso(1.0, 40.0), 'iso_s1_L200': iso(1.0, 200.0),
             'iso_s2_L40': iso(2.0, 40.0)}
    out = []
    for name, s in surfs.items():
        for lam in lines:
            r = {}
            for pol in 'sp':
                r[pol] = rec(fast_budget(s, lam, 10.0, 0, pol, nphi=32))
            out.append(dict(surface=name, lam=lam, s=r['s'], p=r['p']))
    json.dump(out, open(os.path.join(RES, 'res_table.json'), 'w'))


if __name__ == '__main__':
    t = time.time()
    for task in sys.argv[1:]:
        globals()[task]()
        print(task, 'done', time.time() - t, flush=True)
