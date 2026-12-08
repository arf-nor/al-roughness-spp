"""Fast regression tests of the physics engine (run by GitHub Actions)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from rough_optics import SPM, Surface, losses, fast_budget, eps_al, k_spp  # noqa: E402
from rayleigh1d import rayleigh_profile  # noqa: E402
from validation_helpers import spm1d, prof1d  # noqa: E402


def test_fresnel_and_energy():
    for pol in 'sp':
        s = SPM(193.0, eps_al(193.0), 40.0, 15.0, pol)
        ct = np.cos(np.radians(40)); xi = np.sqrt(s.eps - np.sin(np.radians(40)) ** 2)
        r = (ct - xi) / (ct + xi) if pol == 's' else (s.eps * ct - xi) / (s.eps * ct + xi)
        assert abs(s.R0 - abs(r) ** 2) < 1e-12


def test_rayleigh_rice_factors():
    lam = 193.0; eps = eps_al(lam); k0 = 2 * np.pi / lam
    ti, phi_i = np.radians(40), np.radians(15)
    ts, ps = np.radians(55), np.radians(200)
    Kx = np.array(k0 * np.sin(ts) * np.cos(ps)); Ky = np.array(k0 * np.sin(ts) * np.sin(ps))
    xi_i = np.sqrt(eps - np.sin(ti) ** 2); xi_s = np.sqrt(eps - np.sin(ts) ** 2)
    ci, cs, d = np.cos(ti), np.cos(ts), ps - phi_i
    Qps = 2 * (eps - 1) * xi_i * np.sin(d) / ((eps * ci + xi_i) * (cs + xi_s))
    Qpp = 2 * (eps - 1) * (eps * np.sin(ti) * np.sin(ts) - xi_i * xi_s * np.cos(d)) / \
        ((eps * ci + xi_i) * (eps * cs + xi_s))
    up, _, _ = SPM(lam, eps, 40.0, 15.0, 'p').first_order(Kx, Ky)
    assert abs(up / (k0 ** 2 * ci * cs * (abs(Qps) ** 2 + abs(Qpp) ** 2)) - 1) < 1e-9


def test_davies_limit():
    s = Surface(1.0, 3000, 3000, model='gauss')
    o = losses(s, 500.0, 10.0, 0, 's', eps=-1e5 + 1e2j, nphi=180)
    assert abs(o['TIS'] / (4 * np.pi * np.cos(np.radians(10)) / 500) ** 2 - 1) < 1e-3


def test_spm2_vs_rigorous_sinusoid():
    lam, th = 193.0, 20.0; eps = eps_al(lam); k0 = 2 * np.pi / lam
    P = 2 * np.pi / (k0 * np.sin(np.radians(th)) + k_spp(lam, eps).real)
    x = np.arange(512) * P / 512; h = 0.5 * np.cos(2 * np.pi * x / P)
    Rs = spm1d(h, P, lam, eps, th, 'p')[0]
    Rr = rayleigh_profile(h, P, lam, eps, th, 'p', N=20)['Rspec']
    R0 = SPM(lam, eps, th, 0, 'p').R0
    assert abs((R0 - Rs) - (R0 - Rr)) / (R0 - Rr) < 0.05


def test_spm2_vs_rigorous_random():
    lam = 193.0; eps = eps_al(lam)
    h = prof1d(1500.0, 1024, 0.5, 40.0, 0.8, 1.0, 0)
    a = spm1d(h, 1500.0, lam, eps, 10.0, 'p')
    o = rayleigh_profile(h, 1500.0, lam, eps, 10.0, 'p', N=200)
    R0 = SPM(lam, eps, 10.0, 0, 'p').R0
    assert abs(a[1] / o['TIS'] - 1) < 0.15                       # scatter
    assert abs((R0 - a[0]) / (R0 - o['Rspec']) - 1) < 0.05       # total specular loss


def test_variance_normalisation():
    s = Surface(1.0, 80, 20, psi=30, model='kcor', H=0.8, ell=1.0)
    o = fast_budget(s, 193.0, 45.0, 0, 'p', nphi=128)
    assert abs(o['var'] - 1.0) < 1e-6
