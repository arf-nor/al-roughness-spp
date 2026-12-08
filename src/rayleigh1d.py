"""Rigorous Rayleigh-Fourier method for a shallow 1D-periodic metal profile z=h(x)
(vacuum above, metal below); exact within the Rayleigh hypothesis (small slopes)."""
import numpy as np


def rayleigh_profile(h, P, lam, eps, theta_deg, pol, N=60):
    k0 = 2 * np.pi / lam
    nx = h.size
    x = np.arange(nx) * P / nx
    hp = np.real(np.fft.ifft(1j * 2 * np.pi * np.fft.fftfreq(nx, P / nx) * np.fft.fft(h)))
    n = np.arange(-N, N + 1)
    kn = k0 * np.sin(np.radians(theta_deg)) + 2 * np.pi * n / P
    s = lambda z: np.where(np.imag(np.sqrt(z + 0j)) < 0, -np.sqrt(z + 0j), np.sqrt(z + 0j))
    a0 = s(k0 ** 2 - kn ** 2)
    a1 = s(eps * k0 ** 2 - kn ** 2)
    kin, a0i = kn[N], a0[N]
    g = 1.0 if pol == 's' else eps
    X = x[None, :]; H = h[None, :]; Hp = hp[None, :]
    up = np.exp(1j * (kn[:, None] * X + a0[:, None] * H))          # (orders, x)
    dn = np.exp(1j * (kn[:, None] * X - a1[:, None] * H))
    inc = np.exp(1j * (kin * x - a0i * h))
    d_up = (1j * a0[:, None] - 1j * kn[:, None] * Hp) * up
    d_dn = (-1j * a1[:, None] - 1j * kn[:, None] * Hp) * dn / g
    d_inc = (-1j * a0i - 1j * kin * hp) * inc
    proj = np.exp(-1j * kn[:, None] * X) / nx                       # (m, x)
    A11 = proj @ up.T; A12 = -proj @ dn.T
    A21 = proj @ d_up.T; A22 = -proj @ d_dn.T
    M = np.block([[A11, A12], [A21, A22]])
    b = -np.concatenate([proj @ inc, proj @ d_inc])
    sol = np.linalg.solve(M, b)
    r = sol[:2 * N + 1]
    kz = np.real(a0)
    eff = np.abs(r) ** 2 * kz / np.real(a0i)
    prop = kz > 0
    return dict(eff=eff, Rspec=eff[N], TIS=eff[prop].sum() - eff[N], A=1 - eff[prop].sum())
