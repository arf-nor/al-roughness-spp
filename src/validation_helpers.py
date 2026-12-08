"""Helpers for comparing the SPM2 theory with rigorous 1D calculations."""
import numpy as np
from rough_optics import SPM, deficit_density


def spm1d(h, P, lam, eps, th, pol):
    """SPM2 loss budget for one deterministic periodic profile h(x) of period P.
    Returns (R_spec, TIS, A)."""
    spm = SPM(lam, eps, th, 0, pol)
    n = np.fft.fftfreq(h.size, 1 / h.size).astype(int)
    c = np.fft.fft(h) / h.size
    m = (n != 0) & (np.abs(c) > 1e-14)
    K = spm.Ki[0] + 2 * np.pi * n[m] / P
    w = np.abs(c[m]) ** 2
    up, _, _ = spm.first_order(K, 0 * K)
    D = deficit_density(spm, K, 0 * K)
    TIS = np.sum((up * w)[np.abs(K) < spm.k0])
    Rs = spm.R0 - np.sum(D * w)
    return Rs, TIS, 1 - Rs - TIS


def prof1d(P, nx, sigma, L, H, ell, seed):
    """Random 1D K-correlation profile with rms sigma (nm)."""
    rng = np.random.default_rng(seed)
    q = 2 * np.pi * np.fft.fftfreq(nx, P / nx)
    W = (1 + (q * L) ** 2) ** (-0.5 - H) * np.exp(-(q * ell) ** 2)
    W[0] = 0
    c = np.sqrt(W) * (rng.standard_normal(nx) + 1j * rng.standard_normal(nx))
    h = np.real(np.fft.ifft(c))
    h = h - h.mean()
    return h * sigma / h.std()
