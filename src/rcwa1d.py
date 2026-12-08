"""Rigorous coupled-wave analysis for a 1D-periodic metal surface profile z=h(x)
(vacuum above, metal below), classical mount, TE (s) and TM (p) with Li's
factorization rules and a stable admittance (impedance-matrix) recursion."""
import numpy as np


def _toeplitz_from_samples(f, N):
    """Toeplitz matrix [f_{m-n}] of Fourier coefficients, orders -N..N."""
    c = np.fft.fft(f) / f.size
    idx = np.arange(-N, N + 1)
    D = idx[:, None] - idx[None, :]
    return c[D % f.size]


def _branch(q):
    q = np.sqrt(q + 0j)
    flip = (np.real(q) < 0) | ((np.abs(np.real(q)) < 1e-12) & (np.imag(q) > 0))
    return np.where(flip, -q, q)


def rcwa_profile(h, P, lam, eps_m, theta_deg, pol, N=60, nlayers=40, nx=None):
    """h: samples of h(x) over one period P (nm). Returns order efficiencies,
    specular reflectance, diffuse scatter (other propagating orders) and absorptance."""
    k0 = 2 * np.pi / lam
    nx = nx or h.size
    x = np.arange(h.size) * P / h.size
    if nx != h.size:
        xf = np.arange(nx) * P / nx
        h = np.interp(xf, x, h, period=P)
    n = np.arange(-N, N + 1)
    kx = np.sin(np.radians(theta_deg)) + n * lam / P          # normalized by k0
    I = np.eye(2 * N + 1)
    Kx = np.diag(kx)

    def uniform(eps):
        q = _branch(kx ** 2 - eps)            # Q = -i kz  (Re>=0 : decays downward)
        V = np.diag(q) if pol == 's' else np.diag(q / eps)
        return I.astype(complex), V

    zmax, zmin = h.max(), h.min()
    edges = np.linspace(zmax, zmin, nlayers + 1)
    d = (zmax - zmin) / nlayers * k0
    # start from substrate (metal), downward-only modes: H = -V E
    _, Vs = uniform(eps_m)
    Y = -Vs
    for j in range(nlayers - 1, -1, -1):          # bottom layer first
        zc = 0.5 * (edges[j] + edges[j + 1])
        epsx = np.where(h > zc, eps_m, 1.0 + 0j)
        E = _toeplitz_from_samples(epsx, N)
        if pol == 's':
            A = Kx @ Kx - E
            w, W = np.linalg.eig(A)
            q = _branch(w)
            V = W @ np.diag(q)
        else:
            Ainv = _toeplitz_from_samples(1.0 / epsx, N)      # [[1/eps]]
            Einv = np.linalg.inv(E)
            M = np.linalg.solve(Ainv, Kx @ Einv @ Kx - I)
            w, W = np.linalg.eig(M)
            q = _branch(w)
            V = Ainv @ W @ np.diag(q)
        X = np.diag(np.exp(-q * d))
        T = np.linalg.solve(V - Y @ W, V + Y @ W)
        XTX = X @ T @ X
        Y = V @ (-I + XTX) @ np.linalg.inv(W @ (I + XTX))
    W0, V0 = uniform(1.0 + 0j)
    a = np.zeros(2 * N + 1, complex); a[N] = 1.0
    r = np.linalg.solve(V0 - Y, (V0 + Y) @ a)
    kz = np.real(np.sqrt(1 - kx ** 2 + 0j))
    eff = np.abs(r) ** 2 * kz / kz[N]
    prop = kz > 0
    Rspec = eff[N]
    Rtot = eff[prop].sum()
    return dict(eff=eff, kx=kx, Rspec=Rspec, TIS=Rtot - Rspec, A=1 - Rtot, r=r)
