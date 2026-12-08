r"""
rough_optics.py -- first-order (small-perturbation) vector theory of light scattering
and roughness-induced absorption at a randomly rough, anisotropic, quasi-periodic
metal surface (vacuum above, semi-infinite metal below).

The first-order field is obtained directly from Maxwell's boundary conditions
(Rice's small-perturbation method) for every in-plane wave vector K, radiative
(|K|<k0) and evanescent (|K|>k0) alike. The surface-plasmon polariton (SPP) pole
of the p-wave response appears automatically; no ad hoc coupling kernel is used.

Conventions: fields ~ exp(-i w t); h(r) = \int hhat(Q) exp(iQ.r) d^2Q,
<hhat(Q) hhat*(Q')> = W(Q) delta(Q-Q'),  \int W d^2Q = sigma^2.
Lengths in nm, wave numbers in 1/nm.
"""
import numpy as np

HC_EV_NM = 1239.841984

# ---------------------------------------------------------------- dielectric
# Lorentz-Drude parameters for Al: Rakic et al., Appl. Opt. 37, 5271 (1998)
_AL = dict(wp=14.98, f0=0.523, G0=0.047,
           f=[0.227, 0.050, 0.166, 0.030],
           G=[0.333, 0.312, 1.351, 3.382],
           w=[0.162, 1.544, 1.808, 3.473])


import os as _os
from scipy.interpolate import PchipInterpolator as _Pchip
_tab = np.loadtxt(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'data',
                                'optical_constants', 'Al_Rakic1995_nk.txt'))
_ln = np.log(_tab[:, 0] * 1000)
_nI, _kI = _Pchip(_ln, _tab[:, 1]), _Pchip(_ln, _tab[:, 2])


def eps_al(lam_nm):
    """Complex permittivity of evaporated Al (Im>0), PCHIP interpolation (in
    log-wavelength) of the critically evaluated data of Rakic, Appl. Opt. 34,
    4755 (1995)."""
    x = np.log(np.asarray(lam_nm, float))
    return (_nI(x) + 1j * _kI(x)) ** 2


def eps_al_ld(lam_nm):
    """Complex permittivity of Al (Im>0) from the Rakic Lorentz-Drude model."""
    E = HC_EV_NM / np.asarray(lam_nm, float)
    p = _AL
    eps = 1 - p['f0'] * p['wp'] ** 2 / (E * (E + 1j * p['G0']))
    for fj, Gj, wj in zip(p['f'], p['G'], p['w']):
        eps = eps + fj * p['wp'] ** 2 / ((wj ** 2 - E ** 2) - 1j * E * Gj)
    return eps


def k_spp(lam_nm, eps):
    k0 = 2 * np.pi / lam_nm
    return k0 * np.sqrt(eps / (eps + 1))


# ---------------------------------------------------------------- PSD models
class Surface:
    """Anisotropic stochastic roughness + optional quasi-periodic ripple.

    stochastic part: 'exp'   -> exponential ACF   R = s^2 exp(-rho)
                     'gauss' -> Gaussian ACF      R = s^2 exp(-rho^2)
    rho^2 = (u/Lu)^2 + (v/Lv)^2 in axes rotated by psi (deg) from x.
    ripple: peak-to-peak height hpp, period Lam, grating vector at angle psi_g,
            Gaussian line of rms width dk (1/nm) around +-k_g.
    """

    def __init__(self, sigma=1.0, Lu=50.0, Lv=50.0, psi=0.0, model='exp',
                 hpp=0.0, Lam=None, psi_g=0.0, dk_rel=0.03, H=0.8, ell=1.0):
        self.sigma, self.Lu, self.Lv = sigma, Lu, Lv
        self.psi = np.radians(psi)
        self.model = model
        self.hpp, self.Lam = hpp, Lam
        self.psi_g = np.radians(psi_g)
        self.dk_rel = dk_rel
        self.H, self.ell = H, ell
        if model == 'kcor':
            self._cnorm = self._norm()

    def _norm(self):
        """Fraction of the variance kept by the isotropic inner-cutoff factor
        exp(-Q^2 ell^2) for the (possibly anisotropic) K-correlation PSD."""
        x, w = np.polynomial.legendre.leggauss(400)
        t = 0.5 * (x + 1); q = t / (1 - t); wq = 0.5 * w / (1 - t) ** 2
        pg, wp = np.polynomial.legendre.leggauss(128)
        ph = np.pi * (pg + 1); wph = np.pi * wp
        a = np.cos(ph) ** 2 / self.Lu ** 2 + np.sin(ph) ** 2 / self.Lv ** 2
        Q, A = np.meshgrid(q, a, indexing='ij')
        f = self.H / np.pi * Q * (1 + Q ** 2) ** (-1 - self.H) * np.exp(-self.ell ** 2 * Q ** 2 * A)
        return np.sum(f * wq[:, None] * wph[None, :])

    def kmax(self, k0, ks):
        kg = 0.0 if self.kg is None else np.hypot(*self.kg) * (1 + 6 * self.dk_rel)
        base = max(1.6 * np.real(ks) + k0, 1.2 * k0)
        if self.model == 'gauss':
            q = 12.0 / min(self.Lu, self.Lv)
        elif self.model == 'kcor':
            q = 5.0 / self.ell
        else:
            q = 25.0 / min(self.Lu, self.Lv)
        return max(base, q + k0, kg + k0)

    @property
    def kg(self):
        if not self.Lam or self.hpp <= 0:
            return None
        k = 2 * np.pi / self.Lam
        return np.array([k * np.cos(self.psi_g), k * np.sin(self.psi_g)])

    def psd(self, Qx, Qy):
        c, s = np.cos(self.psi), np.sin(self.psi)
        qu = (c * Qx + s * Qy) * self.Lu
        qv = (-s * Qx + c * Qy) * self.Lv
        q2 = qu ** 2 + qv ** 2
        if self.model == 'exp':
            W = self.sigma ** 2 * self.Lu * self.Lv / (2 * np.pi) * (1 + q2) ** -1.5
        elif self.model == 'kcor':
            W = self.sigma ** 2 * self.Lu * self.Lv * self.H / np.pi * (1 + q2) ** (-1 - self.H) \
                * np.exp(-((c * Qx + s * Qy) ** 2 + (-s * Qx + c * Qy) ** 2) * self.ell ** 2) / self._cnorm
        elif self.model == 'gauss':
            W = self.sigma ** 2 * self.Lu * self.Lv / (4 * np.pi) * np.exp(-q2 / 4)
        else:
            raise ValueError(self.model)
        kg = self.kg
        if kg is not None:
            dk = self.dk_rel * np.hypot(*kg)
            amp = self.hpp ** 2 / (32 * np.pi * dk ** 2)   # variance hpp^2/8
            for sg in (1, -1):
                d2 = (Qx - sg * kg[0]) ** 2 + (Qy - sg * kg[1]) ** 2
                W = W + amp * np.exp(-0.5 * d2 / dk ** 2)
        return W

    def variance(self):
        return self.sigma ** 2 + self.hpp ** 2 / 8

    def realization(self, N=512, dx=2.0, seed=0):
        """Spectral synthesis of one realization on an N x N grid (spacing dx nm)."""
        rng = np.random.default_rng(seed)
        q = 2 * np.pi * np.fft.fftfreq(N, dx)
        QX, QY = np.meshgrid(q, q, indexing='xy')
        dq = 2 * np.pi / (N * dx)
        hpp = self.hpp; self.hpp = 0.0
        W = self.psd(QX, QY)
        self.hpp = hpp
        noise = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2)
        hq = noise * np.sqrt(W) * dq
        h = np.real(np.fft.ifft2(hq)) * N * N
        # real part keeps half the variance of the complex field -> rescale
        h *= np.sqrt(2)
        if self.kg is not None:
            # quasi-periodic ripple: sinusoid whose phase wanders on the
            # coherence length 1/dk (random-walk phase along the grating vector)
            x = np.arange(N) * dx
            X, Y = np.meshgrid(x, x, indexing='xy')
            kg = self.kg; dk = self.dk_rel * np.hypot(*kg)
            u = (X * kg[0] + Y * kg[1]) / np.hypot(*kg)
            ph0 = rng.uniform(0, 2 * np.pi)
            steps = rng.standard_normal(4 * N) * np.sqrt(2 * dk ** 2 * dx)
            walk = np.cumsum(steps)
            uu = np.arange(4 * N) * dx - 2 * N * dx
            ph = np.interp(u - u.mean(), uu, walk)
            h = h + 0.5 * self.hpp * np.cos(np.hypot(*kg) * u + ph0 + ph)
        h -= h.mean()
        return h


# ---------------------------------------------------------------- SPM1 solver
def _sqrt_up(z):
    """Branch with Im>=0 (outgoing/decaying away from the interface)."""
    s = np.sqrt(z + 0j)
    return np.where(np.imag(s) < 0, -s, s)


def _basis(Kx, Ky, kz, eps, k0, phi_ref):
    """s and p unit polarisation vectors (shape (...,3)) for k=(Kx,Ky,kz)."""
    K = np.hypot(Kx, Ky)
    cx = np.where(K > 1e-12, Kx / np.where(K > 1e-12, K, 1), np.cos(phi_ref))
    cy = np.where(K > 1e-12, Ky / np.where(K > 1e-12, K, 1), np.sin(phi_ref))
    es = np.stack([-cy, cx, np.zeros_like(cx)], -1).astype(complex)
    kvec = np.stack([Kx + 0j * kz, Ky + 0j * kz, kz], -1)
    n = np.sqrt(eps + 0j) * k0
    ep = np.cross(kvec, es) / n[..., None] if np.ndim(n) else np.cross(kvec, es) / n
    return es, ep, kvec


def _hfield(kvec, E, k0):
    return np.cross(kvec, E) / k0          # Z0*H


def _solve_interface(Kx, Ky, eps, k0, srcE, srcH, phi_ref):
    """Amplitudes of up-going (vacuum) and down-going (metal) s,p waves whose
    tangential field jumps equal srcE, srcH (shape (...,2))."""
    a0 = _sqrt_up(k0 ** 2 - Kx ** 2 - Ky ** 2)
    a1 = _sqrt_up(eps * k0 ** 2 - Kx ** 2 - Ky ** 2)
    es_u, ep_u, ku = _basis(Kx, Ky, a0, np.ones_like(a0), k0, phi_ref)
    es_d, ep_d, kd = _basis(Kx, Ky, -a1, eps * np.ones_like(a1), k0, phi_ref)
    hs_u, hp_u = _hfield(ku, es_u, k0), _hfield(ku, ep_u, k0)
    hs_d, hp_d = _hfield(kd, es_d, k0), _hfield(kd, ep_d, k0)
    shp = a0.shape
    M = np.zeros(shp + (4, 4), complex)
    for j, (e, h, sg) in enumerate([(es_u, hs_u, 1), (ep_u, hp_u, 1),
                                    (es_d, hs_d, -1), (ep_d, hp_d, -1)]):
        M[..., 0, j] = sg * e[..., 0]
        M[..., 1, j] = sg * e[..., 1]
        M[..., 2, j] = sg * h[..., 0]
        M[..., 3, j] = sg * h[..., 1]
    rhs = np.concatenate([srcE, srcH], -1)[..., None]
    x = np.linalg.solve(M, rhs)[..., 0]
    up = (x[..., 0:1] * es_u + x[..., 1:2] * ep_u)
    dn = (x[..., 2:3] * es_d + x[..., 3:4] * ep_d)
    return dict(x=x, Eup=up, Hup=_hfield(ku, up, k0), Edn=dn, Hdn=_hfield(kd, dn, k0),
                ku=ku, kd=kd, a0=a0, a1=a1)


class SPM:
    """Zeroth- and first-order fields for unit-amplitude incident plane wave."""

    def __init__(self, lam, eps, theta_i, phi_i=0.0, pol='p'):
        self.lam, self.eps = lam, eps
        self.k0 = k0 = 2 * np.pi / lam
        th, ph = np.radians(theta_i), np.radians(phi_i)
        self.th, self.ph = th, ph
        self.Ki = k0 * np.sin(th) * np.array([np.cos(ph), np.sin(ph)])
        a0i = k0 * np.cos(th)
        es, ep, kin = _basis(np.array(self.Ki[0]), np.array(self.Ki[1]), np.array(-a0i + 0j),
                             np.array(1.0 + 0j), k0, ph)
        Einc = es if pol == 's' else ep
        Hinc = _hfield(kin, Einc, k0)
        z = _solve_interface(np.array(self.Ki[0]), np.array(self.Ki[1]), eps, k0,
                             -Einc[:2], -Hinc[:2], ph)
        self.r = z['x'][:2]
        self.Er, self.Hr, self.Et, self.Ht = z['Eup'], z['Hup'], z['Edn'], z['Hdn']
        self.kr, self.kt = z['ku'], z['kd']
        self.Einc, self.Hinc, self.kin = Einc, Hinc, kin
        # Fresnel reflectance
        Sz = lambda E, H: np.real(np.cross(E, np.conj(H)))[2]
        self.Sin = -Sz(Einc, Hinc)          # incident flux (positive)
        self.R0 = Sz(self.Er, self.Hr) / self.Sin
        # jumps of zeroth-order fields at z=0
        Eplus = Einc + self.Er
        Eminus = self.Et
        self.dE0 = Eplus - Eminus                                   # normal only
        dzEp = 1j * kin[2] * Einc + 1j * self.kr[2] * self.Er
        dzEm = 1j * self.kt[2] * self.Et
        self.dzE = dzEp - dzEm
        dzHp = 1j * kin[2] * Hinc + 1j * self.kr[2] * self.Hr
        dzHm = 1j * self.kt[2] * self.Ht
        self.dzH = dzHp - dzHm

    def first_order(self, Kx, Ky):
        """Fluxes (per unit |hhat|^2, normalised to incident flux) of the
        first-order field at in-plane wave vector K: up (radiated into vacuum)
        and down (into, i.e. absorbed by, the metal)."""
        Qx, Qy = Kx - self.Ki[0], Ky - self.Ki[1]
        zero = np.zeros_like(Qx)
        Q3 = np.stack([Qx, Qy, zero], -1) + 0j
        zhat = np.array([0, 0, 1.0])
        CE = -np.cross(zhat, self.dzE) + 1j * np.cross(Q3, self.dE0)
        CH = -np.cross(zhat, self.dzH) + 0 * Q3
        dE1 = -np.cross(zhat, CE)
        dH1 = -np.cross(zhat, CH)
        z = _solve_interface(Kx, Ky, self.eps, self.k0, dE1[..., :2], dH1[..., :2], self.ph)
        Sup = np.real(np.cross(z['Eup'], np.conj(z['Hup'])))[..., 2]
        Sdn = -np.real(np.cross(z['Edn'], np.conj(z['Hdn'])))[..., 2]
        Sup = np.where(np.real(z['a0'] ** 2) > 0, Sup, 0.0)   # evanescent: no flux
        return Sup / self.Sin, Sdn / self.Sin, z


# ---------------------------------------------------------------- integration
def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def radial_grid(k0, kspp, kmax, extra=(), npan=16):
    """Gauss-Legendre panels graded towards k0 (branch point) and Re k_spp (pole)."""
    G = abs(np.imag(kspp)); kr = np.real(kspp)
    bps = {0.0, k0, kmax}
    for f in (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3):
        for sgn in (-1, 1):
            v = k0 * (1 + sgn * f)
            if 0 < v < kmax: bps.add(v)
    if kr > k0:
        for m in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128):
            for sgn in (-1, 1):
                v = kr + sgn * m * G
                if k0 < v < kmax: bps.add(v)
        bps.add(kr)
    for e in extra:
        if 0 < e < kmax: bps.add(e)
    b = np.array(sorted(bps))
    # split long panels
    out = [b[0]]
    for lo, hi in zip(b[:-1], b[1:]):
        nsub = int(np.ceil((hi - lo) / (0.15 * max(k0, 0.5 * lo))))
        out += list(np.linspace(lo, hi, nsub + 1)[1:])
    b = np.array(out)
    xs, ws = [], []
    for lo, hi in zip(b[:-1], b[1:]):
        x, w = _gl(lo, hi, npan); xs.append(x); ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


def losses(surf, lam, theta_i, phi_i=0.0, pol='p', eps=None, nphi=720,
           kmax_fac=None, spp_window=10.0, return_maps=False):
    """Specular-loss budget for one surface / wavelength / incidence.

    Returns dict with R0 (Fresnel), TIS (radiated scatter), A1 (dissipation of
    first-order field), A_spp (part of A1 within +-spp_window*Im(k_spp) of the
    SPP pole), A_rad (part of A1 from |K|<k0) and Rspec = R0 - TIS - A1.
    """
    eps = eps_al(lam) if eps is None else eps
    spm = SPM(lam, eps, theta_i, phi_i, pol)
    k0 = spm.k0
    ks = k_spp(lam, eps)
    Lmin = min(surf.Lu, surf.Lv)
    kmax = (kmax_fac or 1.0) * max(1.6 * np.real(ks) + k0, k0 * 1.2 + 25.0 / Lmin)
    extra = []
    if surf.kg is not None:
        kgv = surf.kg; dk = surf.dk_rel * np.hypot(*kgv)
        for sg in (1, -1):
            c = np.hypot(*(spm.Ki + sg * kgv))
            extra += [c + m * dk for m in (-6, -3, -1.5, 0, 1.5, 3, 6)]
        kmax = max(kmax, np.hypot(*kgv) + k0 + 8 * dk)
    r, wr = radial_grid(k0, ks, kmax, extra)
    ph = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    wph = 2 * np.pi / nphi
    R, P = np.meshgrid(r, ph, indexing='ij')
    Kx, Ky = R * np.cos(P), R * np.sin(P)
    up, dn, _ = spm.first_order(Kx, Ky)
    W = surf.psd(Kx - spm.Ki[0], Ky - spm.Ki[1])
    jac = (wr[:, None] * R) * wph
    TIS = np.sum(up * W * jac)
    A1 = np.sum(dn * W * jac)
    inrad = R < k0
    win = np.abs(R - np.real(ks)) < spp_window * abs(np.imag(ks))
    out = dict(lam=lam, theta=theta_i, phi=phi_i, pol=pol, eps=eps, kspp=ks,
               R0=spm.R0, TIS=TIS, A1=A1,
               A_rad=np.sum((dn * W * jac)[inrad]),
               A_spp=np.sum((dn * W * jac)[win]) if np.real(ks) > k0 else 0.0)
    out['A_ev'] = out['A1'] - out['A_rad']
    out['Rspec'] = out['R0'] - TIS - A1
    if return_maps:
        out.update(R=R, P=P, up=up, dn=dn, W=W, jac=jac)
    return out


def brdf_cos(surf, lam, theta_i, phi_i, pol, thetas, phis, eps=None):
    """(1/P0) dP/dOmega (cosine-weighted BRDF) on a grid of scatter angles."""
    eps = eps_al(lam) if eps is None else eps
    spm = SPM(lam, eps, theta_i, phi_i, pol)
    k0 = spm.k0
    TS, PS = np.meshgrid(np.radians(thetas), np.radians(phis), indexing='ij')
    Kx = k0 * np.sin(TS) * np.cos(PS); Ky = k0 * np.sin(TS) * np.sin(PS)
    up, _, _ = spm.first_order(Kx, Ky)
    W = surf.psd(Kx - spm.Ki[0], Ky - spm.Ki[1])
    return k0 ** 2 * np.cos(TS) * up * W     # d^2K = k0^2 cos(ts) dOmega


# ---------------------------------------------------------------- SPM2 (coherent)
def _first_order_full(spm, Kx, Ky):
    """First-order fields (per unit hhat) at z=0+-, with derivatives."""
    _, _, z = spm.first_order(Kx, Ky)
    Eu, Hu, Ed, Hd = z['Eup'], z['Hup'], z['Edn'], z['Hdn']
    a0, a1 = z['a0'][..., None], z['a1'][..., None]
    dE = Eu - Ed
    dH = Hu - Hd
    dzE = 1j * a0 * Eu - (-1j * a1) * Ed
    dzH = 1j * a0 * Hu - (-1j * a1) * Hd
    return dE, dH, dzE, dzH


def coherent_specular(spm, Kx, Ky, wK, var):
    """Second-order coherent (specular) reflectance.
    Kx,Ky: sample points; wK: weights = W(K-Ki) d^2K (or |c_n|^2 for a
    deterministic profile); var = <h^2>. Returns R_spec to O(h^2)."""
    dE, dH, dzE, dzH = _first_order_full(spm, Kx, Ky)
    zhat = np.array([0, 0, 1.0])
    Qp = np.stack([spm.Ki[0] - Kx, spm.Ki[1] - Ky, np.zeros_like(Kx)], -1) + 0j   # grad h -> i(Ki-K)
    w = wK[..., None]
    SE = np.sum(w * (np.cross(zhat, dzE) - 1j * np.cross(Qp, dE)), axis=tuple(range(Kx.ndim)))
    SH = np.sum(w * (np.cross(zhat, dzH) - 1j * np.cross(Qp, dH)), axis=tuple(range(Kx.ndim)))
    # zeroth-order second derivatives
    kin, kr, kt = spm.kin, spm.kr, spm.kt
    d2E = -(kin[2] ** 2) * spm.Einc - kr[2] ** 2 * spm.Er + kt[2] ** 2 * spm.Et
    d2H = -(kin[2] ** 2) * spm.Hinc - kr[2] ** 2 * spm.Hr + kt[2] ** 2 * spm.Ht
    CE = -SE - 0.5 * var * np.cross(zhat, d2E)
    CH = -SH - 0.5 * var * np.cross(zhat, d2H)
    dE2 = -np.cross(zhat, CE)
    dH2 = -np.cross(zhat, CH)
    z = _solve_interface(np.array(spm.Ki[0]), np.array(spm.Ki[1]), spm.eps, spm.k0,
                         dE2[:2], dH2[:2], spm.ph)
    E2, H2 = z['Eup'], z['Hup']
    cross = np.real(np.cross(spm.Er, np.conj(H2)) + np.cross(E2, np.conj(spm.Hr)))[2]
    return spm.R0 + cross / spm.Sin


def deficit_density(spm, Kx, Ky):
    """D(K): specular deficit per unit weight, R_spec = R0 - sum_K w_K D(K),
    with w_K = W(K-Ki) d^2K and sum_K w_K = <h^2> (the <h^2> term of the
    second-order boundary condition is distributed with the same weights)."""
    dE, dH, dzE, dzH = _first_order_full(spm, Kx, Ky)
    zhat = np.array([0, 0, 1.0])
    Qp = np.stack([spm.Ki[0] - Kx, spm.Ki[1] - Ky, np.zeros_like(Kx)], -1) + 0j
    kin, kr, kt = spm.kin, spm.kr, spm.kt
    d2E = -(kin[2] ** 2) * spm.Einc - kr[2] ** 2 * spm.Er + kt[2] ** 2 * spm.Et
    d2H = -(kin[2] ** 2) * spm.Hinc - kr[2] ** 2 * spm.Hr + kt[2] ** 2 * spm.Ht
    SE = np.cross(zhat, dzE) - 1j * np.cross(Qp, dE) + 0.5 * np.cross(zhat, d2E)
    SH = np.cross(zhat, dzH) - 1j * np.cross(Qp, dH) + 0.5 * np.cross(zhat, d2H)
    dE2 = -np.cross(zhat, -SE)
    dH2 = -np.cross(zhat, -SH)
    shp = Kx.shape
    KX = np.full(shp, spm.Ki[0]); KY = np.full(shp, spm.Ki[1])
    z = _solve_interface(KX, KY, spm.eps, spm.k0, dE2[..., :2], dH2[..., :2], spm.ph)
    E2, H2 = z['Eup'], z['Hup']
    cross = np.real(np.cross(spm.Er, np.conj(H2)) + np.cross(E2, np.conj(spm.Hr)))[..., 2]
    return -cross / spm.Sin


def budget(surf, lam, theta_i, phi_i=0.0, pol='p', eps=None, nphi=720, kmax_fac=1.0,
           return_maps=False):
    """Energy-consistent second-order loss budget.
    Rspec (coherent specular), TIS (radiated), dA = A - A0 (roughness-induced
    absorption) split into dA_rad (|K|<k0) and dA_ev (|K|>k0, non-radiative:
    SPP + near-field). R0 - Rspec = TIS + dA."""
    eps = eps_al(lam) if eps is None else eps
    spm = SPM(lam, eps, theta_i, phi_i, pol)
    k0 = spm.k0
    ks = k_spp(lam, eps)
    kmax = kmax_fac * surf.kmax(k0, ks)
    extra = []
    if surf.kg is not None:
        kgv = surf.kg; dk = surf.dk_rel * np.hypot(*kgv)
        for sg in (1, -1):
            c = np.hypot(*(spm.Ki + sg * kgv))
            extra += [c + m * dk for m in (-6, -3, -1.5, 0, 1.5, 3, 6)]
    r, wr = radial_grid(k0, ks, kmax, extra)
    ph = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    R, P = np.meshgrid(r, ph, indexing='ij')
    Kx, Ky = R * np.cos(P), R * np.sin(P)
    up = np.empty(R.shape); D = np.empty(R.shape)
    step = max(1, 40000 // nphi)
    for i in range(0, len(r), step):
        sl = slice(i, i + step)
        up[sl] = spm.first_order(Kx[sl], Ky[sl])[0]
        D[sl] = deficit_density(spm, Kx[sl], Ky[sl])
    W = surf.psd(Kx - spm.Ki[0], Ky - spm.Ki[1])
    w = W * wr[:, None] * R * (2 * np.pi / nphi)
    var_num = w.sum()
    L = D * w                     # specular-deficit contribution per node
    S = up * w                    # radiated contribution per node
    rad = R < k0
    out = dict(lam=lam, theta=theta_i, phi=phi_i, pol=pol, eps=eps, kspp=ks, R0=spm.R0,
               var_num=var_num, var=surf.variance(),
               deficit=L.sum(), TIS=S.sum(),
               dA_rad=(L - S)[rad].sum(), dA_ev=L[~rad].sum())
    out['Rspec'] = spm.R0 - out['deficit']
    out['dA'] = out['deficit'] - out['TIS']
    if return_maps:
        out.update(R=R, P=P, L=L, S=S, W=W, wr=wr)
    return out


# ---------------------------------------------------------------- fast budget
def _terms(spm, Kx, Ky, w):
    up = np.empty(Kx.shape); D = np.empty(Kx.shape)
    flat_n = Kx.size
    Kxf, Kyf = Kx.ravel(), Ky.ravel()
    upf, Df = up.ravel(), D.ravel()
    step = 40000
    for i in range(0, flat_n, step):
        sl = slice(i, i + step)
        upf[sl] = spm.first_order(Kxf[sl], Kyf[sl])[0]
        Df[sl] = deficit_density(spm, Kxf[sl], Kyf[sl])
    L = D * w; S = up * w
    rad = np.hypot(Kx, Ky) < spm.k0
    return dict(deficit=L.sum(), TIS=S.sum(), dA_rad=(L - S)[rad].sum(), dA_ev=L[~rad].sum(),
                var=w.sum())


def _radial(lo, hi, k0, ks, npan=12):
    G = abs(np.imag(ks)); kr = np.real(ks)
    bps = {lo, hi}
    for v in [k0 * (1 + f) for f in (-0.1, -0.01, -1e-3, 0, 1e-3, 0.01, 0.1)]:
        bps.add(v)
    if kr > k0:
        for m in (0, 0.5, 1, 2, 4, 8, 16, 32, 64):
            bps.add(kr + m * G); bps.add(kr - m * G)
    b = np.array(sorted(v for v in bps if lo <= v <= hi))
    out = [b[0]]
    for a, c in zip(b[:-1], b[1:]):
        nsub = int(np.ceil((c - a) / (0.2 * max(k0, 0.5 * a))))
        out += list(np.linspace(a, c, nsub + 1)[1:])
    b = np.array(out)
    x, w = np.polynomial.legendre.leggauss(npan)
    xs = (0.5 * (b[1:] - b[:-1])[:, None] * x + 0.5 * (b[1:] + b[:-1])[:, None]).ravel()
    ws = (0.5 * (b[1:] - b[:-1])[:, None] * w).ravel()
    return xs, ws


def fast_budget(surf, lam, theta_i, phi_i=0.0, pol='p', eps=None, nphi=360,
                stochastic=True, ripple=True, nang_peak=96):
    """Loss budget with the stochastic PSD on a global polar grid and each
    ripple peak on a local polar patch (linearity in the PSD)."""
    eps = eps_al(lam) if eps is None else eps
    spm = SPM(lam, eps, theta_i, phi_i, pol)
    k0 = spm.k0; ks = k_spp(lam, eps)
    acc = dict(deficit=0.0, TIS=0.0, dA_rad=0.0, dA_ev=0.0, var=0.0)
    if stochastic and surf.sigma > 0:
        hpp = surf.hpp; surf.hpp = 0.0
        kmax = surf.kmax(k0, ks)
        r, wr = _radial(0.0, kmax, k0, ks)
        ph = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        R, P = np.meshgrid(r, ph, indexing='ij')
        Kx, Ky = R * np.cos(P), R * np.sin(P)
        w = surf.psd(Kx - spm.Ki[0], Ky - spm.Ki[1]) * wr[:, None] * R * (2 * np.pi / nphi)
        surf.hpp = hpp
        t = _terms(spm, Kx, Ky, w)
        for k in acc: acc[k] += t[k]
    if ripple and surf.kg is not None:
        kgv = surf.kg; dk = surf.dk_rel * np.hypot(*kgv)
        amp = surf.hpp ** 2 / (32 * np.pi * dk ** 2)
        for sg in (1, -1):
            C = spm.Ki + sg * kgv; c = np.hypot(*C); pc = np.arctan2(C[1], C[0])
            lo, hi = max(0.0, c - 7 * dk), c + 7 * dk
            r, wr = _radial(lo, hi, k0, ks)
            if c > 7 * dk:
                dph = 7 * dk / c
                xg, wg = np.polynomial.legendre.leggauss(nang_peak)
                ph = pc + dph * xg; wph = dph * wg
            else:
                ph = np.linspace(0, 2 * np.pi, 4 * nang_peak, endpoint=False)
                wph = np.full(ph.size, 2 * np.pi / ph.size)
            R, P = np.meshgrid(r, ph, indexing='ij')
            Kx, Ky = R * np.cos(P), R * np.sin(P)
            d2 = (Kx - C[0]) ** 2 + (Ky - C[1]) ** 2
            w = amp * np.exp(-0.5 * d2 / dk ** 2) * wr[:, None] * R * wph[None, :]
            t = _terms(spm, Kx, Ky, w)
            for k in acc: acc[k] += t[k]
    acc.update(lam=lam, theta=theta_i, phi=phi_i, pol=pol, R0=spm.R0, kspp=ks, eps=eps)
    acc['Rspec'] = spm.R0 - acc['deficit']
    acc['dA'] = acc['deficit'] - acc['TIS']
    return acc
