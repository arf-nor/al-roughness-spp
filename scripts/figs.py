"""Publication figures."""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
RES = os.path.join(_HERE, '..', 'results')
FIG = os.path.join(_HERE, '..', 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from rough_optics import Surface, eps_al, k_spp

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.direction': 'in', 'ytick.direction': 'in',
                     'axes.labelsize': 8, 'legend.fontsize': 6.5, 'legend.frameon': False,
                     'savefig.dpi': 600, 'mathtext.default': 'regular'})
MM = 1 / 25.4
H, ELL = 0.8, 1.0
CS, CP = '#1f5fa8', '#c8452c'   # s, p colours


def tag(ax, s, x=-0.18, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def fig1():
    surfs = [Surface(1.0, 40, 40, model='kcor', H=H, ell=ELL),
             Surface(1.0, 80, 20, psi=0, model='kcor', H=H, ell=ELL),
             Surface(0.7, 80, 20, psi=0, model='kcor', H=H, ell=ELL, hpp=2.0, Lam=300.0,
                     psi_g=0.0, dk_rel=0.03)]
    titles = ['isotropic', 'anisotropic ($L_u/L_v$ = 4)', 'anisotropic + ripple']
    fig, axs = plt.subplots(2, 3, figsize=(183 * MM, 118 * MM))
    N, dx = 512, 2.0
    for i, s in enumerate(surfs):
        h = s.realization(N, dx, seed=3)
        ax = axs[0, i]
        ext = [0, N * dx / 1000, 0, N * dx / 1000]
        im = ax.imshow(h, extent=ext, cmap='cividis', vmin=-3.5, vmax=3.5, origin='lower')
        ax.set_xlabel('$x$ (µm)'); ax.set_ylabel('$y$ (µm)')
        ax.set_title(f'{titles[i]}\nrms = {h.std():.2f} nm', fontsize=7.5)
        tag(ax, 'abc'[i])
        if i == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('$h$ (nm)')
        # PSD in Q space with sampling contours
        ax = axs[1, i]
        q = np.linspace(-0.16, 0.16, 401)
        QX, QY = np.meshgrid(q, q)
        W = s.psd(QX, QY)
        im2 = ax.imshow(W, extent=[q[0], q[-1], q[0], q[-1]], origin='lower', cmap='magma',
                        norm=LogNorm(vmin=1e-2, vmax=1e4))
        th = np.radians(45.0); t = np.linspace(0, 2 * np.pi, 400)
        for lam, ls in ((193.0, '-'), (121.6, '--')):
            k0 = 2 * np.pi / lam; ks = k_spp(lam, eps_al(lam)).real
            cx = -k0 * np.sin(th)
            ax.plot(cx + k0 * np.cos(t), k0 * np.sin(t), ls, color='w', lw=0.8)
            ax.plot(cx + ks * np.cos(t), ks * np.sin(t), ls, color='#5ce1e6', lw=0.8)
        ax.set_xlim(q[0], q[-1]); ax.set_ylim(q[0], q[-1])
        ax.set_xlabel('$Q_x$ (nm$^{-1}$)'); ax.set_ylabel('$Q_y$ (nm$^{-1}$)')
        tag(ax, 'def'[i])
        if i == 2:
            cb = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label('$W(\\mathbf{Q})$ (nm$^4$)')
    axs[1, 0].text(0.03, 0.04, 'white: radiative disc\ncyan: SPP circle\nsolid 193 nm, dashed 121.6 nm',
                   transform=axs[1, 0].transAxes, color='w', fontsize=5.6, va='bottom')
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    fig.savefig(os.path.join(FIG, 'Fig1.png')); fig.savefig(os.path.join(FIG, 'Fig1.pdf'))


def fig2():
    d = json.load(open(os.path.join(RES, 'res_valid.json')))
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 58 * MM))
    ax = axs[0]
    P = np.array(d['sin']['P']); Pr = d['sin']['Pres']
    cols = {'0.5': '#4c9be8', '1.0': '#1f5fa8', '2.0': '#0b2a55'}
    for a, v in d['sin']['data'].items():
        v = np.array(v)
        ax.plot(P / Pr, v[:, 0], '-', color=cols[a], lw=1.0, label=f'$a$ = {a} nm')
        ax.plot(P / Pr, v[:, 1], 'o', ms=2.2, mfc='none', mew=0.6, color=cols[a])
    ax.axhline(d['sin']['R0'], color='0.5', lw=0.5, ls=':')
    ax.set_xlabel('$\\Lambda/\\Lambda_{\\mathrm{res}}$'); ax.set_ylabel('$R_{\\mathrm{spec}}$ (p)')
    ax.plot([], [], 'o', ms=2.2, mfc='none', color='k', label='rigorous')
    ax.set_ylim(0.5, 0.95); ax.legend(loc='lower right', fontsize=5.8, handlelength=1.4); ax.set_title('sinusoidal grating, 193 nm, $\\theta_i$=20°', fontsize=7)
    tag(ax, 'a', -0.22)
    ax = axs[1]
    rows = d['rand']
    mk = {0.5: 'o', 1.0: 's', 2.0: '^'}
    for r in rows:
        c = CS if r['pol'] == 's' else CP
        ax.loglog(r['rig']['TIS'], r['spm']['TIS'], mk[r['sig']], ms=2.6, mfc='none', mew=0.6, color=c)
        if r['rig']['dA'] > 0:
            ax.loglog(r['rig']['dA'], r['spm']['dA'], mk[r['sig']], ms=2.6, color=c, alpha=0.8)
    lim = [1e-7, 3e-1]; ax.plot(lim, lim, 'k-', lw=0.5); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('rigorous'); ax.set_ylabel('second-order perturbation (SPM2)')
    for s_, m in mk.items():
        ax.plot([], [], m, color='k', mfc='none', ms=2.6, label=f'σ = {s_} nm')
    ax.plot([], [], 's', color='k', ms=2.6, label='filled: ΔA, open: TIS')
    ax.plot([], [], '-', color=CS, label='s'); ax.plot([], [], '-', color=CP, label='p')
    ax.legend(loc='lower right', ncol=1, fontsize=5.8)
    ax.set_title('random 1D profiles, 121.6–532 nm', fontsize=7, loc='right')
    tag(ax, 'b', -0.42)
    ax = axs[2]
    for r in rows:
        if r['pol'] != 'p': continue
        e = (r['spm']['dR'] - r['rig']['dR']) / r['rig']['dR'] * 100
        ax.plot(r['sig'] * 4 * np.pi / r['lam'], e, mk[r['sig']], ms=2.8, color=CP, mfc='none', mew=0.6)
    for r in rows:
        if r['pol'] != 's': continue
        e = (r['spm']['dR'] - r['rig']['dR']) / r['rig']['dR'] * 100
        ax.plot(r['sig'] * 4 * np.pi / r['lam'], e, mk[r['sig']], ms=2.8, color=CS, mfc='none', mew=0.6)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xscale('log')
    ax.set_xticks([0.01, 0.03, 0.1, 0.2]); ax.set_xticklabels(['0.01', '0.03', '0.1', '0.2'])
    ax.minorticks_off()
    ax.set_xlabel('Rayleigh parameter $4\\pi\\sigma/\\lambda$')
    ax.set_ylabel('error in $R_0-R_{\\mathrm{spec}}$ (%)')
    ax.set_title('accuracy of the specular-loss prediction', fontsize=7)
    tag(ax, 'c', -0.22)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG, 'Fig2.png')); fig.savefig(os.path.join(FIG, 'Fig2.pdf'))




LINES = [(121.6, 'Ly-α'), (157.6, 'F$_2$'), (193.0, 'ArF'), (248.0, 'KrF'), (355.0, ''), (532.0, ''), (1064.0, '')]


def _spec():
    d = json.load(open(os.path.join(RES, 'res_spectra.json')))
    out = {}
    for r in d:
        out.setdefault((r['theta'], r['pol']), []).append(r)
    for k in out:
        out[k].sort(key=lambda r: r['lam'])
    return out


def fig3():
    S = _spec()
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM))
    for j, th in enumerate((10.0, 45.0)):
        ax = axs[j]
        for pol, c in (('s', CS), ('p', CP)):
            r = S[(th, pol)]
            lam = np.array([x['lam'] for x in r])
            ax.loglog(lam, [x['TIS'] for x in r], '--', color=c, lw=1.0)
            ax.loglog(lam, [max(x['dA'], 1e-9) for x in r], '-', color=c, lw=1.2)
            ax.loglog(lam, [x['deficit'] for x in r], ':', color=c, lw=1.0)
        lamd = np.geomspace(112, 1100, 200)
        R0u = np.interp(lamd, lam, [0.5 * (a['R0'] + b['R0']) for a, b in zip(S[(th, 's')], S[(th, 'p')])])
        ax.loglog(lamd, R0u * (4 * np.pi * 1.0 * np.cos(np.radians(th)) / lamd) ** 2, '-', color='0.6', lw=0.8)
        for L, n in LINES[:4]:
            ax.axvline(L, color='0.85', lw=0.5, zorder=0)
        ax.set_xlim(110, 1100); ax.set_ylim(1e-6, 1e-1)
        ax.set_xticks([120, 200, 300, 500, 1000]); ax.set_xticklabels(['120', '200', '300', '500', '1000']); ax.minorticks_off()
        ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('loss from specular beam')
        ax.set_title(f'$\\theta_i$ = {th:.0f}°', fontsize=7.5)
        tag(ax, 'ab'[j])
    ax = axs[0]
    ax.plot([], [], '--', color='k', label='TIS (scatter)')
    ax.plot([], [], '-', color='k', label='ΔA (absorption)')
    ax.plot([], [], ':', color='k', label='$R_0-R_\\mathrm{spec}$ (total)')
    ax.plot([], [], '-', color='0.6', label='Davies estimate')
    ax.plot([], [], 's', color=CS, label='s'); ax.plot([], [], 's', color=CP, label='p')
    ax.legend(loc='lower left', fontsize=5.6, ncol=2)
    ax = axs[2]
    for th, ls in ((10.0, '-'), (45.0, '--')):
        rs, rp = S[(th, 's')], S[(th, 'p')]
        lam = np.array([x['lam'] for x in rs])
        tis = np.array([(a['TIS'] + b['TIS']) / 2 for a, b in zip(rs, rp)])
        dA = np.array([(a['dA'] + b['dA']) / 2 for a, b in zip(rs, rp)])
        dav = np.array([(a['R0'] + b['R0']) / 2 for a, b in zip(rs, rp)]) * (4 * np.pi * np.cos(np.radians(th)) / lam) ** 2
        ax.semilogx(lam, dA / tis, ls, color='k', lw=1.1, label=f'ΔA/TIS, {th:.0f}°')
        ax.semilogx(lam, (tis + dA) / dav, ls, color='#7a3fb0', lw=1.0, label=f'total/Davies, {th:.0f}°')
    ax.axhline(1, color='0.6', lw=0.5)
    for L, n in LINES[:4]:
        ax.axvline(L, color='0.85', lw=0.5, zorder=0)
    ax.set_xlim(110, 1100); ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('ratio (unpolarized)')
    ax.set_xticks([120, 200, 300, 500, 1000]); ax.set_xticklabels(['120', '200', '300', '500', '1000']); ax.minorticks_off()
    ax.legend(loc='upper center', fontsize=5.6)
    tag(ax, 'c')
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, 'Fig3.png')); fig.savefig(os.path.join(FIG, 'Fig3.pdf'))


def fig4():
    z = np.load(os.path.join(RES, 'res_corrmap.npz'))
    lams, Ls, res = z['lams'], z['Ls'], z['res']
    tis = res[..., 0].mean(-1); dA = res[..., 1].mean(-1)
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 60 * MM))
    ax = axs[0]
    im = ax.pcolormesh(lams, Ls, np.clip(dA / tis, 1e-2, 1e2), norm=LogNorm(1e-2, 1e2), cmap='RdBu_r', shading='gouraud')
    cs = ax.contour(lams, Ls, dA / tis, levels=[1], colors='k', linewidths=0.8)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('correlation length $L$ (nm)')
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label('ΔA / TIS')
    ax.set_xticks([120, 160, 200, 300, 400]); ax.set_xticklabels(['120', '160', '200', '300', '400']); ax.minorticks_off()
    tag(ax, 'a', -0.25)
    ax = axs[1]
    tot = tis + dA
    im = ax.pcolormesh(lams, Ls, tot, norm=LogNorm(1e-4, 1e-1), cmap='viridis', shading='gouraud')
    ax.contour(lams, Ls, tot, levels=[1e-3, 1e-2], colors='w', linewidths=0.6)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('correlation length $L$ (nm)')
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label('$(R_0-R_\\mathrm{spec})/\\sigma^2$ (nm$^{-2}$)')
    ax.set_xticks([120, 160, 200, 300, 400]); ax.set_xticklabels(['120', '160', '200', '300', '400']); ax.minorticks_off()
    tag(ax, 'b', -0.25)
    ax = axs[2]
    for lam0, c in ((121.6, '#6a1b9a'), (157.6, '#1565c0'), (193.0, '#2e7d32'), (248.0, '#ef6c00')):
        j = np.argmin(abs(lams - lam0))
        smax = np.sqrt(0.01 / tot[:, j])
        smax_tis = np.sqrt(0.01 / tis[:, j])
        ax.loglog(Ls, smax, '-', color=c, lw=1.1, label=f'{lams[j]:.0f} nm')
        ax.loglog(Ls, smax_tis, '--', color=c, lw=0.8)
        R0 = res[:, j, :, 2].mean()
        ax.axhline(np.sqrt(0.01 / (R0 * (4 * np.pi * np.cos(np.radians(10)) / lams[j]) ** 2)), color=c, lw=0.5, ls=':')
    ax.set_xlabel('correlation length $L$ (nm)'); ax.set_ylabel('$\\sigma_\\mathrm{max}$ for 1% loss (nm)')
    ax.plot([], [], 'k-', label='full budget'); ax.plot([], [], 'k--', label='TIS only'); ax.plot([], [], 'k:', label='Davies')
    ax.legend(fontsize=5.6, loc='lower right', ncol=2)
    tag(ax, 'c', -0.25)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG, 'Fig4.png')); fig.savefig(os.path.join(FIG, 'Fig4.pdf'))


def fig5():
    d = json.load(open(os.path.join(RES, 'res_azimuth.json')))
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 60 * MM))
    for j, lam in enumerate((121.6, 193.0)):
        ax = axs[j]
        for pol, c in (('s', CS), ('p', CP)):
            r = sorted([x for x in d if x['lam'] == lam and x['pol'] == pol], key=lambda x: x['psi'] if 'psi' in x else 0)
            psi = np.arange(0, 181, 10.0)
            ax.plot(psi, [x['TIS'] * 1e3 for x in r], '--o', ms=2, color=c, lw=0.9)
            ax.plot(psi, [x['dA'] * 1e3 for x in r], '-s', ms=2, color=c, lw=1.1)
        ax.set_xlabel('texture orientation ψ (deg)'); ax.set_ylabel('loss (10$^{-3}$)')
        ax.set_xticks([0, 45, 90, 135, 180]); ax.set_title(f'{lam} nm, $\\theta_i$ = 45°', fontsize=7.5)
        tag(ax, 'ab'[j], -0.2)
    axs[0].plot([], [], 'k--', label='TIS'); axs[0].plot([], [], 'k-', label='ΔA')
    axs[0].plot([], [], 's', color=CS, label='s'); axs[0].plot([], [], 's', color=CP, label='p')
    axs[0].legend(fontsize=6)
    ax = axs[2]
    for lam, ls in ((121.6, '-'), (193.0, '--')):
        psi = np.arange(0, 181, 10.0)
        rs = [x for x in d if x['lam'] == lam and x['pol'] == 's']
        rp = [x for x in d if x['lam'] == lam and x['pol'] == 'p']
        ax.plot(psi, [b['deficit'] / a['deficit'] for a, b in zip(rs, rp)], ls, color='k', lw=1.1, label=f'{lam} nm')
    ax.set_xlabel('texture orientation ψ (deg)'); ax.set_ylabel('specular-loss ratio p/s')
    ax.set_xticks([0, 45, 90, 135, 180]); ax.legend(fontsize=6)
    tag(ax, 'c', -0.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, 'Fig5.png')); fig.savefig(os.path.join(FIG, 'Fig5.pdf'))


def _res_curves(ax, th, psig, lam_range):
    lam = np.linspace(*lam_range, 400)
    eps = eps_al(lam); ks = np.real(np.sqrt(eps / (eps + 1)))   # in units of k0
    st = np.sin(np.radians(th)); c, s = np.cos(np.radians(psig)), np.sin(np.radians(psig))
    # |st x + sg*(lam/Lam)(c,s)| = ks  -> solve for g = lam/Lam
    for sg in (1, -1):
        # g^2 + 2 sg st c g + st^2 - ks^2 = 0
        b = 2 * sg * st * c; cc = st ** 2 - ks ** 2
        disc = b ** 2 - 4 * cc
        for root in (1, -1):
            g = (-b + root * np.sqrt(np.maximum(disc, 0))) / 2
            ok = (g > 0) & (disc > 0)
            Lam = lam / np.where(ok, g, np.nan)
            ax.plot(lam, Lam, color='w', lw=0.6, ls=':')


def fig6():
    z = np.load(os.path.join(RES, 'res_ripple.npz'), allow_pickle=True)
    lams, Lams, res, cases, th = z['lams'], z['Lams'], z['res'], z['cases'], float(z['th'])
    fig = plt.figure(figsize=(183 * MM, 120 * MM))
    W, Hh = 0.215, 0.36
    pos = [(0.085, 0.585), (0.315, 0.585), (0.085, 0.10), (0.315, 0.10)]
    for c, (psig, pol) in enumerate(cases):
        ax = fig.add_axes([pos[c][0], pos[c][1], W, Hh])
        v = np.clip(res[c, :, :, 1], 1e-6, None)
        im = ax.pcolormesh(lams, Lams, v, norm=LogNorm(1e-5, 1e-2), cmap='inferno', shading='gouraud')
        _res_curves(ax, th, float(psig), (lams[0], lams[-1]))
        ax.set_xlim(lams[0], lams[-1]); ax.set_ylim(Lams[0], Lams[-1])
        ax.set_xlabel('wavelength (nm)')
        if c % 2 == 0: ax.set_ylabel('ripple period Λ (nm)')
        else: ax.set_yticklabels([])
        ax.set_title(f'{pol} polarization, ψ$_g$ = {float(psig):.0f}°', fontsize=7.5)
        tag(ax, 'abcd'[c], -0.08 if c % 2 else -0.36)
    cax = fig.add_axes([0.538, 0.10, 0.011, 0.845])
    cb = fig.colorbar(im, cax=cax); cb.set_label('ΔA for $h_{pp}$ = 1 nm ($\\theta_i$ = 30°)')
    d = json.load(open(os.path.join(RES, 'res_orient.json'))); ps = np.array(d['psis'])
    for k, (key, lab) in enumerate((('532.0', '532 nm, Λ = 700 nm'), ('193.0', '193 nm, Λ = 260 nm'))):
        ax = fig.add_axes([0.74, [0.585, 0.10][k], 0.25, Hh])
        for pol, c in (('s', CS), ('p', CP)):
            v = np.array(d['data'][f'{key}_{pol}'])
            ax.plot(ps, v[:, 1] * 1e3, '-', color=c, lw=1.1, label=f'ΔA, {pol}')
            ax.plot(ps, v[:, 0] * 1e3, '--', color=c, lw=0.8, label=f'TIS, {pol}')
        ax.set_xticks([0, 45, 90, 135, 180]); ax.set_xlabel('ripple orientation ψ$_g$ (deg)')
        ax.set_ylabel('loss (10$^{-3}$)'); ax.set_title(lab, fontsize=7.5)
        if k == 0: ax.legend(fontsize=5.6, loc='upper left')
        tag(ax, 'ef'[k], -0.28)
    fig.savefig(os.path.join(FIG, 'Fig6.png')); fig.savefig(os.path.join(FIG, 'Fig6.pdf'))


if __name__ == '__main__':
    for f in sys.argv[1:]:
        globals()[f]()
