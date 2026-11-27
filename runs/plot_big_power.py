#!/usr/bin/env python3
"""Total-matter power spectrum of grid_<set> and mass_<set> against linear theory.

--set big (250 Mpc/h, default) or small (25 Mpc/h); box and particle grid come
from the snapshot header.

Measured at z = 9 from the PART_001 snapshot (a = 0.1): gas + DM + stars + BHs
weighted by their Mass block, CIC on an NMESH^3 mesh, window deconvolved.
Results are cached in <run>/pk_PART_001.npz.

Poisson shot noise is not subtracted: at z = 9 the particles are still close to
their (sub-Poisson) IC arrangement, so subtracting V/N would overcorrect.
MP-Gadget's on-the-fly PM spectrum (powerspectrum-0.1000.txt) is shown as thin
lines, as a cross-check.

Theory is CAMB linear (As = 1.82e-9, ns = 0.964, which reproduces
class_pk_99.dat to 0.1%) times the nCDM T(k)^2 that made WDM_pk_99.dat.

    python plot_big_power.py [--set big|small] [--nmesh 512] [-o <set>_power.png]
"""
import argparse
import os

import bigfile
import camb
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"grid": "#2a78d6", "mass": "#eb6834", "glass": "#1baf7a"}


def run_set(name):
    """{run directory: colour} for grid_<name>, mass_<name> and glass_<name> (if present)."""
    return {f"{kind}_{name}": c for kind, c in COLORS.items()
            if os.path.isdir(os.path.join(HERE, f"{kind}_{name}", "PART_001"))}


def snapshot_geometry(run, snapname="PART_001"):
    """Box [Mpc/h] and particles per side of one species, from the snapshot header."""
    at = bigfile.File(os.path.join(HERE, run, snapname))["Header"].attrs
    return float(at["BoxSize"][0]) / 1e3, round(float(max(at["TotNumPart"])) ** (1 / 3))
H, OM, OB = 0.669, 0.3209, 0.0494
AS, NS = 1.82e-9, 0.964
WDM = (0.02, 2.2, -4.5)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def wdm_t2(k):
    a, b, g = WDM
    return ((1 + (a * k) ** b) ** g) ** 2


def camb_spectra(zs, kmin, kmax):
    pars = camb.set_params(H0=100 * H, ombh2=OB * H**2, omch2=(OM - OB) * H**2,
                           mnu=0, num_massive_neutrinos=0, nnu=3.046, TCMB=2.7255,
                           As=AS, ns=NS, tau=0.054)
    pars.set_matter_power(redshifts=sorted(zs, reverse=True), kmax=1.5 * kmax * H)
    res = camb.get_results(pars)
    k, z, plin = res.get_matter_power_spectrum(minkh=kmin, maxkh=kmax, npoints=400)
    z = list(np.round(z, 6))
    return k, {zz: plin[i] * wdm_t2(k) for i, zz in enumerate(z)}


def log_rebin(k, p, n, nbins=45):
    edges = np.logspace(np.log10(k.min()), np.log10(k.max() * 1.0001), nbins + 1)
    i = np.digitize(k, edges) - 1
    ns = np.bincount(i, n, nbins)
    ok = ns > 0
    return (np.bincount(i, n * k, nbins)[ok] / ns[ok],
            np.bincount(i, n * p, nbins)[ok] / ns[ok], ns[ok])


def read_gadget_pk(run):
    path = os.path.join(HERE, run, "powerspectrum-0.1000.txt")
    k, p, n, _ = np.loadtxt(path, unpack=True)
    return k, p, n


def cic_paint(rho, pos, mass, box):
    nm = rho.shape[0]
    x = (pos / box * nm) % nm
    i0 = np.floor(x).astype(np.int64)
    d = x - i0
    flat = rho.reshape(-1)
    for ox in (0, 1):
        wx = d[:, 0] if ox else 1 - d[:, 0]
        ix = (i0[:, 0] + ox) % nm
        for oy in (0, 1):
            wy = d[:, 1] if oy else 1 - d[:, 1]
            iy = (i0[:, 1] + oy) % nm
            for oz in (0, 1):
                wz = d[:, 2] if oz else 1 - d[:, 2]
                iz = (i0[:, 2] + oz) % nm
                flat += np.bincount((ix * nm + iy) * nm + iz, mass * wx * wy * wz,
                                    minlength=nm**3)


def measure_snapshot(run, snapname, nmesh, chunk=4_000_000):
    """Raw (no shot-noise subtraction) P(k) of a snapshot: k, P, modes, a, shot noise."""
    snap = os.path.join(HERE, run, snapname)
    cache = os.path.join(HERE, run, f"pk_{snapname}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if int(d["nmesh"]) == nmesh and "shells" in d:
            return d["k"], d["p"], d["n"], float(d["a"]), float(d["shot"])
    f = bigfile.File(snap)
    at = f["Header"].attrs
    box = float(at["BoxSize"][0])
    a = float(at["Time"][0])
    mtab = np.asarray(at["MassTable"])
    rho = np.zeros((nmesh,) * 3)
    msum = m2sum = 0.0
    for pt in range(6):
        if f"{pt}/Position" not in f.blocks:
            continue
        npart = f[f"{pt}/Position"].size
        has_mass = f"{pt}/Mass" in f.blocks
        for s in range(0, npart, chunk):
            e = min(s + chunk, npart)
            pos = f[f"{pt}/Position"][s:e]
            m = f[f"{pt}/Mass"][s:e].astype("f8") if has_mass else np.full(e - s, mtab[pt])
            cic_paint(rho, pos, m, box)
            msum += m.sum()
            m2sum += (m**2).sum()
        print(f"  {run}: painted {npart} type-{pt} particles")
    rho /= rho.mean()
    rho -= 1
    dk = np.fft.rfftn(rho)
    del rho
    dk /= nmesh**3
    kf = np.fft.fftfreq(nmesh, 1 / nmesh)
    kz = np.fft.rfftfreq(nmesh, 1 / nmesh)
    # CIC window, deconvolved per axis
    w = np.sinc(kf / nmesh) ** 2
    wz = np.sinc(kz / nmesh) ** 2
    pk = np.abs(dk) ** 2
    del dk
    pk /= (w[:, None, None] * w[None, :, None] * wz[None, None, :]) ** 2
    # One bin per exact |k|^2 shell, as MP-Gadget does, so theory can be taken at the
    # shell's |k|: averaging a steep P(k) over a wider bin biases it high at low k.
    k2 = np.rint(kf[:, None, None] ** 2 + kf[None, :, None] ** 2
                 + kz[None, None, :] ** 2).astype(np.int64).ravel()
    wt = np.broadcast_to(np.where((kz > 0) & (kz < nmesh / 2), 2.0, 1.0), pk.shape).ravel()
    nb = (nmesh // 2) ** 2 + 1
    use = (k2 > 0) & (k2 < nb)
    cnt = np.bincount(k2[use], wt[use], nb)
    psum = np.bincount(k2[use], pk.ravel()[use] * wt[use], nb)
    ok = cnt > 0
    box_mpc = box / 1e3  # kpc/h -> Mpc/h
    k = np.sqrt(np.arange(nb))[ok] * 2 * np.pi / box_mpc
    p = psum[ok] / cnt[ok] * box_mpc**3
    shot = box_mpc**3 * m2sum / msum**2  # mass-weighted Poisson noise
    np.savez(cache, k=k, p=p, n=cnt[ok], a=a, shot=shot, nmesh=nmesh, shells=1)
    return k, p, cnt[ok], a, shot


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="big", help="run set: big or small (default big)")
    ap.add_argument("--nmesh", type=int, default=512)
    ap.add_argument("-o", "--output", help="default <set>_power.png")
    args = ap.parse_args()
    RUNS = run_set(args.set)
    grid, mass = f"grid_{args.set}", f"mass_{args.set}"
    output = args.output or os.path.join(HERE, f"{args.set}_power.png")
    box, ngrid = snapshot_geometry(grid)
    knyq = np.pi * ngrid / box
    kfund = 2 * np.pi / box

    gadget = {r: read_gadget_pk(r) for r in RUNS
              if os.path.exists(os.path.join(HERE, r, "powerspectrum-0.1000.txt"))}
    snap = {r: measure_snapshot(r, "PART_001", args.nmesh) for r in RUNS}
    z = round(1 / snap[grid][3] - 1, 6)
    k_th, plin = camb_spectra([99.0, z], 0.01, 4 * knyq)

    # sanity: CAMB at z=99 vs the tabulated IC input
    kin, pin = np.loadtxt(os.path.join(HERE, "WDM_pk_99.dat"), unpack=True)
    sel = (k_th > 0.02) & (k_th < 8)
    r99 = plin[99.0][sel] / np.exp(np.interp(np.log(k_th[sel]), np.log(kin), np.log(pin)))
    print(f"CAMB(z=99) / WDM_pk_99.dat: {r99.min():.4f} - {r99.max():.4f}")

    def theory(k):
        return np.exp(np.interp(np.log(k), np.log(k_th), np.log(plin[z])))

    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True,
                                  gridspec_kw=dict(height_ratios=[2.2, 1]),
                                  constrained_layout=True)

    ax.loglog(k_th, plin[z], "--", color=INK, lw=1.4, label="CAMB linear × $T_\\mathrm{WDM}^2$")
    print(f"\nz = {z:g} (PART_001)")
    pmin, rmax = np.inf, 1.0
    for run, (k, p, n, _, _) in snap.items():
        kb, pb, _ = log_rebin(k, p, n)
        lw = 2 if run == grid else 1.4
        ax.loglog(kb, pb, "-", color=RUNS[run], lw=lw, label=run)
        # ratio per exact shell, then rebinned (see measure_snapshot)
        _, ratio, _ = log_rebin(k, p / theory(k), n)
        pmin = min(pmin, pb.min())
        rmax = max(rmax, ratio[kb < knyq].max())
        axr.semilogx(kb, ratio, "-", color=RUNS[run], lw=lw)
        lo = kb < 0.06 * knyq
        k1, k3 = 0.3 * knyq, 0.93 * knyq
        print(f"  {run:9s} P/P_lin  k < {0.06 * knyq:.3g}: {ratio[lo].mean():.3f};  "
              f"k = {k1:.3g}: {np.interp(k1, kb, ratio):.3f};  "
              f"k = {k3:.3g}: {np.interp(k3, kb, ratio):.3f}")
    for run, (k, p, n) in gadget.items():
        kb, pb, _ = log_rebin(k, p, n)
        lab = "PM on-the-fly (powerspectrum-0.1000.txt)" if run == grid else None
        ax.loglog(kb, pb, "-", color=RUNS[run], lw=0.8, alpha=0.6, label=lab)
        axr.semilogx(kb, log_rebin(k, p / theory(k), n)[1], "-", color=RUNS[run], lw=0.8,
                     alpha=0.6)
        ks, ps = snap[run][:2]
        m = (k > 1.2 * kfund) & (k < 0.6 * knyq)
        rr = np.interp(k[m], ks, ps) / p[m]
        print(f"  {run:9s} snapshot / PM file, k < {0.6 * knyq:.3g}: mean {rr.mean():.4f}, "
              f"(single shells scatter; see plot)")
    print(f"  Poisson V/N (not subtracted): {snap[grid][4]:.3g} (Mpc/h)^3")
    kg, pg, _ = log_rebin(*snap[grid][:3])
    pm = log_rebin(*snap[mass][:3])[1]
    m = kg < knyq
    print(f"  {mass} / {grid} (k < k_Nyq): mean {np.mean(pm[m] / pg[m]):.4f}, "
          f"max |diff| {np.max(np.abs(pm[m] / pg[m] - 1)):.4f}")

    for a_ in (ax, axr):
        a_.axvline(knyq, color=INK2, lw=0.8, ls="-.")
        a_.grid(color=GRID, lw=0.6)
        a_.set_axisbelow(True)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    axr.axhline(1, color=INK2, lw=1)
    axr.axhspan(0.95, 1.05, color=GRID, lw=0, zorder=0)
    if rmax < 1.5:
        axr.set_ylim(0.6, 1.6)
    else:  # non-linear growth well above linear: log axis up to the Nyquist value
        axr.set_yscale("log")
        axr.set_ylim(0.5, 1.5 * rmax)
    ax.set_ylim(0.1 * pmin, None)
    axr.set_xlabel(r"$k\ \ [h\,\mathrm{Mpc}^{-1}]$")
    axr.set_ylabel(r"$P_\mathrm{sim} / P_\mathrm{lin}$")
    ax.set_xlim(0.8 * kfund, 3.2 * knyq)
    ax.set_ylabel(r"$P(k)\ \ [(h^{-1}\mathrm{Mpc})^3]$")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"Total matter P(k) at z = {z:g}: {grid} vs {mass} vs linear theory\n"
                 f"{box:g} Mpc/h, 2×{ngrid}³, PART_001, CIC {args.nmesh}³, no shot-noise subtraction\n"
                 f"dash-dot = particle Nyquist {knyq:.2f} h/Mpc",
                 loc="left", fontsize=10.5)
    fig.savefig(output, dpi=150)
    print(f"\nsaved {output}")


if __name__ == "__main__":
    main()
