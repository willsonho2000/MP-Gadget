#!/usr/bin/env python3
"""Baryon-to-CDM power ratio P_b/P_c of grid_<set> and mass_<set> at z = 9 vs linear theory.

--set big (250 Mpc/h, default) or small (25 Mpc/h).

P_b (gas, type 0) and P_c (DM, type 1) are measured from PART_001 (a = 0.1),
each species weighted by its Mass block, CIC on an NMESH^3 mesh with the window
deconvolved and no shot-noise subtraction (see plot_big_power.py). The gas-DM
cross spectrum gives r = P_bc / sqrt(P_b P_c). Cached in <run>/pk_species_PART_001.npz.

Theory is the CAMB linear (delta_b / delta_c)^2 at the snapshot redshift (same
cosmology as plot_big_power.py; the nCDM T(k) multiplies both species and
cancels). The CLASS ratio at z = 99 (class_tk_99.dat, the IC input) is shown
for reference.

    python plot_big_pb_pc.py [--set big|small] [--nmesh 512] [-o <set>_pb_pc.png]
"""
import argparse
import os

import bigfile
import camb
import matplotlib.pyplot as plt
import numpy as np

from plot_big_power import (AS, GRID, H, HERE, INK, INK2, NS, OB, OM, cic_paint, log_rebin,
                            run_set, snapshot_geometry)

SNAP = "PART_001"


def species_spectra(run, nmesh, chunk=4_000_000):
    """k [h/Mpc], P_bb, P_cc, P_bc [(Mpc/h)^3], modes, a. Gas = type 0, DM = type 1."""
    cache = os.path.join(HERE, run, f"pk_species_{SNAP}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if int(d["nmesh"]) == nmesh:
            return d["k"], d["pbb"], d["pcc"], d["pbc"], d["n"], float(d["a"])
    f = bigfile.File(os.path.join(HERE, run, SNAP))
    at = f["Header"].attrs
    box = float(at["BoxSize"][0])
    a = float(at["Time"][0])
    kf = np.fft.fftfreq(nmesh, 1 / nmesh)
    kz = np.fft.rfftfreq(nmesh, 1 / nmesh)
    w = np.sinc(kf / nmesh) ** 2
    wz = np.sinc(kz / nmesh) ** 2
    window = w[:, None, None] * w[None, :, None] * wz[None, None, :]
    dks = {}
    for pt in (0, 1):
        rho = np.zeros((nmesh,) * 3)
        npart = f[f"{pt}/Position"].size
        for s in range(0, npart, chunk):
            e = min(s + chunk, npart)
            cic_paint(rho, f[f"{pt}/Position"][s:e], f[f"{pt}/Mass"][s:e].astype("f8"), box)
        rho /= rho.mean()
        rho -= 1
        dk = np.fft.rfftn(rho)
        del rho
        dk /= nmesh**3 * window
        dks[pt] = dk.astype(np.complex64)
        del dk
        print(f"  {run}: type {pt} done")
    kmag = np.sqrt(kf[:, None, None] ** 2 + kf[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wt = np.broadcast_to(np.where((kz > 0) & (kz < nmesh / 2), 2.0, 1.0), kmag.shape).ravel()
    edges = np.arange(0.5, nmesh // 2 + 1, 1.0)
    ib = np.digitize(kmag.ravel(), edges)
    nb = len(edges) + 1

    def binned(x):
        return np.bincount(ib, (x.ravel().astype("f8")) * wt, nb)[1:-1]

    cnt = binned(np.ones_like(kmag))
    ksum = binned(kmag)
    pbb = binned(np.abs(dks[0]) ** 2)
    pcc = binned(np.abs(dks[1]) ** 2)
    pbc = binned((dks[0] * np.conj(dks[1])).real)
    ok = cnt > 0
    box_mpc = box / 1e3
    norm = box_mpc**3 / cnt[ok]
    out = dict(k=ksum[ok] / cnt[ok] * 2 * np.pi / box_mpc, pbb=pbb[ok] * norm,
               pcc=pcc[ok] * norm, pbc=pbc[ok] * norm, n=cnt[ok], a=a, nmesh=nmesh)
    np.savez(cache, **out)
    return out["k"], out["pbb"], out["pcc"], out["pbc"], out["n"], a


def camb_ratio(z, kmax=20):
    pars = camb.set_params(H0=100 * H, ombh2=OB * H**2, omch2=(OM - OB) * H**2,
                           mnu=0, num_massive_neutrinos=0, nnu=3.046, TCMB=2.7255,
                           As=AS, ns=NS, tau=0.054)
    pars.set_matter_power(redshifts=[z], kmax=kmax * H)
    tr = camb.get_transfer_functions(pars).get_matter_transfer_data()
    k = tr.transfer_data[camb.model.Transfer_kh - 1, :, 0]
    tb = tr.transfer_data[camb.model.Transfer_b - 1, :, 0]
    tc = tr.transfer_data[camb.model.Transfer_cdm - 1, :, 0]
    return k, (tb / tc) ** 2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="big", help="run set: big or small (default big)")
    ap.add_argument("--nmesh", type=int, default=512)
    ap.add_argument("-o", "--output", help="default <set>_pb_pc.png")
    args = ap.parse_args()
    RUNS = run_set(args.set)
    grid, mass = f"grid_{args.set}", f"mass_{args.set}"
    output = args.output or os.path.join(HERE, f"{args.set}_pb_pc.png")
    box, ngrid = snapshot_geometry(grid)
    knyq = np.pi * ngrid / box

    meas = {r: species_spectra(r, args.nmesh) for r in RUNS}
    z = round(1 / meas[grid][5] - 1, 6)
    kt, rt = camb_ratio(z, kmax=4 * knyq)
    kc, db, dc = np.loadtxt(os.path.join(HERE, "class_tk_99.dat"), usecols=(0, 2, 3), unpack=True)

    def theory(k):
        return np.interp(np.log(k), np.log(kt), rt)

    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax, axr, axc) = plt.subplots(3, 1, figsize=(7.5, 9), sharex=True,
                                       gridspec_kw=dict(height_ratios=[2.2, 1, 1]),
                                       constrained_layout=True)
    ax.semilogx(kt, rt, "--", color=INK, lw=1.4, label=f"CAMB linear, z = {z:g}")
    ax.semilogx(kc, (db / dc) ** 2, ":", color=INK2, lw=1.4, label="CLASS IC input, z = 99")

    print(f"P_b/P_c at z = {z:g} ({SNAP})")
    binned = {}
    for run, (k, pbb, pcc, pbc, n, _) in meas.items():
        kb, rb, _ = log_rebin(k, pbb / pcc, n)
        _, cb, _ = log_rebin(k, pbc / np.sqrt(pbb * pcc), n)
        binned[run] = (kb, rb)
        lw = 2 if run == grid else 1.4
        ax.semilogx(kb, rb, "-", color=RUNS[run], lw=lw, label=run)
        axr.semilogx(kb, rb / theory(kb), "-", color=RUNS[run], lw=lw)
        axc.semilogx(kb, cb, "-", color=RUNS[run], lw=lw)
        q = rb / theory(kb)
        sel = lambda lo, hi: (kb > lo) & (kb < hi)
        edges = np.array([0, 0.06, 0.3, 0.6, 1.0]) * knyq
        bands = "  ".join(f"{lo:.3g}-{hi:.3g}: {q[sel(lo, hi)].mean():.3f}"
                          for lo, hi in zip(edges[:-1], edges[1:]))
        print(f"  {run:9s} sim/theory by k band: {bands};  "
              f"r(k={0.3 * knyq:.3g}) = {np.interp(0.3 * knyq, kb, cb):.4f}, "
              f"r(k={0.93 * knyq:.3g}) = {np.interp(0.93 * knyq, kb, cb):.3f}")
    (kg, rg), (_, rm) = binned[grid], binned[mass]
    m = kg < knyq
    print(f"  {mass} / {grid} (k < k_Nyq): mean {np.mean(rm[m] / rg[m]):.4f}, "
          f"max |diff| {np.max(np.abs(rm[m] / rg[m] - 1)):.4f}")
    print("  CAMB (T_b/T_c)^2 at k = " + ", ".join(
        f"{kk:.3g}: {theory(kk):.4f}" for kk in (knyq / 10, knyq / 3, knyq)))

    for a_ in (ax, axr, axc):
        a_.axvline(knyq, color=INK2, lw=0.8, ls="-.")
        a_.grid(color=GRID, lw=0.6)
        a_.set_axisbelow(True)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(r"$P_b / P_c$")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"Baryon / CDM power at z = {z:g}: {' vs '.join(RUNS)} vs linear theory\n"
                 f"{box:g} Mpc/h, {SNAP}, CIC {args.nmesh}³ per species, no shot-noise subtraction\n"
                 f"dash-dot = particle Nyquist {knyq:.2f} h/Mpc", loc="left", fontsize=10.5)
    axr.axhline(1, color=INK2, lw=1)
    axr.axhspan(0.95, 1.05, color=GRID, lw=0, zorder=0)
    axr.set_ylim(0.6, 1.4)
    axr.set_ylabel("sim / CAMB")
    axc.axhline(1, color=INK2, lw=1)
    axc.set_ylim(0.8, 1.02)
    axc.set_ylabel(r"$r_{bc} = P_{bc}/\sqrt{P_b P_c}$")
    axc.set_xlabel(r"$k\ \ [h\,\mathrm{Mpc}^{-1}]$")
    axc.set_xlim(0.8 * 2 * np.pi / box, 3.2 * knyq)
    fig.savefig(output, dpi=150)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
