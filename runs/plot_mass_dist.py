#!/usr/bin/env python3
"""Particle-mass distribution of a mass-perturbed run's snapshot vs its IC.

For each species, histogram m / <m> - 1 of the particles in <run>/PART_001, where
<m> is the header MassTable. For comparison, rebuild the masses the IC was given
(pygenic, PerturbMass = 1) from <run>/paramfile.genicpy:
    m_gas = <m_gas> (1 + f_c delta_bc),  m_cdm = <m_cdm> (1 - f_b delta_bc)
with delta_bc = delta_b - delta_cdm at z_IC on the unperturbed grid. The rebuilt
IC masses are cached in <run>/ic_mass_expected.npz.

    python plot_mass_dist.py [--run mass_big] [--snap PART_001] [-o <run>_mass_dist.png]
"""
import argparse
import contextlib
import os
import sys

import bigfile
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "genic"))

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPECIES = {0: ("Gas", "#eb6834"), 1: ("Dark matter", "#2a78d6")}


@contextlib.contextmanager
def cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def expected_ic_perturbation(rundir):
    """{ptype: m/<m> - 1} the IC generator assigned, rebuilt from the run's paramfile."""
    cache = os.path.join(rundir, "ic_mass_expected.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {0: d["gas"], 1: d["cdm"]}
    from pygenic import zeldovich
    from pygenic.cosmology import Cosmology
    from pygenic.params import read_parameterfile
    from pygenic.power import PowerSpectrum

    with cwd(rundir):  # the paramfile names its tables relative to the run directory
        config, cp = read_parameterfile("paramfile.genicpy", verbose=False)
        if not config.PerturbMass:
            raise SystemExit(f"{rundir}: paramfile.genicpy does not set PerturbMass = 1")
        cosmo = Cosmology(cp, config.TimeIC, config.UnitLength_in_cm, config.UnitMass_in_g,
                          config.UnitVelocity_in_cm_per_s)
        power = PowerSpectrum(config.TimeIC, config.UnitLength_in_cm, cosmo, config.PowerP)
    box = config.BoxSize
    # Same unperturbed grids as pygenic.main.generate
    meanspacing = box / max(config.Ngrid, config.NgridGas)
    fc = (cosmo.Omega0 - cosmo.OmegaBaryon) / cosmo.Omega0
    fb = 1 - fc
    shift_gas, shift_dm = -0.5 * fc * meanspacing, 0.5 * fb * meanspacing
    if config.PrePosGridCenter:
        shift_gas += 0.5 * meanspacing
        shift_dm += 0.5 * meanspacing
    disp = zeldovich.DisplacementField(config.Nmesh, box, config.Seed, config.UnitaryAmplitude)
    cdm = -fb * disp.density_difference(zeldovich.grid_positions(config.Ngrid, box, shift_dm),
                                        power, config.Ngrid)
    gas = fc * disp.density_difference(zeldovich.grid_positions(config.NgridGas, box, shift_gas),
                                       power, config.NgridGas)
    out = {0: gas.astype("f4"), 1: cdm.astype("f4")}
    np.savez(cache, gas=out[0], cdm=out[1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="mass_big")
    ap.add_argument("--snap", default="PART_001")
    ap.add_argument("--bins", type=int, default=200)
    ap.add_argument("-o", "--output")
    args = ap.parse_args()
    rundir = os.path.join(HERE, args.run)
    output = args.output or os.path.join(HERE, f"{args.run}_mass_dist.png")

    f = bigfile.File(os.path.join(rundir, args.snap))
    at = f["Header"].attrs
    mtab = np.asarray(at["MassTable"])
    a = float(at["Time"][0])
    snap = {pt: 100 * (f[f"{pt}/Mass"][:].astype("f8") / mtab[pt] - 1) for pt in SPECIES}
    ic = {pt: 100 * v.astype("f8") for pt, v in expected_ic_perturbation(rundir).items()}

    print(f"{args.run}/{args.snap} (z = {1 / a - 1:g}): m / MassTable - 1, in %")
    for pt, (name, _) in SPECIES.items():
        s, e = snap[pt], ic[pt]
        print(f"  {name:11s} snapshot: rms {s.std():.2e}  range [{s.min():+.2e}, {s.max():+.2e}]  "
              f"({len(np.unique(f[f'{pt}/Mass'][:]))} distinct value(s))")
        print(f"  {name:11s} IC (rebuilt): rms {e.std():.3f}  range [{e.min():+.2f}, {e.max():+.2f}]")

    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, (pt, (name, color)) in zip(axes, SPECIES.items()):
        lim = 1.05 * np.abs(ic[pt]).max()
        edges = np.linspace(-lim, lim, args.bins + 1)
        centres = 0.5 * (edges[1:] + edges[:-1])
        width = np.diff(edges)
        dens_ic = np.histogram(ic[pt], edges)[0] / len(ic[pt]) / width
        dens_sn = np.histogram(np.clip(snap[pt], -lim, lim), edges)[0] / len(snap[pt]) / width
        ax.fill_between(centres, dens_ic, step="mid", color=color, alpha=0.2, lw=0)
        ax.step(centres, dens_ic, where="mid", color=color, lw=1.6,
                label=f"IC, z = 99 (rebuilt): rms {ic[pt].std():.2f}%")
        ax.step(centres, dens_sn, where="mid", color=INK, lw=1.6,
                label=f"{args.snap}, z = {1 / a - 1:g}: rms {snap[pt].std():.1g}%")
        ax.set_yscale("log")
        ax.set_ylim(0.5 / len(ic[pt]) / width[0], 3 / width[0])  # down to one particle per bin
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{name}  (<m> = {mtab[pt]:.6g} × 10¹⁰ M☉/h)", loc="left", fontsize=10.5)
        ax.set_xlabel(r"$m / \langle m \rangle - 1$  [%]")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    axes[0].set_ylabel("fraction of particles per percent")
    fig.suptitle(f"Particle masses of {args.run}: snapshot {args.snap} vs the mass-perturbed IC",
                 x=0.01, ha="left", fontsize=11.5)
    fig.savefig(output, dpi=150)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
