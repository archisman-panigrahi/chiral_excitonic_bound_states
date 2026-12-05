#!/usr/bin/env python3
"""Plot the real part of the exciton wavefunctions from saved radial magnitudes."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Radial wavefunction CSV")
    parser.add_argument("--output-png", required=True, type=Path)
    parser.add_argument("--output-pdf", required=True, type=Path)
    parser.add_argument("--energies", nargs=4, type=float, help="Optional channel energies for notebook compatibility")
    parser.add_argument("--kmax", type=float, help="Momentum grid extent; defaults to the largest k in the CSV")
    parser.add_argument("--nk", type=int, default=401, help="Grid points per axis")
    parser.add_argument("--usetex", action="store_true", help="Render text with LaTeX")
    args = parser.parse_args()

    radial_data = np.genfromtxt(args.input, delimiter=",", names=True)
    k = radial_data["k"]
    kmax = k[-1] if args.kmax is None else args.kmax
    if not np.isfinite(kmax) or kmax <= 0 or args.nk < 2:
        parser.error("the grid requires a positive finite --kmax and at least two points per axis")

    axis = np.linspace(-kmax, kmax, args.nk)
    kx, ky = np.meshgrid(axis, axis)
    radius = np.hypot(kx, ky)
    angle = np.arctan2(ky, kx)
    view_limit = min(2, kmax)

    plt.rcParams.update({"text.usetex": args.usetex, "font.family": "serif", "font.size": 13})
    colors = LinearSegmentedColormap.from_list("wavefunction", ["#2166ac", "#f5f5f5", "#d7191c"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")

    for ax, ell in zip(axes.flat, (0, -1, -2, -3)):
        magnitude = np.interp(radius, k, radial_data[f"psi_l{abs(ell)}"], left=0, right=0)
        real_part = magnitude * np.cos(ell * angle)
        panel = ax.pcolormesh(axis, axis, real_part, cmap=colors, vmin=-1, vmax=1, rasterized=True)
        ax.set_aspect("equal")
        ax.set_xticks([-view_limit, 0, view_limit])
        ax.set_yticks([-view_limit, 0, view_limit])
        ax.set(
            title=rf"$\Re[\psi_\ell(k_x,k_y)],\ \ell={ell}$",
            xlabel=r"$k_x/k_0$",
            ylabel=r"$k_y/k_0$",
            xlim=(-view_limit, view_limit),
            ylim=(-view_limit, view_limit),
        )
        fig.colorbar(panel, ax=ax, ticks=[-1, -0.5, 0, 0.5, 1])

    for output in (args.output_png, args.output_pdf):
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
