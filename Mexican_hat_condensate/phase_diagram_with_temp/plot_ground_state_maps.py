#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Ensure matplotlib/TeX cache is writable even in restricted environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str((Path(__file__).resolve().parent / ".mplconfig").resolve())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FixedLocator, MaxNLocator


def _apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
            "font.size": 30,
            "axes.titlesize": 36,
            "axes.labelsize": 33,
            "xtick.labelsize": 30,
            "ytick.labelsize": 30,
            "axes.linewidth": 1.0,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def _build_grids(df: pd.DataFrame, value_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_vals = np.sort(df["b"].unique())
    temp_vals = np.sort(df["temp"].unique())

    grid_df = (
        df.pivot_table(index="temp", columns="b", values=value_col, aggfunc="first")
        .reindex(index=temp_vals, columns=b_vals)
    )
    grid = grid_df.to_numpy(dtype=float)
    return b_vals, temp_vals, grid


def _cell_edges(vals: np.ndarray) -> np.ndarray:
    vals = np.asarray(vals, dtype=float)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError("Expected a non-empty 1D coordinate array.")
    if vals.size == 1:
        return np.array([vals[0] - 0.5, vals[0] + 0.5], dtype=float)
    mids = 0.5 * (vals[1:] + vals[:-1])
    first = vals[0] - 0.5 * (vals[1] - vals[0])
    last = vals[-1] + 0.5 * (vals[-1] - vals[-2])
    return np.concatenate(([first], mids, [last]))


def _save_multi_format(fig: plt.Figure, basepath: Path, dpi: int, formats: list[str]) -> list[Path]:
    saved_paths: list[Path] = []
    for fmt in formats:
        out = basepath.with_suffix(f".{fmt}")
        if fmt.lower() == "png":
            fig.savefig(out, dpi=dpi, facecolor="white")
        else:
            fig.savefig(out, facecolor="white")
        saved_paths.append(out)
    return saved_paths


def _temp_ticks_with_min(temp_vals: np.ndarray, nbins: int = 7) -> np.ndarray:
    tmin = float(np.min(temp_vals))
    tmax = float(np.max(temp_vals))
    ticks = MaxNLocator(nbins=nbins).tick_values(tmin, tmax)
    ticks = ticks[(ticks >= tmin) & (ticks <= tmax)]
    if ticks.size == 0 or not np.isclose(ticks[0], tmin):
        ticks = np.insert(ticks, 0, tmin)
    return np.unique(np.round(ticks, 10))


def _plot_one_csv(
    csv_path: Path,
    outdir: Path,
    dpi: int,
    formats: list[str],
) -> list[Path]:
    df = pd.read_csv(csv_path)

    l_vals = np.arange(-5, 6, dtype=int)
    lambda_cols = [f"lambda_l_{l}" for l in l_vals]
    required_cols = {"b", "temp", "best_l", "best_lambda", *lambda_cols}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {sorted(missing)}")

    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["temp"] = pd.to_numeric(df["temp"], errors="coerce")
    df["ground_state_l"] = pd.to_numeric(df["best_l"], errors="coerce")
    best_lambda = pd.to_numeric(df["best_lambda"], errors="coerce")

    lambda_values = df[lambda_cols].to_numpy(dtype=float)
    # Invalid when no channel eigenvalue is available (all NaN) or best_lambda is NaN.
    invalid = np.all(~np.isfinite(lambda_values), axis=1) | ~np.isfinite(best_lambda)
    df["invalid_cell"] = invalid.astype(float)

    b_vals, temp_vals, gs_l_grid = _build_grids(df, "ground_state_l")
    _, _, invalid_grid = _build_grids(df, "invalid_cell")

    invalid_mask = np.isnan(gs_l_grid) | (invalid_grid > 0.5)
    gs_l_masked = np.ma.array(gs_l_grid, mask=invalid_mask)

    bounds = np.arange(-5.5, 6.5, 1.0)
    discrete_colors = plt.get_cmap("RdBu_r", 11)(np.arange(11))
    l_cmap = ListedColormap(discrete_colors)
    l_cmap.set_bad("black")
    l_norm = BoundaryNorm(bounds, l_cmap.N, clip=True)

    b_edges = _cell_edges(b_vals)
    temp_edges = _cell_edges(temp_vals)
    temp_ticks = _temp_ticks_with_min(temp_vals, nbins=7)
    x_ticks = np.arange(0, int(np.ceil(b_vals.max())) + 1, dtype=int)

    fig, ax = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    im = ax.pcolormesh(
        b_edges,
        temp_edges,
        gs_l_masked,
        cmap=l_cmap,
        norm=l_norm,
        shading="flat",
        antialiased=False,
    )

    ax.set_xlabel(r"$b\,k_0^2$")
    ax.set_ylabel(r"$k_B T/\epsilon'$")
    ax.set_xlim(0.0, float(b_vals.max()))
    ax.set_ylim(float(temp_vals.min()), float(temp_vals.max()))
    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.yaxis.set_major_locator(FixedLocator(temp_ticks))

    cbar = fig.colorbar(
        im,
        ax=ax,
        boundaries=bounds,
        ticks=np.arange(-5, 6, 1),
        spacing="proportional",
        pad=0.015,
        fraction=0.05,
        drawedges=True,
    )
    cbar.set_label(r"$\ell_{\mathrm{gs}}$")
    cbar.ax.tick_params(width=1.0)

    out_paths = _save_multi_format(fig, outdir / f"{csv_path.stem}_ground_state_l_map", dpi, formats)
    plt.close(fig)

    return out_paths


def main() -> None:
    _apply_publication_style()

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot ground-state angular momentum maps for fixed-V0 b-T sweeps."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional single CSV. If omitted, process every CSV found by --csv-dir.",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=here,
        help="Directory to scan for CSV files when --csv is not provided (default: script directory).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=here,
        help="Directory where output plots are saved",
    )
    parser.add_argument("--dpi", type=int, default=360, help="PNG output DPI")
    parser.add_argument(
        "--formats",
        type=str,
        default="pdf",
        help="Comma-separated output formats (default: pdf; allowed: png,pdf)",
    )
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    allowed_formats = {"png", "pdf"}
    bad_formats = sorted(set(formats) - allowed_formats)
    if bad_formats:
        raise ValueError(f"Unsupported formats: {bad_formats}. Allowed: {sorted(allowed_formats)}")

    if args.csv is not None:
        csv_candidates = [args.csv.resolve()]
    else:
        csv_dir = args.csv_dir.resolve()
        csv_candidates = sorted(csv_dir.glob("*.csv"))

    if not csv_candidates:
        if args.csv is not None:
            raise FileNotFoundError(f"CSV not found: {args.csv}")
        raise FileNotFoundError(f"No CSV files found in: {csv_dir}")

    saved_any = False
    for csv_path in csv_candidates:
        try:
            outputs = _plot_one_csv(csv_path, outdir, args.dpi, formats)
            for p in outputs:
                print(f"Saved: {p}")
            saved_any = True
        except Exception as exc:
            print(f"Skipping {csv_path.name}: {exc}")

    if not saved_any:
        raise RuntimeError("No plots generated. Ensure CSV files contain expected columns.")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
