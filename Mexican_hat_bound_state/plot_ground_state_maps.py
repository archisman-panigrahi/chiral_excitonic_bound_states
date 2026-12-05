#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Ensure matplotlib/TeX cache is writable even in restricted environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str((Path(__file__).resolve().parent / ".mplconfig").resolve())

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator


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
    v0_vals = np.sort(df["V0"].unique())

    grid_df = (
        df.pivot_table(index="V0", columns="b", values=value_col, aggfunc="first")
        .reindex(index=v0_vals, columns=b_vals)
    )
    grid = grid_df.to_numpy(dtype=float)
    return b_vals, v0_vals, grid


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


def _v0_ticks_with_min(v0_vals: np.ndarray, nbins: int = 7) -> np.ndarray:
    vmin = float(np.min(v0_vals))
    vmax = float(np.max(v0_vals))
    ticks = MaxNLocator(nbins=nbins).tick_values(vmin, vmax)
    ticks = ticks[(ticks >= vmin) & (ticks <= vmax)]
    if ticks.size == 0 or not np.isclose(ticks[0], vmin):
        ticks = np.insert(ticks, 0, vmin)
    return np.unique(np.round(ticks, 10))


def _token_from_value(x: float | str) -> str:
    if isinstance(x, str):
        return x
    s = f"{float(x):.10g}"
    return s.replace("-", "m").replace(".", "p")


def _energy_contour_levels(
    e_min: float,
    e_max: float,
    nbins: int,
    linthresh_ratio: float,
) -> np.ndarray:
    # Build non-uniform levels that are denser near E=0 and sparser at large |E|.
    if not (np.isfinite(e_min) and np.isfinite(e_max)) or e_max <= e_min:
        return np.array([], dtype=float)

    nlevels = max(int(nbins), 3)
    amax = max(abs(e_min), abs(e_max))
    if amax == 0.0:
        return np.array([], dtype=float)

    linthresh = max(amax * float(linthresh_ratio), 1.0e-14)
    t_min = np.arcsinh(e_min / linthresh)
    t_max = np.arcsinh(e_max / linthresh)
    t_vals = np.linspace(t_min, t_max, nlevels)
    levels = linthresh * np.sinh(t_vals)

    if e_min < 0.0 < e_max:
        levels = np.concatenate((levels, np.array([0.0])))

    levels = np.unique(np.clip(levels, e_min, e_max))
    if levels.size < 2:
        return np.array([], dtype=float)
    return levels


def _draw_energy_contours(ax, x, y, energy, levels, linewidth):
    if levels.size < 2:
        return

    contours = ax.contour(
        x, y, energy, levels=levels, colors="black", linewidths=linewidth, alpha=0.98,
    )
    labels = ax.clabel(contours, inline=True, fontsize=15, fmt=lambda value: rf"${value:.3g}$")
    for label in labels:
        label.set_path_effects([path_effects.withStroke(linewidth=2, foreground="white")])


def _extract_metadata_tokens(df: pd.DataFrame) -> tuple[str, str]:
    # Eg token
    if "Eg" in df.columns:
        eg_unique = np.unique(pd.to_numeric(df["Eg"], errors="coerce").dropna().to_numpy())
        eg_token = _token_from_value(eg_unique[0]) if eg_unique.size == 1 else "mixed"
    else:
        eg_token = "unknown"

    # dtimesk0 token
    if "dtimesk0" in df.columns:
        dtk_unique = np.unique(pd.to_numeric(df["dtimesk0"], errors="coerce").dropna().to_numpy())
        dtk_token = _token_from_value(dtk_unique[0]) if dtk_unique.size == 1 else "mixed"
    elif "d" in df.columns and "k0" in df.columns:
        d_vals = pd.to_numeric(df["d"], errors="coerce")
        k0_vals = pd.to_numeric(df["k0"], errors="coerce")
        prod = (d_vals * k0_vals).dropna().to_numpy()
        dtk_unique = np.unique(prod)
        dtk_token = _token_from_value(dtk_unique[0]) if dtk_unique.size == 1 else "mixed"
    else:
        dtk_token = "unknown"

    return dtk_token, eg_token


def _extract_metadata_display(df: pd.DataFrame) -> tuple[str, str]:
    if "Eg" in df.columns:
        eg_unique = np.unique(pd.to_numeric(df["Eg"], errors="coerce").dropna().to_numpy())
        eg_disp = f"{eg_unique[0]:.10g}" if eg_unique.size == 1 else "mixed"
    else:
        eg_disp = "unknown"

    if "dtimesk0" in df.columns:
        dtk_unique = np.unique(pd.to_numeric(df["dtimesk0"], errors="coerce").dropna().to_numpy())
        dtk_disp = f"{dtk_unique[0]:.10g}" if dtk_unique.size == 1 else "mixed"
    elif "d" in df.columns and "k0" in df.columns:
        d_vals = pd.to_numeric(df["d"], errors="coerce")
        k0_vals = pd.to_numeric(df["k0"], errors="coerce")
        prod = (d_vals * k0_vals).dropna().to_numpy()
        dtk_unique = np.unique(prod)
        dtk_disp = f"{dtk_unique[0]:.10g}" if dtk_unique.size == 1 else "mixed"
    else:
        dtk_disp = "unknown"

    return dtk_disp, eg_disp


def _plot_figure_2a(
    df: pd.DataFrame,
    b_vals: np.ndarray,
    v0_vals: np.ndarray,
    energy_grid: np.ndarray,
    angular_momentum_grid: np.ndarray,
    output: Path,
    dpi: int,
    formats: list[str],
) -> list[Path]:
    metadata = {}
    for column in ("dtimesk0", "Eg", "k0", "epsilon_prime"):
        values = pd.to_numeric(df[column]).unique()
        if values.size != 1 or not np.isfinite(values[0]):
            raise ValueError(f"Figure 2(a) requires one finite {column} value in the CSV.")
        metadata[column] = values[0]
    if not np.isclose(metadata["dtimesk0"], 10):
        raise ValueError("Figure 2(a) requires a sweep at d*k0 = 10.")
    k0 = metadata["k0"]
    epsilon_prime = metadata["epsilon_prime"]
    if k0 <= 0 or epsilon_prime <= 0:
        raise ValueError("Figure 2(a) requires positive k0 and epsilon_prime values.")

    b = b_vals * k0**2
    interaction = v0_vals / epsilon_prime
    # Eg enters every eigenvalue as an additive shift. Below this critical gap,
    # the lowest eigenvalue is negative and the exciton is stable.
    critical_gap = (metadata["Eg"] - energy_grid) / epsilon_prime
    gap = 0.332
    contour_gaps = [0.689, 1.1, 1.58, 2.19, 2.95, 3.93, 5.19]

    channels = np.arange(-5, 6)
    bounds = np.arange(-5.5, 6.5, 1.0)
    cmap = ListedColormap(plt.get_cmap("RdBu_r", 11)(np.arange(11)))
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    fig, ax = plt.subplots(figsize=(7.2, 7.2), layout="constrained")
    phases = ax.pcolormesh(
        _cell_edges(b), _cell_edges(interaction), angular_momentum_grid,
        cmap=cmap, norm=norm, shading="flat", antialiased=False,
    )
    if np.nanmin(critical_gap) < gap:
        ax.contourf(b, interaction, critical_gap, levels=[-np.inf, gap], colors=["#191919"])

    contours = ax.contour(
        b, interaction, critical_gap, levels=contour_gaps,
        colors="black", linestyles="dashed", linewidths=1.3,
    )
    ax.clabel(contours, inline=True, fontsize=16, fmt=lambda value: rf"$E_g/\epsilon'={value:g}$")
    ax.set_xlabel(r"$b\,k_0^2$")
    ax.set_ylabel(r"$V_0/\epsilon'$")
    ax.set_xlim(b.min(), b.max())
    ax.set_ylim(interaction.min(), interaction.max())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(FixedLocator(_v0_ticks_with_min(interaction)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    colorbar = fig.colorbar(phases, ax=ax, location="top", ticks=channels, drawedges=True, pad=0.03)
    colorbar.ax.invert_xaxis()
    colorbar.ax.set_title(r"$\ell$", loc="left", fontsize=24)
    outputs = _save_multi_format(fig, output, dpi, formats)
    plt.close(fig)
    return outputs


def _plot_one_csv(
    csv_path: Path,
    outdir: Path,
    dpi: int,
    formats: list[str],
    contour_nbins: int,
    contour_linthresh_ratio: float,
    figure_2a: bool = False,
) -> list[Path]:
    df = pd.read_csv(csv_path)

    energy_cols = [f"E_l_{l}" for l in range(-5, 6)]
    required_cols = {"b", "V0", *energy_cols}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {sorted(missing)}")

    df["b"] = pd.to_numeric(df["b"])
    df["V0"] = pd.to_numeric(df["V0"])

    energies = df[energy_cols].to_numpy(dtype=float)
    l_vals = np.arange(-5, 6, dtype=int)
    argmin_idx = np.argmin(energies, axis=1)

    df["ground_state_energy"] = energies[np.arange(len(df)), argmin_idx]
    df["ground_state_l"] = l_vals[argmin_idx]

    b_vals, v0_vals, gs_energy_grid = _build_grids(df, "ground_state_energy")
    _, _, gs_l_grid = _build_grids(df, "ground_state_l")

    if figure_2a:
        return _plot_figure_2a(
            df, b_vals, v0_vals, gs_energy_grid, gs_l_grid,
            outdir / f"{csv_path.stem}_figure_2a", dpi, formats,
        )

    extent = [b_vals.min() - 0.5, b_vals.max() + 0.5, v0_vals.min() - 0.5, v0_vals.max() + 0.5]
    v0_ticks = _v0_ticks_with_min(v0_vals, nbins=7)
    dtk_token, eg_token = _extract_metadata_tokens(df)
    dtk_disp, eg_disp = _extract_metadata_display(df)
    e_min = np.nanmin(gs_energy_grid)
    e_max = np.nanmax(gs_energy_grid)
    X, Y = np.meshgrid(b_vals, v0_vals)
    contour_levels = np.array([], dtype=float)
    if np.isfinite(e_min) and np.isfinite(e_max) and e_max > e_min:
        contour_levels = _energy_contour_levels(
            e_min, e_max, contour_nbins, contour_linthresh_ratio
        )
    contour_levels_to_plot = contour_levels[-9:]

    stem = csv_path.stem
    if "_dtk" in stem and "_Eg" in stem:
        name_prefix = stem
    else:
        name_prefix = f"{stem}_dtk{dtk_token}_Eg{eg_token}"

    # Plot 1: ground-state energy map.
    fig1, ax1 = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    im1 = ax1.imshow(
        gs_energy_grid,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="cividis",
        interpolation="nearest",
    )
    _draw_energy_contours(ax1, X, Y, gs_energy_grid, contour_levels_to_plot, linewidth=1.25)
    # ax1.set_title(
    #     rf"Ground-state energy ($d k_0={dtk_disp}$, $E_g={eg_disp}$)"
    # )
    ax1.set_xlabel(r"$b\,k_0^2$")
    ax1.set_ylabel(r"$V_0/\epsilon'$")
    ax1.set_xlim(float(b_vals.min()), float(b_vals.max()))
    ax1.set_ylim(extent[2], extent[3])
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.yaxis.set_major_locator(FixedLocator(v0_ticks))
    cbar1 = fig1.colorbar(im1, ax=ax1, pad=0.015, fraction=0.05)
    cbar1.set_label(r"$E_{\mathrm{gs}}$")
    cbar1.ax.tick_params(width=1.0)
    energy_paths = _save_multi_format(
        fig1, outdir / f"{name_prefix}_ground_state_energy_map", dpi, formats
    )
    plt.close(fig1)

    # Plot 2: discrete ground-state angular momentum map.
    bounds = np.arange(-5.5, 6.5, 1.0)
    discrete_colors = plt.get_cmap("RdBu_r", 11)(np.arange(11))
    l_cmap = ListedColormap(discrete_colors)
    l_norm = BoundaryNorm(bounds, l_cmap.N, clip=True)
    b_edges = _cell_edges(b_vals)
    v0_edges = _cell_edges(v0_vals)

    fig2, ax2 = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    im2 = ax2.pcolormesh(
        b_edges,
        v0_edges,
        gs_l_grid,
        cmap=l_cmap,
        norm=l_norm,
        shading="flat",
        antialiased=False,
    )
    # ax2.set_title(
    #     rf"Ground-state angular momentum ($d k_0={dtk_disp}$, $E_g={eg_disp}$)"
    # )
    ax2.set_xlabel(r"$b\,k_0^2$")
    ax2.set_ylabel(r"$V_0/\epsilon'$")
    ax2.set_xlim(float(b_vals.min()), float(b_vals.max()))
    ax2.set_ylim(extent[2], extent[3])
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.yaxis.set_major_locator(FixedLocator(v0_ticks))
    cbar2 = fig2.colorbar(
        im2,
        ax=ax2,
        boundaries=bounds,
        ticks=np.arange(-5, 6, 1),
        spacing="proportional",
        pad=0.015,
        fraction=0.05,
        drawedges=True,
    )
    cbar2.set_label(r"$\ell_{\mathrm{gs}}$")
    cbar2.ax.tick_params(width=1.0)
    l_paths = _save_multi_format(
        fig2, outdir / f"{name_prefix}_ground_state_l_map", dpi, formats
    )
    plt.close(fig2)

    # Plot 3: ground-state angular momentum map with constant-energy contours.
    fig3, ax3 = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    im3 = ax3.pcolormesh(
        b_edges,
        v0_edges,
        gs_l_grid,
        cmap=l_cmap,
        norm=l_norm,
        shading="flat",
        antialiased=False,
    )
    _draw_energy_contours(ax3, X, Y, gs_energy_grid, contour_levels_to_plot, linewidth=1.2)
    ax3.set_xlabel(r"$b\,k_0^2$")
    ax3.set_ylabel(r"$V_0/\epsilon'$")
    ax3.set_xlim(float(b_vals.min()), float(b_vals.max()))
    ax3.set_ylim(extent[2], extent[3])
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax3.yaxis.set_major_locator(FixedLocator(v0_ticks))
    cbar3 = fig3.colorbar(
        im3,
        ax=ax3,
        boundaries=bounds,
        ticks=np.arange(-5, 6, 1),
        spacing="proportional",
        pad=0.015,
        fraction=0.05,
        drawedges=True,
    )
    cbar3.set_label(r"$\ell_{\mathrm{gs}}$")
    cbar3.ax.tick_params(width=1.0)
    l_overlay_paths = _save_multi_format(
        fig3,
        outdir / f"{name_prefix}_ground_state_l_map_with_energy_contours",
        dpi,
        formats,
    )
    plt.close(fig3)

    return energy_paths + l_paths + l_overlay_paths


def main() -> None:
    _apply_publication_style()

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot ground-state energy and angular momentum maps from toy-model CSV."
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
        default=Path.cwd(),
        help="Directory to scan for CSV files when --csv is not provided (default: current working directory).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=here,
        help="Directory where output plots are saved",
    )
    parser.add_argument("--dpi", type=int, default=360, help="PNG output DPI")
    parser.add_argument(
        "--contour-nbins",
        type=int,
        default=14,
        help="Target number of energy contour bins (higher gives denser contour lines)",
    )
    parser.add_argument(
        "--contour-linthresh-ratio",
        type=float,
        default=0.06,
        help="Zero-bias strength for contour levels; smaller => stronger concentration near E=0",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="pdf",
        help="Comma-separated output formats (default: pdf; allowed: png,pdf)",
    )
    parser.add_argument(
        "--figure-2a",
        action="store_true",
        help="Draw the Figure 2(a) phase diagram from a d*k0=10 sweep",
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
        csv_candidates = sorted(csv_dir.rglob("*.csv"))

    if not csv_candidates:
        if args.csv is not None:
            raise FileNotFoundError(f"CSV not found: {args.csv}")
        raise FileNotFoundError(f"No CSV files found in: {csv_dir}")

    saved_any = False
    for csv_path in csv_candidates:
        try:
            outputs = _plot_one_csv(
                csv_path,
                outdir,
                args.dpi,
                formats,
                args.contour_nbins,
                args.contour_linthresh_ratio,
                args.figure_2a,
            )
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
