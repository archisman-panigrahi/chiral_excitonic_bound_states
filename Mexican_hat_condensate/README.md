# Mexican-hat exciton condensate toy model

## What is the role of which file?

- `toy_model_condensate.jl` solves the linearized gap equation and finds the leading angular-momentum channel. It is not run directly, but the phase diagram parameeter sweep files will call it.
- `run_toy_model_condensate_sweep_csv.jl` sweeps Berry curvature `b` and interaction strength `V0` at fixed temperature.
- `run_toy_model_condensate_sweep_bT_csv.jl` sweeps (Berry curvature)`b` and temperature T at fixed `V0`.
- `plot_ground_state_maps.py` turns a fixed-temperature CSV into a `b`-`V0` map.
- `phase_diagram_with_temp/plot_ground_state_maps.py` turns a fixed-`V0` CSV into a `b`–temperature map.
- `test_toy_model_Landau_level_condensate.ipynb` explores one parameter set and plots the radial eigenvectors. Open it in Jupyter with IJulia and the Julia package `Plots`.

## Run from this folder

Run the Julia sweeps to regenerate the CSVs. Skip this block to use the included data.

```bash
julia run_toy_model_condensate_sweep_csv.jl --temp 0.1
julia run_toy_model_condensate_sweep_bT_csv.jl
```

To save the `b` vs `V0` and `b` vs `T` PDFs in `figures/`, use Python with NumPy, pandas, Matplotlib, and a LaTeX installation.

```bash
python plot_ground_state_maps.py --csv "$csv"toy_model_condensate_sweep_dtk1000p0_Eg0p1_T0p1.csv
python phase_diagram_with_temp/plot_ground_state_maps.py --outdir figures
```
