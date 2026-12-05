# Single exciton in a Mexican-hat band

Here we plot the phase diagram of the single excitonic bound state problem, as well as their wavefunctions.

## Which file does what?

| File | Role |
| --- | --- |
| [`plot_ground_state_maps.py`](plot_ground_state_maps.py) | Plots the ground-state phase diagram and supports the stability contours in Figure 2(a). |
| [`plot_wavefunctions_2d_realpart_native_matplotlib.py`](plot_wavefunctions_2d_realpart_native_matplotlib.py) | Uses the radial magnitudes and the angular factor $e^{i\ell\theta}$ to plot $\mathrm{Re}\,\psi_\ell(k_x,k_y)$. |
| [`plot_wavefunctions.ipynb`](plot_wavefunctions.ipynb) | Computes the wavefunctions in Julia, writes the CSV, and calls the 2D plotter. |
| [`run_toy_model_sweep_csv.jl`](run_toy_model_sweep_csv.jl) | Runs the energy calculation across a grid of `b` and `V0` values and writes the sweep CSV. |
| [`toy_model_channel_energies.jl`](toy_model_channel_energies.jl) | Computes the lowest energy in each angular-momentum channel for one parameter set. |


### Phase diagram in Figure 2(a) of the paper

Use `--figure-2a` with the saved $d_{\rm gate}k_0=10$ sweep. The black region marks where the lowest exciton energy is nonnegative at $E_g/\epsilon'=0.332$ (the bandgap is set at this value). Each dashed line marks where that energy reaches zero at the labeled gap. The script computes these thresholds from the saved $E_g=0$ energies. [

```bash
python3 plot_ground_state_maps.py \
  --csv toy_model_channel_energies_sweep_dtk10p0_Eg0p0.csv \
  --figure-2a \
  --outdir .
```

### Real part of the wavefunctions

```bash
python3 plot_wavefunctions_2d_realpart_native_matplotlib.py \
  --input wavefunctions_l0_l3_b1.8_V0_10_2d_realpart_data.csv \
  --output-pdf wavefunctions_l0_l3_b1.8_V0_10_2d_realpart_native_matplotlib.pdf
```

## How to regenerate the data?

Run `julia run_toy_model_sweep_csv.jl --dtimesk0 10` to regenerate the sweep at $dk_0=10$. For the wavefunctions, run the [Jupyter notebook](plot_wavefunctions.ipynb).
