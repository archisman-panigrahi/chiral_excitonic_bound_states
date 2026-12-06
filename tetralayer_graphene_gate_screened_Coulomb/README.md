### Codes for generating phase diagram of excitons in tetralayer graphene with gate screened Coulomb interaction

- `tetralayer_graphene_output.py` generates the data about the wavefunction of energy of the excitonic bound state for a single set of parameters.

- `generate_npz_grid.sh` runs `tetralayer_graphene_output.py` multiple times with appropriate parameter values to generate the data (.npz files) for the phase diagram used in the paper.

- `phase_diagram.ipynb` takes these generated data to generate the phase diagram.

- `plot_single_wavefunction.ipynb` plots the momentum space wavefunctions from a single .npz file, and decomposes it into angular harmonics.


### How to run?

- Run `generate_npz_grid.sh` to generate data.
- Run `phase_diagram.ipynb` to plot the data into a phase diagram.