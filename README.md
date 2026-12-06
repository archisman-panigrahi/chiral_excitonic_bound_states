## Codes for "Valley polarization of chiral excitonic bound states induced by band geometry"

Authors: [Archisman Panigrahi](https://orcid.org/0000-0003-2619-431X) and [Daniel Kaplan](https://orcid.org/0000-0002-3957-0030).

This repository contains all files needed to reproduce the results of "Valley polarization of chiral excitonic bound states induced by band geometry", Phys. Rev. B. https://doi.org/10.1103/186y-4wv2.
When using, altering or incorporating the code in your own work, please cite this paper.

### Structure of the repositories

- The directory `2D_H_atom_B_field` hosts codes for solving two-dimensional hydrogen atom's Schrodinger equation in a magnetic field.
- The directory `Mexican_hat_bound_state` hosts codes for a single exciton bound state in a Mexican hat dispersion, by solving the Bethe-Salpeter equation.
- The directory `Mexican_hat_condensate` hosts codes for the excitonic condensate problem in a Mexican hat dispersion by solving the linearized gap equation at finite temperature and finding its leading instability.
- The directory `tetralayer_graphene_gate_screened_Coulomb` hosts codes for excitonic bound state in tetralayer graphene with gate-screened Coulomb interaction by solving the Bethe-Salpeter equation. It compares the energies of intralayer and interlayer states.
- The directory `tetralayer_graphene_Yukawa` hosts codes for excitonic bound state in tetralayer graphene with an Yukawa interaction by solving the Bethe-Salpeter equation. It compares the energies of intralayer and interlayer states.

### Software required to run the codes

The codes use python (with numpy, scipy, pytorch, matplotlib), and Julia, as well as Jupyter notebooks.
