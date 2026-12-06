#!/bin/bash
# Script to generate .npz files for a grid of U and dd values with eps=4


PYTHON=python  # Change to your python path if needed
SCRIPT="tetralayer_graphene_output.py"

# U values
U_list="0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.09 0.11 0.13 0.15 0.17 0.19 0.21 0.23"
# eps value
EPS_list="1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.25 3.5 3.75 4 4.25 4.5 4.75 5"

for U in $U_list; do
  # for dd in $DD_list; do
   for EPS in $EPS_list; do
      echo "Running for U=$U, eps=$EPS"
      $PYTHON "$SCRIPT" $U $EPS
   done
  # done
done
