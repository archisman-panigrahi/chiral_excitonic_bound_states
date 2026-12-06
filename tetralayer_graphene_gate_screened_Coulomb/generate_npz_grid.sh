#!/bin/bash
# Script to generate .npz files for a grid of U and dd values with eps=4


PYTHON=python  # Change to your python path if needed
SCRIPT="test_output.py"

# U values: 0.01, 0.0, ..., 0.18
U_list="0.01 0.03 0.05 0.07 0.09 0.11 0.13 0.15 0.17 0.19 0.21 0.23 0.25 0.27 0.29 0.31 0.33 0.35 0.37 0.39"
# dd values
DD_list="500"
# eps value
EPS_list="1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.25 3.5 3.75 4 4.25 4.5 4.75 5 5.25 5.5 5.75 6 6.25 6.5 6.75 7 7.25 7.5 7.75 8"

for U in $U_list; do
  for dd in $DD_list; do
   for EPS in $EPS_list; do
      echo "Running for U=$U, dd=$dd, eps=$EPS"
      $PYTHON "$SCRIPT" $U $EPS $dd
   done
  done
done
