"""Code 159, before the freeze: do three choices that the rule does not tune matter? Scored on old test runs 3 and 4, never on
hold-out. (1) Sums of the least-squares problem in double or single precision. (2) A fourth carried quantity, |k|^3 q (minus
the Laplacian of the vorticity, the quantity viscosity acts on). (3) How many passes until nothing is gained.
Usage: python structure159.py <double|single|laplacian> <options of fit159.py>"""
import sys

import torch

import fit159
import local_edmd as le

case = sys.argv.pop(1)
if case == "single": le.ACCUMULATE = torch.complex64
elif case == "laplacian": le.CARRIED = (3, 1, 0, -1)
else: assert case == "double"
fit159.main()
