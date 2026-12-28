"""Code 161: the frozen local EDMD with carried vorticity (Code 159b) refitted with one part of its dictionary left out.
A name is <part>-<setting of fit159.py>, e.g. products-b-12-3-0.5-2-128. Parts:
    all        carried quantities and products (the model of Code 159b, for checks)
    products   the products alone: nothing is told about the physics
    carried    the carried quantities alone
local_edmd.py and fit159.py stay as frozen; everything apart from the dictionary is theirs.
Usage, from the folder sol_159: the options of fit159.py. python ../sol_161/parts161.py --name products-b-12-3-0-2-128 --out DIR --data FILE"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import fit159
import local_edmd as le

PARTS = {"all": (0, 1), "carried": (0,), "products": (1,)}          # places in the list that make_observables joins
parse, make = fit159.parse, le.make_observables


def parse_with_part(name):
    part, setting = name.split("-", 1)
    return dict(parse(setting), part=part)


def make_part(setting, *a, **k):
    full = make(setting, *a, **k).parts
    assert [type(p) for p in full] == [le.Carried, le.Products]
    return le.Join([full[i] for i in PARTS[setting["part"]]])


if __name__ == "__main__":
    fit159.parse, le.make_observables = parse_with_part, make_part
    runpy.run_path("fit159_resume.py", run_name="__main__")
