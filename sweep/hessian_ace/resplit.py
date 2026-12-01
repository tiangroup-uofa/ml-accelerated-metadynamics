#!/usr/bin/env python3
"""Final pre-registered split (written before any training): held-out = parents 8-12, TS structures, and
any structure within 0.12 A RMSD of the xTB TS; validation = parents 1,3,6,14,16; rest train."""
import json, numpy as np, pandas as pd
from pathlib import Path
from ase import Atoms
import hlib as L
H = Path(__file__).resolve().parent
D = dict(np.load(H/"data/dataset.npz", allow_pickle=True))
TS = Atoms(numbers=D["Z"], positions=D["X"][list(D["ids"]).index("TS_xtb")])
sp = []
for x, p, i in zip(D["X"], D["parent"], D["ids"]):
    r = L.rmsd(Atoms(numbers=D["Z"], positions=x), TS)
    if i == "TS_xtb": s = "test_ts"
    elif int(p) in (8, 9, 10, 11, 12) or r < 0.12: s = "test_nbhd"
    elif int(p) in (1, 3, 6, 14, 16): s = "val"
    else: s = "train"
    sp.append(s)
D["split"] = np.array(sp); np.savez(H/"data/dataset.npz", **D)
json.dump(dict(rule=__doc__, counts=pd.Series(sp).value_counts().to_dict()), open(H/"data/split_final.json", "w"), indent=1)
print(pd.Series(sp).value_counts().to_dict())
