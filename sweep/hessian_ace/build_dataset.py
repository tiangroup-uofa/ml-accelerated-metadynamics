#!/usr/bin/env python3
"""Phase 3 data: xTB and MACE E/F/H for every Diels-Alder structure (Phase C rattles + scan frames +
stored TSs + the certified xTB-family TSs), with parent-grouped splits.
Output: data/dataset.npz, data/split.json.  Hessians: xTB central difference (h=0.005 A), MACE autodiff."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

import hlib as L

HERE = Path(__file__).resolve().parent
(HERE / "data").mkdir(exist_ok=True)
L.mace_calc(8)
man = pd.read_csv(L.CORR / "phaseC/manifest.csv")
S, meta = [], []
for i, r in man[man.file.str.startswith("g_")].iterrows():
    S.append(read(L.CORR / "phaseC/geoms" / r.file))
    meta.append(dict(id=r.file, parent=int(r.parent), src="phaseC_" + r.role))
for k in range(19):
    S.append(read(L.OLD / f"geoms/scan_{k:02d}.xyz"))
    meta.append(dict(id=f"scan_{k:02d}", parent=k, src="scan"))
S.append(read(L.OLD / "geoms/TS_xtb.xyz"))
meta.append(dict(id="TS_xtb", parent=-10, src="TS"))
TS = S[-1]
# ---------------- split: TS neighbourhood parents 8..12 (forming C-C 2.12-2.52) are held out completely
TEST = [8, 9, 10, 11, 12]
VAL = [1, 3, 6, 14, 16]
split = {}
for k, (a, m) in enumerate(zip(S, meta)):
    if m["src"] == "TS":
        s = "test_ts"
    elif m["parent"] in TEST:
        s = "test_nbhd"
    elif m["parent"] in VAL:
        s = "val"
    else:
        s = "train"
    # safety: anything within 0.25 A RMSD of the xTB TS is never train/val
    if s in ("train", "val") and L.rmsd(a, TS) < 0.25:
        s = "excluded_near_TS"
    split[m["id"]] = s
pd.Series(split).value_counts().to_csv(HERE / "data/split_counts.csv")
n = len(S)
X = np.array([a.positions for a in S])
t0 = time.time()
ex = L.xtb_ef_many(S)
xE = np.array([e for e, _ in ex])
xF = np.array([f.ravel() for _, f in ex])
xH = np.zeros((n, 48, 48))
t_x = time.time() - t0
for k in range(n):
    xH[k] = L.xtb_hessian(S[k], 0.005)[0]
    if k % 20 == 0:
        print("xtb H", k, round(time.time() - t0), flush=True)
mE, mF, mH = np.zeros(n), np.zeros((n, 48)), np.zeros((n, 48, 48))
t1 = time.time()
for k, a in enumerate(S):
    e, f = L.mace_ef(a)
    mE[k], mF[k] = e, f.ravel()
    mH[k] = L.mace_hess(a)[0]
    if k % 20 == 0:
        print("mace H", k, round(time.time() - t1), flush=True)
np.savez(HERE / "data/dataset.npz", X=X, Z=S[0].numbers, ids=[m["id"] for m in meta], parent=[m["parent"] for m in meta],
         split=[split[m["id"]] for m in meta], src=[m["src"] for m in meta], xE=xE, xF=xF, xH=xH, mE=mE, mF=mF, mH=mH)
# cross-check xTB FD Hessians against xtb --hess for the geometries where both exist
chk = {}
for d in ["R", "P", "TS_xtb"]:
    if (L.OLD / "xtb" / d / "hessian").exists():
        g = read(L.OLD / f"geoms/{d}.xyz")
        chk[d] = float(np.abs(L.xtb_hessian(g, 0.005)[0] - L.read_xtb_hess(L.OLD / "xtb" / d)).max())
json.dump(dict(split=split, TEST=TEST, VAL=VAL, counts=pd.Series(split).value_counts().to_dict(),
               n=n, seconds_xtb_E_F=t_x, seconds_total=time.time() - t0, xtb_fd_vs_cli_hess_max=chk),
          open(HERE / "data/split.json", "w"), indent=1)
print(json.dumps(dict(counts=pd.Series(split).value_counts().to_dict(), check=chk)))
