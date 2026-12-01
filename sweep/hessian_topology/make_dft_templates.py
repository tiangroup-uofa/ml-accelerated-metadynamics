#!/usr/bin/env python3
"""DFT input templates (ORCA- and Gaussian-style) from verified xTB structures. Nothing is executed."""
import sys
from pathlib import Path
from ase.io import read
H = Path(__file__).resolve().parent; ACE = H.parent / "hessian_ace"; sys.path.insert(0, str(ACE))
import hlib as L
T = H / "dft_templates"
geo = {"reactant_complex": read(H / "results/topo/xTB_M2.xyz"), "product": read(H / "results/topo/xTB_M3.xyz"), "ts": read(ACE / "results/p1f/xTB_S0.xyz")}
for k in (8, 9, 11, 12): geo[f"path_scan_{k:02d}"] = read(L.OLD / f"geoms/scan_{k:02d}.xyz")
rx = geo["reactant_complex"]; D = rx.get_all_distances(); hs = [i for i, z in enumerate(rx.get_chemical_symbols()) if z == "H"]
eth = [4, 5] + [i for i in hs if min(D[i, 4], D[i, 5]) < 1.25]
geo["ethylene"] = rx[eth]; geo["butadiene"] = rx[[i for i in range(16) if i not in eth]]
xyz = lambda a: "\n".join(f"{s:2s} {x[0]:14.8f} {x[1]:14.8f} {x[2]:14.8f}" for s, x in zip(a.get_chemical_symbols(), a.positions))
job = {"reactant_complex": "opt", "product": "opt", "ethylene": "opt", "butadiene": "opt", "ts": "ts"}
for n, a in geo.items():
    j = job.get(n, "sp"); kw = {"opt": "TightOpt Freq", "ts": "OptTS Freq", "sp": "EnGrad"}[j]
    extra = "%geom\n  Calc_Hess true\n  Recalc_Hess 5\nend\n" if j == "ts" else ""
    (T / f"{n}.orca.inp").write_text(f"# template, not run; level of theory must be agreed first\n! {{METHOD}} {{BASIS}} TightSCF DefGrid3 {kw}\n%pal nprocs {{NPROCS}} end\n%maxcore {{MAXCORE_MB}}\n{extra}* xyz 0 1\n{xyz(a)}\n*\n", newline="\n")
    g = {"opt": "opt=tight freq", "ts": "opt=(ts,calcfc,noeigentest) freq", "sp": "force"}[j]
    (T / f"{n}.gjf").write_text(f"%nprocshared={{NPROCS}}\n%mem={{MEM}}\n#p {{METHOD}}/{{BASIS}} int=ultrafine {g}\n\n{n}: template, not run\n\n0 1\n{xyz(a)}\n\n", newline="\n")
print(sorted(p.name for p in T.iterdir()))
