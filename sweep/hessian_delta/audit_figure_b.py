#!/usr/bin/env python3
"""Audit of Figure (b): is the near-linear raw-MACE E(s) a real projected gradient or a bug?

E(s) = E(x0 + s v), v = unit Cartesian vector (48-dim), s in Angstrom, E in eV.
For any smooth PES: a = dE/ds|0 = -F.v and 2b = d2E/ds2|0 = v^T H v.
The raw energies are never altered; the subtracted curves are a second, separate plot.
Set XTB (xtb 6.7.1 binary) and XTBPATH.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ase.io import read, write
from ase.units import Bohr, Hartree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "corrections"))
from pairwise_delta import PairwiseDelta  # noqa: E402
from mace.calculators import mace_off  # noqa: E402

torch.set_num_threads(8)
KC, CM = 23.060548, 521.4709
OUT = HERE / "xtb_audit"
S = json.load(open(HERE / "results/summary.json"))
co = np.array(S["coeffs"]["Delta_B_barrier"])
calc = mace_off(model="small", device="cpu", default_dtype="float64")
base = PairwiseDelta()


def xhess(n):
    t = (HERE / "xtb" / n / "hessian").read_text().split("$hessian")[1].split("$")[0]
    h = np.array(t.split(), float).reshape(48, 48)
    return 0.5 * (h + h.T) * Hartree / Bohr**2


def ef_mace(a):
    a = a.copy()
    a.calc = calc
    return a.get_potential_energy(), a.get_forces().ravel()


def ef_delta(a):
    e, f = ef_mace(a)
    Ef, Ff = base._features(a)
    return e + float(Ef @ co), f + (Ff.reshape(48, -1) @ co)


def run_xtb(job):
    tag, a = job
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    write(d / "in.xyz", a, format="xyz")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with open(d / "o.log", "w") as f:
        subprocess.run([os.environ["XTB"], "in.xyz", "--gfn", "2", "--grad", "--acc", "0.01"],
                       cwd=d, stdout=f, stderr=subprocess.STDOUT, check=True, env=env)
    L = [s for s in (d / "in.engrad").read_text().split("\n") if s.strip() and not s.startswith("#")]
    return float(L[1]) * Hartree, -np.array([float(v) for v in L[2:50]]) * Hartree / Bohr


def ef_xtb_many(jobs):
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(run_xtb, jobs))


def h_mace(a):
    a = a.copy()
    a.calc = calc
    h = calc.get_hessian(a).reshape(48, 48)
    return 0.5 * (h + h.T)


def h_delta(a):
    out = []
    for i in range(48):
        p, q = a.copy(), a.copy()
        p.positions.flat[i] += 1e-4
        q.positions.flat[i] -= 1e-4
        out.append((base._features(q)[1] - base._features(p)[1]).reshape(48, -1) @ co / 2e-4)
    h = np.array(out)
    return h_mace(a) + 0.5 * (h + h.T)


def trproj(a):
    m = a.get_masses()
    s = np.sqrt(np.repeat(m, 3))
    x = a.positions - (a.positions * m[:, None]).sum(0) / m.sum()
    V = []
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1
        V += [np.tile(e, len(a)) * s, np.cross(e, x).ravel() * s]
    q, _ = np.linalg.qr(np.array(V).T)
    return np.eye(48) - q @ q.T


def modes(a, H, project=True):
    s = np.repeat(a.get_masses(), 3) ** -0.5
    M = H * np.outer(s, s)
    if project:
        P = trproj(a)
        M = P @ M @ P
    w, v = np.linalg.eigh(M)
    if project:
        keep = sorted(np.argsort(abs(w))[6:])
        w, v = w[keep], v[:, keep]
    return w, v


def unit_cart(a, q):
    c = q * np.repeat(a.get_masses(), 3) ** -0.5
    return c / np.linalg.norm(c)


def orient(a, c):
    """sign convention: +s lengthens the forming bonds"""
    b = a.copy()
    b.positions += 0.01 * c.reshape(16, 3)
    g = lambda z: z.get_distance(0, 5) + z.get_distance(3, 4)
    return c if g(b) > g(a) else -c


geo = {n: read(HERE / f"geoms/{n}.xyz") for n in ["TS_xtb", "TS_mace", "TS_delta"]}
log = {}

# ------------------------------------------------------------ directions
v = {}
q_x = modes(geo["TS_xtb"], xhess("TS_xtb"))
v["TS_xtb"] = orient(geo["TS_xtb"], unit_cart(geo["TS_xtb"], q_x[1][:, 0]))
Hm = {n: h_mace(geo[n]) for n in geo}
Hd = {n: h_delta(geo[n]) for n in geo}
q_m = modes(geo["TS_mace"], Hm["TS_mace"])
v["TS_mace"] = orient(geo["TS_mace"], unit_cart(geo["TS_mace"], q_m[1][:, 0]))
q_d = modes(geo["TS_delta"], Hd["TS_delta"])
v["TS_delta"] = orient(geo["TS_delta"], unit_cart(geo["TS_delta"], q_d[1][:, 0]))
# same vector that the original figure used (unprojected mass-weighted Hessian)
old = unit_cart(geo["TS_xtb"], modes(geo["TS_xtb"], xhess("TS_xtb"), False)[1][:, 0])
log["direction"] = dict(norm={n: float(np.linalg.norm(x)) for n, x in v.items()},
                        old_vs_projected_dot=float(abs(old @ v["TS_xtb"])))

# ------------------------------------------------------------ scans
st = np.array([-.15, -.125, -.1, -.075, -.05, -.0375, -.025, -.0125, 0,
               .0125, .025, .0375, .05, .075, .1, .125, .15])
i0 = 8


def disp(n, s):
    a = geo[n].copy()
    a.positions = a.positions + s * v[n].reshape(16, 3)
    return a


CASES = [("TS_xtb", "xTB"), ("TS_xtb", "MACE"), ("TS_xtb", "Delta-B"),
         ("TS_mace", "MACE"), ("TS_delta", "Delta-B")]
EF, HH = {}, {}
EF[("TS_xtb", "xTB")] = ef_xtb_many([(f"mode/{k:02d}", disp("TS_xtb", s)) for k, s in enumerate(st)])
HH[("TS_xtb", "xTB")] = xhess("TS_xtb")
for n, m in CASES[1:]:
    fn = ef_mace if m == "MACE" else ef_delta
    EF[(n, m)] = [fn(disp(n, s)) for s in st]
    HH[(n, m)] = (Hm if m == "MACE" else Hd)[n]

rows, scan = [], []
for key in CASES:
    n, m = key
    e = np.array([x[0] for x in EF[key]])
    f = np.array([x[1] for x in EF[key]])
    c = v[n]
    a_force = float(-f[i0] @ c)                      # g.v from forces
    curv = float(c @ HH[key] @ c)                    # v^T H v
    curv_force = float(-(f[i0 + 1] - f[i0 - 1]) @ c / (2 * .0125))  # from forces only
    y = e - e[i0]
    r = dict(geometry=n, model=m, fmax=float(np.linalg.norm(f[i0].reshape(16, 3), axis=1).max()),
             g_norm=float(np.linalg.norm(f[i0])), gv_force=a_force, vHv=curv, vHv_force_fd=curv_force)
    for W in (.025, .05, .15):
        k = abs(st) <= W + 1e-9
        b2, b1, _ = np.polyfit(st[k], y[k], 2)
        b1c = np.polyfit(st[k], y[k], 4)
        r.update({f"a_fit{W}": float(b1), f"2b_fit{W}": float(2 * b2),
                  f"maxres_kcal_fit{W}": float(abs(np.polyval([b2, b1, np.polyfit(st[k], y[k], 2)[2]], st[k]) - y[k]).max() * KC),
                  f"a_quart{W}": float(b1c[3]), f"2b_quart{W}": float(2 * b1c[2])})
    rows.append(r)
    for s, ei, fi in zip(st, y, f):
        scan.append(dict(geometry=n, model=m, s_A=s, dE_kcal=ei * KC, minus_F_dot_v_eVA=float(-fi @ c),
                         dE_minus_as_kcal=(ei - a_force * s) * KC))
df = pd.DataFrame(rows)
df.to_csv(HERE / "results/audit_fit.csv", index=False)
sc = pd.DataFrame(scan)
sc.to_csv(HERE / "results/audit_scan.csv", index=False)

# ------------------------------------------------------------ sign, per component, units
g = geo["TS_xtb"]
h = 1e-3
fd = np.zeros(48)
for i in range(48):
    p, q = g.copy(), g.copy()
    p.positions.flat[i] += h
    q.positions.flat[i] -= h
    fd[i] = -(ef_mace(p)[0] - ef_mace(q)[0]) / (2 * h)
fa = ef_mace(g)[1]
jobs = []
for i in range(48):
    for sg, t in ((1, "p"), (-1, "m")):
        a = g.copy()
        a.positions.flat[i] += sg * h
        jobs.append((f"fd/{i:02d}{t}", a))
xr = ef_xtb_many(jobs)
xfd = np.array([-(xr[2 * i][0] - xr[2 * i + 1][0]) / (2 * h) for i in range(48)])
xf = EF[("TS_xtb", "xTB")][i0][1]
# an off-stationary geometry gives a stronger test of xTB sign/order/units than the TS
a_off = geo["TS_mace"]
jobs = [("offst/c", a_off)]
for i in range(48):
    for sg, t in ((1, "p"), (-1, "m")):
        a = a_off.copy()
        a.positions.flat[i] += sg * h
        jobs.append((f"offst/{i:02d}{t}", a))
xo = ef_xtb_many(jobs)
xofd = np.array([-(xo[1 + 2 * i][0] - xo[2 + 2 * i][0]) / (2 * h) for i in range(48)])
log["force_vs_energy_FD"] = dict(
    MACE_TS_xtb=dict(max_abs_diff=float(abs(fd - fa).max()), corr=float(np.corrcoef(fd, fa)[0, 1]), max_abs_force=float(abs(fa).max())),
    xTB_TS_xtb=dict(max_abs_diff=float(abs(xfd - xf).max()), max_abs_force=float(abs(xf).max())),
    xTB_TS_mace=dict(max_abs_diff=float(abs(xofd - xo[0][1]).max()), corr=float(np.corrcoef(xofd, xo[0][1])[0, 1]), max_abs_force=float(abs(xo[0][1]).max())))

# ------------------------------------------------------------ atom order, invariances
perm = np.random.default_rng(0).permutation(16)
pa = g[perm]
e1, f1 = ef_mace(pa)
log["ordering"] = dict(
    symbols={n: "".join(a.get_chemical_symbols()) for n, a in geo.items()},
    xtb_input_symbols="".join(read(HERE / "xtb/TS_xtb/in.xyz").get_chemical_symbols()),
    xtb_input_max_coord_diff=float(abs(read(HERE / "xtb/TS_xtb/in.xyz").positions - g.positions).max()),
    xtbhess_file_symbols="".join(read(HERE / "xtb_audit/mode/08/in.xyz").get_chemical_symbols()),
    mace_perm_dE=float(e1 - ef_mace(g)[0]), mace_perm_dFmax=float(abs(f1.reshape(16, 3) - fa.reshape(16, 3)[perm]).max()),
    forming_bonds={n: [float(a.get_distance(0, 5)), float(a.get_distance(3, 4))] for n, a in geo.items()},
    cc_bonds={n: [float(a.get_distance(i, j)) for i, j in ((0, 1), (1, 2), (2, 3), (4, 5))] for n, a in geo.items()})
log["rigid_content_of_v"] = {n: dict(translation=float(np.linalg.norm((geo[n].get_masses()[:, None] * c.reshape(16, 3)).sum(0) / geo[n].get_masses().sum())),
    rotation=float(np.linalg.norm(np.cross(geo[n].positions - geo[n].get_center_of_mass(), c.reshape(16, 3) * geo[n].get_masses()[:, None]).sum(0)))) for n, c in v.items()}
log["net_force_torque_MACE_TS_xtb"] = [float(np.linalg.norm(fa.reshape(16, 3).sum(0))), float(np.linalg.norm(np.cross(g.positions, fa.reshape(16, 3)).sum(0)))]

# ------------------------------------------------------------ stationarity + own-mode units check
conv = {}
for n, m, fn, q in [("TS_mace", "MACE", ef_mace, q_m), ("TS_delta", "Delta-B", ef_delta, q_d)]:
    f = fn(geo[n])[1]
    w, vec = q
    s = np.repeat(geo[n].get_masses(), 3) ** -0.5
    N2 = float(((vec[:, 0] * s) ** 2).sum())
    lam_from_curv = float(v[n] @ (Hm if m == "MACE" else Hd)[n] @ v[n]) * N2
    fr = np.sign(w) * np.sqrt(abs(w)) * CM
    conv[f"{n}/{m}"] = dict(fmax=float(np.linalg.norm(f.reshape(16, 3), axis=1).max()), frms=float(np.sqrt((f**2).mean())),
                            freqs_lowest4=[float(x) for x in fr[:4]], n_imag=int((fr < -20).sum()),
                            lambda_from_vHv_vs_eig=[lam_from_curv, float(w[0])])
conv["TS_xtb/xTB"] = dict(fmax=float(np.linalg.norm(xf.reshape(16, 3), axis=1).max()),
                          freqs_lowest4=[float(x) for x in (np.sign(q_x[0]) * np.sqrt(abs(q_x[0])) * CM)[:4]])
log["stationarity"] = conv

# ------------------------------------------------------------ raw-MACE +1.00 vs its -142 cm-1 mode
w, vec = modes(g, Hm["TS_xtb"])
q0 = q_x[1][:, 0]
s = np.repeat(g.get_masses(), 3) ** -0.5
N2 = float(((q0 * s) ** 2).sum())
p2 = (vec.T @ q0) ** 2
fr = np.sign(w) * np.sqrt(abs(w)) * CM
con = p2 * w / N2
bins = [(-1e9, 0), (0, 1000), (1000, 2000), (2000, 1e9)]
log["mace_mode_decomposition_TS_xtb"] = dict(sum=float(con.sum()), vHv=float(df.iloc[1].vHv),
    bins=[dict(cm=[lo, hi], weight=float(p2[(fr >= lo) & (fr < hi)].sum()), curvature=float(con[(fr >= lo) & (fr < hi)].sum())) for lo, hi in bins],
    freqs_lowest=[float(x) for x in fr[:3]])
# share of the gradient along v
log["gradient_fraction"] = {f"{r.geometry}/{r.model}": float(abs(r.gv_force) / r.g_norm) for r in df.itertuples()}
json.dump(log, open(HERE / "results/audit_checks.json", "w"), indent=1)

# ------------------------------------------------------------ Figure B (new file; original kept)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "legend.frameon": False})
K = {"xTB": ("#222222", "o", "GFN2-xTB"), "MACE": ("#D55E00", "s", "raw MACE"), "Delta-B": ("#0072B2", "^", "Delta-B")}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
for key in CASES[:3]:
    col, mk, lab = K[key[1]]
    t = sc[(sc.geometry == key[0]) & (sc.model == key[1])]
    a = df[(df.geometry == key[0]) & (df.model == key[1])].gv_force.iloc[0]
    ax[0].plot(t.s_A, t.dE_kcal, "-", marker=mk, ms=4, color=col, label=f"{lab} (g·v = {a:+.3f} eV/Å)")
    ax[1].plot(t.s_A, t.dE_minus_as_kcal, "-", marker=mk, ms=4, color=col, label=lab)
    if key[1] == "MACE":
        ax[0].plot(t.s_A, a * t.s_A * KC, "--", lw=1, color=col, alpha=.7, label="raw MACE force tangent")
ax[0].set(title="(b1) xTB TS, xTB mode: raw energies", ylabel="E(s) − E(0) (kcal/mol)")
ax[1].set(title="(b2) Same data minus linear term", ylabel="E(s) − E(0) − (g·v) s (kcal/mol)")
for key in CASES[3:]:
    col, mk, lab = K[key[1]]
    t = sc[(sc.geometry == key[0]) & (sc.model == key[1])]
    ax[2].plot(t.s_A, t.dE_kcal, "-", marker=mk, ms=4, color=col, label=f"{lab} at its own TS, own mode")
ax[2].set(title="(b3) Own saddle, own mode: raw energies", ylabel="E(s) − E(0) (kcal/mol)")
for x in ax:
    x.axhline(0, color="0.8", lw=.7, zorder=0)
    x.set_xlabel("Displacement s (Å, unit Cartesian vector)")
    x.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(HERE / "figures/figure_b_audited.png")

pd.set_option("display.width", 250, "display.max_columns", 60)
print(df.set_index(["geometry", "model"]).T.to_string(float_format=lambda x: f"{x:.5f}"))
print(json.dumps(log, indent=1))
