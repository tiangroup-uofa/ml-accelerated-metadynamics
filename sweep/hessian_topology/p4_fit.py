#!/usr/bin/env python3
"""Phases 5-7: matched-budget supervision arms and regularisation study (P3/P4 of METHODS.md).
usage: p4_fit.py features | arms | reg     -> models/*.json, results/arms.csv, results/reg.csv, results/conditioning.json"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ACE = HERE.parent / "hessian_ace"
sys.path.insert(0, str(ACE))
sys.path.insert(0, str(HERE))
import hlib as L  # noqa: E402
from p3_data import D, ELIG, Z, at, directions, ids  # noqa: E402

CACHE = Path(os.environ.get("CACHE", "cache"))
CACHE.mkdir(parents=True, exist_ok=True)


def acefile(n):
    """feature caches may live next to the study or in $CACHE/hessian_ace_data"""
    return next((q for q in (ACE / "data" / n, CACHE / "hessian_ace_data" / n) if q.exists()), ACE / "data" / n)

SPEC = {"ace3": dict(order=2, totaldegree=8, rcut=4.0)}
IU = np.triu_indices(48)
split, parent = D["split"], D["parent"].astype(int)
TR, VA = np.where(split == "train")[0], np.where(split == "val")[0]
NB, iTS = np.where(split == "test_nbhd")[0], ids.index("TS_xtb")
BASE = np.concatenate([TR, VA])                     # grouped CV replaces the old train/val split (parents 0-7,13-18)
dE, dF, dH = D["xE"] - D["mE"], D["xF"] - D["mF"], D["xH"] - D["mH"]
LAM = np.logspace(-16, -1, 31)
SIG = dict(E=dE[BASE].std(), F=np.sqrt((dF[BASE] ** 2).mean()), H=np.sqrt((dH[BASE] ** 2).mean()))
CONST = 1e3                                          # scaled constant column in E rows: effectively unpenalised intercept


def full(h):
    H = np.zeros((48, 48))
    H[IU] = h
    return H + H.T - np.diag(np.diag(H))


def hv(Hut, v):
    out = np.zeros((48, Hut.shape[1]))
    i, j = IU
    np.add.at(out, i, Hut * v[j][:, None])
    off = i != j
    np.add.at(out, j[off], Hut[off] * v[i[off]][:, None])
    return out


# ------------------------------------------------------------------ features
def pool_geoms():
    P = np.load(HERE / "data/pools.npz")
    return P, ["A_rand", "A_targ", "B_rand", "B_targ"]


def feat_pool(basis, key, X):
    f = CACHE / f"feat_{basis}_{key}.npz"
    if not f.exists():
        if basis == "pair":
            B = L.PairBasis()
            r = [B.eval(at(x), hess=False) for x in X]
            np.savez(f, E=np.array([a for a, _, _ in r])[:, KEEP], F=-np.array([g for _, g, _ in r])[:, :, KEEP])
        else:
            np.savez(CACHE / f"_in_{key}.npz", X=X, Z=Z.astype(np.int64), hess=np.array([0]))
            json.dump(SPEC[basis], open(CACHE / f"_spec_{key}.json", "w"))
            subprocess.run([os.environ["JL"], "-t", "8", "--project=" + os.environ["JLPROJ"], str(ACE / "ace_basis.jl"), str(CACHE / f"_spec_{key}.json"),
                            str(CACHE / f"_in_{key}.npz"), str(CACHE / f"_out_{key}.npz")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with np.load(CACHE / f"_out_{key}.npz") as o:
                np.savez(f, E=o["E"], F=o["F"])
            os.remove(CACHE / f"_out_{key}.npz")
    with np.load(f) as o:
        return o["E"], o["F"]


KEEP = np.r_[0:16, 24:32]                           # C-C, C-H, H-H columns of the pairwise basis (others are zero here)


def base_features(basis):
    if basis == "pair":
        with np.load(acefile("feat_pair.npz")) as o:
            E, F, H = o["E"][:, KEEP], o["F"][:, :, KEEP], o["H"][:, :, KEEP]
        return E, F, H, np.sqrt((F[BASE].reshape(-1, len(KEEP)) ** 2).mean(0)) ** 0 * np.sqrt((F[BASE].reshape(-1, len(KEEP)) ** 2).mean(0))
    with np.load(acefile("feat_ace_3body.npz")) as o:
        E, F, H, pr = o["E"], o["F"], o["H"], o["prior"]
    return E, F, H, np.maximum(pr, 1e-12) / pr.max()


# ------------------------------------------------------------------ design blocks
def rfac(A, y):
    if len(y) == 0:
        return None
    M = np.column_stack([A, y])
    return np.linalg.qr(M, mode="r") if M.shape[0] > M.shape[1] else M


class Fit:
    """per-parent R factors of E, F, C (curvature) rows -> cheap grouped CV with exact least squares"""
    def __init__(self, G, nb):
        self.G, self.nb = np.r_[G, 1.0], nb
        self.rows = {}                               # (block, parent) -> list of (A, y)

    def add(self, block, par, A, y):
        A = np.column_stack([A, np.full(len(y), CONST) if block == "E" else np.zeros(len(y))])
        self.rows.setdefault((block, par), []).append((A / self.G, y))

    def finish(self):
        self.n = {b: sum(len(y) for (bb, p), L_ in self.rows.items() if bb == b for _, y in L_) for b in "EFC"}
        self.R = {}
        for (b, p), L_ in self.rows.items():
            A, y = np.vstack([a for a, _ in L_]), np.concatenate([y for _, y in L_])
            self.R[(b, p)] = rfac(A, y)
        self.rows = None
        self.parents = sorted({p for _, p in self.R})

    def svd(self, drop, wC):
        S = []
        for (b, p), r in self.R.items():
            if p in drop or (b == "C" and wC == 0):
                continue
            s = {"E": SIG["E"], "F": SIG["F"], "C": SIG["H"]}[b] * np.sqrt(self.n[b])
            S.append(r / s * (np.sqrt(wC) if b == "C" else 1))
        M = np.vstack(S)
        U, s, Vt = np.linalg.svd(M[:, :-1], full_matrices=False)
        return s, Vt, U.T @ M[:, -1]

    def coef(self, sv, lam=None, k=None):
        s, Vt, b = sv
        f = s / (s**2 + lam * s[0] ** 2) if k is None else np.where(np.arange(len(s)) < k, 1 / np.maximum(s, 1e-300), 0)
        x = Vt.T @ (f * b) / self.G
        return x[:-1], x[-1] * CONST

    def cv(self, E, F, folds, wC, grid, tsvd=False):
        sc = []
        for fo in folds:
            idx = [q for q in BASE if parent[q] in fo]
            sv = self.svd(set(fo), wC)
            row = []
            for g in grid:
                c, b0 = self.coef(sv, lam=g) if not tsvd else self.coef(sv, k=g)
                e = E[idx] @ c + b0 - dE[idx]
                f = np.einsum("nik,k->ni", F[idx], c) - dF[idx]
                row.append(np.sqrt((e**2).mean()) / SIG["E"] + np.sqrt((f**2).mean()) / SIG["F"])
            sc.append(row)
        sc = np.array(sc)
        return sc.mean(0), sc.std(0, ddof=1) / np.sqrt(len(folds))


def one_se(mean, se, grid, largest=True):
    """most regularised grid point within one SE of the minimum (grid ordered weak -> strong regularisation)"""
    i = int(np.argmin(mean))
    ok = [j for j in range(len(grid)) if mean[j] <= mean[i] + se[i]]
    return (max(ok) if largest else min(ok)), i


def make_folds(pars, n=7):
    pars = sorted(pars)
    return [pars[i::n] for i in range(n)]


# ------------------------------------------------------------------ metrics
def evaluate(E, F, H, c, b0):
    o = {}
    for tag, idx in (("base", BASE), ("nbhd", NB), ("ts", np.array([iTS]))):
        e = E[idx] @ c + b0 - dE[idx]
        f = np.einsum("nik,k->ni", F[idx], c) - dF[idx]
        o[f"{tag}_E_rmse"], o[f"{tag}_F_rmse"] = float(np.sqrt((e**2).mean())), float(np.sqrt((f**2).mean()))
        o[f"{tag}_H_rmse"] = float(np.sqrt(np.mean([((full(H[q] @ c) - dH[q]) ** 2).mean() for q in idx])))
    a = at(D["X"][iTS])
    Hm, Hx = D["mH"][iTS] + full(H[iTS] @ c), D["xH"][iTS]
    wm, fm, Qm = L.modes(a, Hm)
    wr, fr, Qr = L.modes(a, Hx)
    S = abs(Qr.T @ Qm)
    r, m = linear_sum_assignment(-S)
    k = int(np.argmax(S[0]))
    cx = L.cart(a, Qr[:, 0])
    o.update(TS_lowest=float(fm[0]), TS_n_imag=int((fm < -20).sum()), TS_best_overlap=float(S[0, k]), TS_best_freq=float(fm[k]), TS_curv=float(cx @ Hm @ cx),
             TS_freq_mae=float(abs(fm[m] - fr).mean()), TS_eig_mae=float(abs(wm[m] - wr).mean()))
    return o


def save(name, basis, c, b0, extra):
    (HERE / "models").mkdir(exist_ok=True)
    if basis == "pair":
        cc = np.zeros(48)
        cc[KEEP] = c
        d = dict(type="pair", coeffs=cc.tolist(), spec=None)
    else:
        d = dict(type="ace", coeffs=c.tolist(), spec=SPEC[basis])
    json.dump(dict(d, b0=float(b0), Z=[int(z) for z in Z], **extra), open(HERE / "models" / f"{name}.json", "w"))


# ------------------------------------------------------------------ arms
def curvature_rows(setting, arm, N, H, rng):
    """list of (parent, A (m,nb), y (m,)) and the cost actually used, from stored Hessians (eligible configs only)"""
    E = ELIG[setting]
    frames = [ids.index(f"scan_{k:02d}") for k in E]
    pool = frames + [q for q in BASE if q not in frames]
    out, cost = [], 0
    if arm == "full":
        n = N // 96
        pick = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))]
        rows = []
        for q in pick:
            w = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))
            rows.append((int(parent[q]), H[q] * w[:, None] / np.sqrt(2), dH[q][IU] * w / np.sqrt(2)))
            cost += 96
        return rows, cost, len(pick)
    nh = {"hvp": N // 2, "hvp_rand": N // 2, "lowmode": N // 2, "curv": N // 2, "targ+hvp": N // 4}[arm]
    cnt = 0
    order = []
    rep = 0
    while len(order) < nh:
        order += [(q, rep) for q in pool]
        rep += 1
    for q, rp in order[:nh]:
        x = D["X"][q]
        if arm == "hvp_rand":
            v = rng.normal(size=48)
        elif arm == "lowmode":
            w, fr, Q = LOW[q]
            v = L.cart(at(x), Q[:, rp % 3])
        else:
            B = directions(setting, int(parent[q]), x)
            v = B[rp] if rp < 3 else B.T @ rng.normal(size=3)
        v = v / np.linalg.norm(v)
        R = hv(H[q], v)
        if arm == "curv":
            out.append((int(parent[q]), (v @ R)[None], np.array([v @ dH[q] @ v])))
        else:
            out.append((int(parent[q]), R, dH[q] @ v))
        cnt += 1
    return out, cnt * 2, cnt


LOW = {}


def arms():
    P, keys = pool_geoms()
    rows = []
    only = sys.argv[2:] or None
    for basis in ("pair", "ace3"):
        E, F, H, G = base_features(basis)
        nb = E.shape[1]
        if not LOW:
            for q in range(len(ids)):
                LOW[q] = L.modes(at(D["X"][q]), D["mH"][q])
        for setting in ("A", "B"):
            folds = make_folds(set(parent[BASE]) | set(ELIG[setting]))
            for arm in ("none", "rand", "targ", "full", "hvp", "hvp_rand", "lowmode", "curv", "targ+hvp"):
                for N in ((0,) if arm == "none" else (192, 960)):
                    if arm == "none" and setting == "B":
                        continue
                    name = f"S{setting}_{basis}_{arm.replace('+', '')}_{N}"
                    if only and name not in only:
                        continue
                    t0 = time.time()
                    rng = np.random.default_rng(1000 + N)
                    fit = Fit(G, nb)
                    for p in sorted(set(parent[BASE])):
                        idx = [q for q in BASE if parent[q] == p]
                        fit.add("E", p, E[idx], dE[idx])
                        fit.add("F", p, F[idx].reshape(-1, nb), dF[idx].ravel())
                    cost, ncfg, nrow = 0, 0, 0
                    if arm in ("rand", "targ", "targ+hvp"):
                        k = f"{setting}_{'rand' if arm == 'rand' else 'targ'}"
                        n = N if arm != "targ+hvp" else N // 2
                        Ep, Fp = feat_pool(basis, k, P[f"{k}_X"])
                        sel = np.where(P[f"{k}_keep"])[0][:n]
                        pe, pf = P[f"{k}_xE"] - P[f"{k}_mE"], P[f"{k}_xF"] - P[f"{k}_mF"]
                        for p in sorted(set(P[f"{k}_parent"][sel])):
                            s = sel[P[f"{k}_parent"][sel] == p]
                            fit.add("E", int(p), Ep[s], pe[s])
                            fit.add("F", int(p), Fp[s].reshape(-1, nb), pf[s].ravel())
                        cost, ncfg = len(sel), len(sel)
                    if arm in ("full", "hvp", "hvp_rand", "lowmode", "curv", "targ+hvp"):
                        cr, cc, nrow = curvature_rows(setting, arm, N, H, rng)
                        for p, A, y in cr:
                            fit.add("C", p, A, y)
                        cost += cc
                    fit.finish()
                    best = None
                    for wC in ((0.0,) if fit.n["C"] == 0 else (0.1, 1.0, 10.0)):
                        m, se = fit.cv(E, F, folds, wC, LAM)
                        j, i = one_se(m, se, LAM)
                        if best is None or m[i] < best[0]:
                            best = (m[i], se[i], wC, j, i)
                    mn, se_, wC, j, i = best
                    sv = fit.svd(set(), wC)
                    c, b0 = fit.coef(sv, lam=LAM[j])
                    met = evaluate(E, F, H, c, b0)
                    s = sv[0]
                    rows.append(dict(name=name, basis=basis, setting=setting, arm=arm, budget=N, cost_grad=cost, n_added_configs=ncfg, n_curv=nrow, wC=wC, lam=LAM[j], lam_min=LAM[i], cv=mn, cv_se=se_,
                                     edge=j in (0, len(LAM) - 1), cond=float(s[0] / s[-1]), eff_rank=int((s > 1e-8 * s[0]).sum()), coef_norm=float(np.linalg.norm(c)), fit_s=time.time() - t0, **met))
                    save(name, basis, c, b0, dict(setting=setting, arm=arm, budget=N, lam=float(LAM[j]), wC=wC))
                    r = rows[-1]
                    print(name, f"lam={LAM[j]:.1e} wC={wC} cv={mn:.3f} nbF={r['nbhd_F_rmse']:.3f} nbH={r['nbhd_H_rmse']:.2f} TS {r['TS_lowest']:.0f} nimag{r['TS_n_imag']} ov{r['TS_best_overlap']:.2f} curv{r['TS_curv']:.2f} {time.time()-t0:.0f}s", flush=True)
                    pd.DataFrame(rows).to_csv(HERE / f"results/arms{'_part' if only else ''}.csv", index=False)


def reg():
    """regularisation study: setting A, E+F, ACE 3-body"""
    E, F, H, G = base_features("ace3")
    nb = E.shape[1]
    nn = json.load(open(HERE / "data/ace3_nnll.json"))
    nu = np.array([b["nu"] for b in nn])
    rms = np.sqrt((F[BASE].reshape(-1, nb) ** 2).mean(0)) + 1e-12
    folds = make_folds(set(parent[BASE]))
    var = {"smoothness p=4": G, "smoothness p=2 (sqrt of p=4 weights)": np.sqrt(G), "unit-RMS columns": rms / rms.max(), "no scaling": np.ones(nb)}
    for f in (3, 10):
        var[f"smoothness p=4, x{f} on 3-body columns"] = G * np.where(nu >= 2, f, 1)
    rows, spec = [], {}
    for lab, g in var.items():
        for solver in ("ridge", "tsvd"):
            fit = Fit(g, nb)
            for p in sorted(set(parent[BASE])):
                idx = [q for q in BASE if parent[q] == p]
                fit.add("E", p, E[idx], dE[idx])
                fit.add("F", p, F[idx].reshape(-1, nb), dF[idx].ravel())
            fit.finish()
            grid = LAM if solver == "ridge" else list(range(nb + 1, 5, -6))
            m, se = fit.cv(E, F, folds, 0.0, grid, solver == "tsvd")
            j, i = one_se(m, se, grid)
            sv = fit.svd(set(), 0.0)
            for tag, k in (("1-SE", j), ("min", i)):
                c, b0 = fit.coef(sv, lam=grid[k]) if solver == "ridge" else fit.coef(sv, k=grid[k])
                met = evaluate(E, F, H, c, b0)
                # sensitivity: refit leaving out each fold
                cs = []
                for fo in folds:
                    q = fit.svd(set(fo), 0.0)
                    cc, bb = fit.coef(q, lam=grid[k]) if solver == "ridge" else fit.coef(q, k=grid[k])
                    cs.append(evaluate(E, F, H, cc, bb))
                rows.append(dict(scaling=lab, solver=solver, rule=tag, reg=float(grid[k]), cv=float(m[k]), cv_se=float(se[k]), cond=float(sv[0][0] / sv[0][-1]), eff_rank=int((sv[0] > 1e-8 * sv[0][0]).sum()),
                                 coef_norm=float(np.linalg.norm(c)), coef_max=float(abs(c).max()), share_3body=float(np.linalg.norm(c[nu >= 2]) / np.linalg.norm(c)),
                                 lowest_min=min(x["TS_lowest"] for x in cs), lowest_max=max(x["TS_lowest"] for x in cs), curv_min=min(x["TS_curv"] for x in cs), curv_max=max(x["TS_curv"] for x in cs), **met))
                name = f"REG_{len(rows):02d}"
                rows[-1]["name"] = name
                save(name, "ace3", c, b0, dict(scaling=lab, solver=solver, rule=tag, reg=float(grid[k])))
                print(name, lab, solver, tag, f"{grid[k]:.1e} cv={m[k]:.3f} nbF={met['nbhd_F_rmse']:.3f} TS {met['TS_lowest']:.0f} [{rows[-1]['lowest_min']:.0f},{rows[-1]['lowest_max']:.0f}] curv {met['TS_curv']:.2f}", flush=True)
            spec[lab] = (sv[0] / sv[0][0]).tolist()
            if solver == "ridge":
                spec[lab + "|cv"] = [LAM.tolist(), m.tolist(), se.tolist()]
    pd.DataFrame(rows).to_csv(HERE / "results/reg.csv", index=False)
    json.dump(spec, open(HERE / "results/conditioning.json", "w"))


if __name__ == "__main__":
    {"arms": arms, "reg": reg, "features": lambda: [feat_pool(b, k, pool_geoms()[0][f"{k}_X"]) and print(b, k, flush=True) for b in ("pair", "ace3") for k in ("A_rand", "A_targ", "B_rand", "B_targ")]}[sys.argv[1]]()
