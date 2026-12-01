#!/usr/bin/env python3
"""Phase 2/3 main run (supersedes phase3_select.py's narrow grids; both outputs are kept).
Grams are cached per block, so the (wH, lambda) grid is cheap. Grid edges are reported.
Outputs: results/p3_grid_<basis>.csv, p3_selected.csv, p3_oracle.csv, p3_hvp.csv, models/*.json"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import hlib as L
import phase3_train as T
from phase2_regression import IU, SQ2, Block, evaluate

HERE = Path(__file__).resolve().parent
TR, VA, NB, TS = T.TR, T.VA, T.NB, T.TS
iTS = int(TS[0])
atTS = T.atoms[iTS]
BASES = ["pair", "ace_2body", "ace_3body", "ace_4body", "ace_3body_L", "ace_4body_L"]
LAM = np.logspace(-20, -2, 13)
WH = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def full_hess(h):
    H = np.zeros((48, 48))
    H[IU] = h
    return H + H.T - np.diag(np.diag(H))


class Data:
    """Scaled-column R-factors per block (Householder QR, no normal equations), on index set idx.
    J = |[E]/sE sqrt(1/nE), [F]/sF sqrt(1/nF), sqrt(wH/nH)/sH [H]| + lam*smax^2 |x|^2 in scaled columns."""
    def __init__(self, B, Gk, idx, hidx):
        self.G, self.B, self.idx = Gk, B, idx
        nb = B.E.shape[1]
        Ec = (B.E[idx] - B.E[idx].mean(0)) / Gk
        yE = B.dE[idx] - B.dE[idx].mean()
        self.sE = yE.std() + 1e-12
        F = B.F[idx].reshape(-1, nb) / Gk
        yF = B.dF[idx].ravel()
        self.sF = np.sqrt((yF**2).mean())
        self.mean_dE, self.mean_E = B.dE[idx].mean(), B.E[idx].mean(0)
        R = [self._r(Ec / self.sE / np.sqrt(len(idx)), yE / self.sE / np.sqrt(len(idx))),
             self._r(F / self.sF / np.sqrt(len(yF)), yF / self.sF / np.sqrt(len(yF)))]
        self.RE, self.RF, self.RH, self.RX = R[0], R[1], None, None
        if len(hidx):
            Hh = (B.H[hidx] * SQ2[None, :, None] / Gk).reshape(-1, nb)
            Y = (B.dH[hidx][:, IU[0], IU[1]] * SQ2).ravel()
            self.sH = np.sqrt((Y**2).mean())
            self.RH = self._r(Hh / self.sH / np.sqrt(len(Y)), Y / self.sH / np.sqrt(len(Y)))

    @staticmethod
    def _r(A, y):
        """compressed [A|y] -> R of an (nb+1) QR, i.e. a (nb+1)x(nb+1) upper-triangular matrix"""
        return np.linalg.qr(np.column_stack([A, y]), mode="r")

    def solve(self, wH, lam, extra=None):
        S = [self.RE, self.RF]
        if wH > 0 and self.RH is not None:
            S.append(np.sqrt(wH) * self.RH)
        if extra is not None:
            S.append(extra)
        M = np.vstack(S)                      # rows of R-factors of [A|y]; still an exact LS problem
        A, y = M[:, :-1], M[:, -1]
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        x = Vt.T @ ((s / (s**2 + lam * s[0]**2)) * (U.T @ y))
        c = x / self.G
        return c, float(self.mean_dE - self.mean_E @ c), dict(cond=float(s[0] / max(s[-1], 1e-300)))


def ts_metrics(B, c):
    Hm = T.mH[iTS] + full_hess(B.H[iTS] @ c)
    Hx = T.xH[iTS]
    wm, fm, Qm = L.modes(atTS, Hm)
    wr, fr, Qr = L.modes(atTS, Hx)
    S = abs(Qr.T @ Qm)
    r, m = linear_sum_assignment(-S)
    cx = L.cart(atTS, Qr[:, 0])
    k = int(np.argmax(S[0]))
    return dict(TS_lowest=float(fm[0]), TS_n_imag20=int((fm < -20).sum()), TS_imag_overlap=float(S[0, 0]), TS_best_overlap=float(S[0, k]),
                TS_best_freq=float(fm[k]), TS_curv_xtb_mode=float(cx @ Hm @ cx), TS_xtb_curv=float(cx @ Hx @ cx),
                TS_matched_freq_mae=float(abs(fm[m] - fr).mean()), TS_H_rmse=float(np.sqrt(((Hm - Hx) ** 2).mean())),
                TS_mean_match_overlap=float(S[r, m].mean()))


def metrics(B, c, b0):
    o = {}
    for n, i in (("train", TR), ("val", VA), ("nbhd", NB), ("ts", TS)):
        o.update({f"{n}_{k}": v for k, v in evaluate(B, i, c, b0).items()})
    return {**o, **ts_metrics(B, c)}


def prepare(name):
    B, prior = T.block(name)
    G = T.scaled(name, B, prior)
    keep = np.isfinite(G)
    Bk = Block(B.E[:, keep], B.F[:, :, keep], B.H[:, :, keep], T.dE, T.dF, T.dH)
    return Bk, G[keep], keep, B.E.shape[1]


def score(v, raw, withH):
    s = v["E_rmse"] / raw["E_rmse"] + v["F_rmse"] / raw["F_rmse"]
    return s + (v["H_rmse"] / raw["H_rmse"] if withH else 0)


def main():
    sel, orc, hvp = [], [], []
    for name in BASES:
        t0 = time.time()
        B, G, keep, nfull = prepare(name)
        nb = B.E.shape[1]
        b0raw = float(T.dE[TR].mean())
        raw = evaluate(B, VA, np.zeros(nb), b0raw)
        dEF = Data(B, G, TR, [])
        dEFH = Data(B, G, TR, TR)
        grid, cands = [], {"EF": [], "EFH": []}
        for lam in LAM:
            c, b0, i = dEF.solve(0.0, lam)
            m = metrics(B, c, b0)
            s = score({k[4:]: v for k, v in m.items() if k.startswith("val_")}, raw, False)
            cands["EF"].append((s, 0.0, lam, c, b0, i, m))
            for w in WH:
                c, b0, i = dEFH.solve(w, lam)
                m = metrics(B, c, b0)
                s = score({k[4:]: v for k, v in m.items() if k.startswith("val_")}, raw, True)
                cands["EFH"].append((s, w, lam, c, b0, i, m))
        for k in cands:
            for s, w, l, c, b0, i, m in cands[k]:
                grid.append(dict(name=name, kind=k, score=s, wH=w, lam=l, cond=i["cond"], **m))
        pd.DataFrame(grid).to_csv(HERE / f"results/p3_grid_{name}.csv", index=False)
        for kind in ("EF", "EFH"):
            s, w, l, c, b0, i, m = min(cands[kind], key=lambda z: z[0])
            edge = [x for x, b in (("lam_low", l == LAM[0]), ("lam_high", l == LAM[-1]), ("wH_low", kind == "EFH" and w == WH[0]), ("wH_high", kind == "EFH" and w == WH[-1])) if b]
            sel.append(dict(name=f"{name}_{kind}", nb=nb, wH=w, lam=l, val_score=s, cond=i["cond"], grid_edge=";".join(edge),
                            n_hess=len(TR) if kind == "EFH" else 0, xtb_grad_evals=len(TR) * (97 if kind == "EFH" else 1), **m))
            full = np.zeros(nfull)
            full[keep] = c
            json.dump(dict(type="pair" if name == "pair" else "ace", coeffs=full.tolist(), b0=b0, spec=None if name == "pair" else T.SPECS[name],
                           Z=[int(z) for z in T.Z], wH=w, lam=float(l)), open(HERE / "models" / f"{name}_{kind}.json", "w"))
        # oracles: TS neighbourhood (minus TS_xtb) put into training. Representation upper bound, NOT generalisation.
        ALL = np.concatenate([TR, VA, NB])
        for kind, hid, w in (("EF", [], 0.0), ("EFH", ALL, sel[-1]["wH"])):
            d = Data(B, G, ALL, hid)
            for tag, l in (("sel_lam", sel[-2 if kind == "EF" else -1]["lam"]), ("small", 1e-14)):
                c, b0, i = d.solve(w, l)
                m = ts_metrics(B, c)
                e = evaluate(B, np.concatenate([NB, TS]), c, b0)
                orc.append(dict(name=f"{name}_{kind}", tag=tag, lam=l, wH=w, **{f"insample_{k}": v for k, v in e.items()}, **m))
        # pure in-sample fit on TS_xtb only
        for kind, w in (("H_only", 1.0), ("F+H", 1.0)):
            d = Data(B, G, np.array([iTS, iTS]), np.array([iTS]))
            M = np.vstack([d.RH] if kind == "H_only" else [d.RH, d.RF])
            U, s, Vt = np.linalg.svd(M[:, :-1], full_matrices=False)
            c = (Vt.T @ ((s / (s**2 + 1e-12 * s[0]**2)) * (U.T @ M[:, -1]))) / G
            orc.append(dict(name=f"{name}_{kind}_TSonly", tag="1e-12", **ts_metrics(B, c)))
        # directional supervision vs full Hessian at equal gradient budget (TR only; validated the same way)
        rng = np.random.default_rng(11)
        order = rng.permutation(TR)
        for kind in ("full", "hvp1", "hvp3", "tangent"):
            for budget in (96, 192, 384, 768, 1536):
                # each config: 'full' 96 grads (+1 central E/F), hvp-k 2k grads
                per = 96 if kind == "full" else (2 * int(kind[3:]) if kind.startswith("hvp") else 2)
                n = min(len(TR), max(1, budget // per))
                ids = order[:n]
                R, y = [], []
                for q in ids:
                    Hd = full_hess_dataset(B.H[q], T.dH[q])
                    if kind == "full":
                        continue
                    if kind.startswith("hvp"):
                        V = rng.normal(size=(48, int(kind[3:])))
                        V /= np.linalg.norm(V, axis=0)
                    else:                                # reaction-direction proxy: forming-bond stretch
                        a = T.atoms[q]
                        v = np.zeros((16, 3))
                        for i_, j_ in L.FORM:
                            u = a.positions[i_] - a.positions[j_]
                            u /= np.linalg.norm(u)
                            v[i_] += u
                            v[j_] -= u
                        V = (v / np.linalg.norm(v)).reshape(48, 1)
                    for k in range(V.shape[1]):
                        rows = np.tensordot(Hd[0], V[:, k], axes=([1], [0])) if False else basis_hv(B.H[q], V[:, k])
                        R.append(rows)
                        y.append(T.dH[q] @ V[:, k])
                if kind == "full":
                    d = Data(B, G, TR, ids)
                    grids = [(w, l) for w in (0.3, 1.0, 3.0) for l in (1e-14, 1e-12, 1e-10, 1e-8)]
                    sol = [d.solve(w, l) for w, l in grids]
                else:
                    A = np.concatenate(R) / G
                    Y = np.concatenate(y)
                    sH = np.sqrt((Y**2).mean())
                    RX = Data._r(A / sH / np.sqrt(len(Y)), Y / sH / np.sqrt(len(Y)))
                    d = dEF
                    grids = [(w, l) for w in (0.3, 1.0, 3.0) for l in (1e-14, 1e-12, 1e-10, 1e-8)]
                    sol = [d.solve(0.0, l, extra=np.sqrt(w) * RX) for w, l in grids]
                best = None
                for (w, l), (c, b0, i) in zip(grids, sol):
                    v = {k[4:]: z for k, z in metrics(B, c, b0).items() if k.startswith("val_")}
                    sc = score(v, raw, False)           # validation score WITHOUT Hessian labels: no Hessian cost in selection
                    if best is None or sc < best[0]:
                        best = (sc, w, l, c, b0)
                sc, w, l, c, b0 = best
                m = metrics(B, c, b0)
                hvp.append(dict(name=name, kind=kind, budget=budget, n_cfg=int(n), w=w, lam=l, val_score_EF=sc, **m))
        pd.DataFrame(sel).to_csv(HERE / "results/p3_selected.csv", index=False)
        pd.DataFrame(orc).to_csv(HERE / "results/p3_oracle.csv", index=False)
        pd.DataFrame(hvp).to_csv(HERE / "results/p3_hvp.csv", index=False)
        print(name, "nb", nb, "seconds", round(time.time() - t0), flush=True)


_cache = {}


def basis_hv(Hut, v):
    """(48, nb) = H_basis @ v, from the upper-triangle basis Hessian (1176, nb)."""
    out = np.zeros((48, Hut.shape[1]))
    i, j = IU
    for (a, b, row) in ((i, j, Hut), (j, i, Hut)):
        np.add.at(out, a, (row * v[b][:, None]) if a is i else (row * v[b][:, None]))
    # the diagonal was added twice
    d = np.where(i == j)[0]
    np.subtract.at(out, i[d], Hut[d] * v[i[d]][:, None])
    return out


def full_hess_dataset(Hut, dH):
    return (None, dH)


if __name__ == "__main__":
    main()
