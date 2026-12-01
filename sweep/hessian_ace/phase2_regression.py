#!/usr/bin/env python3
"""Weighted, regularised linear least squares for delta = E_xTB - E_MACE (+F, +H) in any linear basis.
Block-normalised loss (so Hessian rows cannot dominate by count):
  J(c) = wE/nE*sum((dE-e.c)/sE)^2 + wF/nF*sum((dF-f.c)/sF)^2 + wH/nH*sum((dH-h.c)/sH)^2 + lam*||G c||^2
sX = rms of the training residual block (energies mean-centred; intercept unpenalised), nX = #rows.
Hessian rows: all unique upper-triangle elements, off-diagonals sqrt(2) (Frobenius norm of H).
Features are column-scaled by G^-1 = 1/prior (ACE) or 1/rms (pair) before the ridge.
"""
import numpy as np

IU = np.triu_indices(48)
SQ2 = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))


class Block:
    """Feature/target arrays per structure: E (n,nb), F (n,48,nb), H (n,1176,nb); targets dE,dF,dH."""
    def __init__(self, E, F, H, dE, dF, dH):
        self.E, self.F, self.H, self.dE, self.dF, self.dH = E, F, H, dE, dF, dH


def pair_features(basis, atoms_list, hess=True):
    Es, Fs, Hs = [], [], []
    for a in atoms_list:
        E, G, H = basis.eval(a, hess=hess)
        Es.append(E)
        Fs.append(-G)
        Hs.append(H[IU] if hess else None)
    return np.array(Es), np.array(Fs), np.array(Hs) if hess else None


def fit(B, idx, hess_idx, wE, wF, wH, lam, G, hvp=None):
    """hvp: optional dict(rows=(m,nb), y=(m,)) used instead of full H (already divided by scale)"""
    Ec = B.E[idx] - B.E[idx].mean(0)
    dEc = B.dE[idx] - B.dE[idx].mean()
    sE, sF = dEc.std() + 1e-12, np.sqrt((B.dF[idx] ** 2).mean())
    A, y = [], []
    nE, nF = len(idx), B.dF[idx].size
    A.append(Ec * np.sqrt(wE / nE) / sE)
    y.append(dEc * np.sqrt(wE / nE) / sE)
    A.append((B.F[idx] * 1.0).reshape(-1, B.E.shape[1]) * np.sqrt(wF / nF) / sF)
    y.append(B.dF[idx].ravel() * np.sqrt(wF / nF) / sF)
    if wH > 0 and hvp is None and len(hess_idx):
        Y = B.dH[hess_idx][:, IU[0], IU[1]] * SQ2
        sH = np.sqrt((Y ** 2).mean())
        Hh = (B.H[hess_idx] * SQ2[None, :, None]).reshape(-1, B.E.shape[1])
        n = Y.size
        A.append(Hh * np.sqrt(wH / n) / sH)
        y.append(Y.ravel() * np.sqrt(wH / n) / sH)
    if hvp is not None and wH > 0:
        sH = np.sqrt((hvp["y"] ** 2).mean())
        n = len(hvp["y"])
        A.append(hvp["rows"] * np.sqrt(wH / n) / sH)
        y.append(hvp["y"] * np.sqrt(wH / n) / sH)
    A = np.vstack(A) / G[None, :]
    y = np.concatenate(y)
    N = A.T @ A
    s = np.linalg.eigvalsh(N)[-1]
    x = np.linalg.solve(N + lam * s * np.eye(N.shape[0]), A.T @ y)
    c = x / G
    return c, float(B.dE[idx].mean() - B.E[idx].mean(0) @ c), dict(sE=sE, sF=sF, cond=float(np.linalg.cond(N + lam * s * np.eye(len(N)))))


def evaluate(B, idx, c, b0):
    eE = B.E[idx] @ c + b0 - B.dE[idx]
    eF = np.einsum("nik,k->ni", B.F[idx], c) - B.dF[idx]
    eH = (B.H[idx] @ c) - B.dH[idx][:, IU[0], IU[1]] if B.H is not None else None
    out = dict(E_mae=float(abs(eE).mean()), E_rmse=float(np.sqrt((eE**2).mean())),
               F_mae=float(abs(eF).mean()), F_rmse=float(np.sqrt((eF**2).mean())))
    if eH is not None:
        out["H_rmse"] = float(np.sqrt(((eH * SQ2) ** 2).mean()))
    return out
