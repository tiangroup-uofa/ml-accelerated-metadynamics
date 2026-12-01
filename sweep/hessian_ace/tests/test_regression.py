"""Regression correctness and (if Julia + JLPROJ are available) ACE basis derivative consistency."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hlib as L  # noqa: E402

HAVE = (ROOT / "data/feat_pair.npz").exists() and "JLPROJ" in os.environ
IU = np.triu_indices(48)


@pytest.mark.skipif(not HAVE, reason="features not built")
def test_qr_solver_matches_lstsq_and_weights():
    import phase3_run as R
    B, G, keep, _ = R.prepare("pair")
    d = R.Data(B, G, R.TR, R.TR)
    c, b0, _ = d.solve(1.0, 1e-20)
    S, n = R.SQ2, len(R.TR)
    Ec = (B.E[R.TR] - B.E[R.TR].mean(0)) / G
    yE = B.dE[R.TR] - B.dE[R.TR].mean()
    F, yF = B.F[R.TR].reshape(-1, B.E.shape[1]) / G, B.dF[R.TR].ravel()
    H = (B.H[R.TR] * S[None, :, None] / G).reshape(-1, B.E.shape[1])
    Y = (B.dH[R.TR][:, IU[0], IU[1]] * S).ravel()
    blocks = [(Ec, yE, yE.std() + 1e-12), (F, yF, np.sqrt((yF**2).mean())), (H, Y, np.sqrt((Y**2).mean()))]
    A = np.vstack([a / s / np.sqrt(len(y)) for a, y, s in blocks])
    y = np.concatenate([y / s / np.sqrt(len(y)) for a, y, s in blocks])
    x = np.linalg.lstsq(A, y, rcond=None)[0] / G
    assert np.allclose(x, c, rtol=1e-8)
    # block normalisation: each block's target has unit mean square before weighting
    for a, yy, s in blocks:
        assert abs((yy / s / np.sqrt(len(yy))) @ (yy / s / np.sqrt(len(yy))) - 1) < 1e-6


@pytest.mark.skipif(not HAVE, reason="features not built")
def test_frobenius_packing_and_hvp():
    import phase3_run as R
    B, *_ = R.prepare("pair")
    rng = np.random.default_rng(0)
    c, v = rng.normal(size=B.H.shape[2]), rng.normal(size=48)
    h = B.H[3] @ c
    Hf = R.full_hess(h)
    assert np.isclose(((h * R.SQ2) ** 2).sum(), (Hf**2).sum())
    assert np.allclose(R.basis_hv(B.H[3], v) @ c, Hf @ v)


@pytest.mark.skipif("JL" not in os.environ or "JLPROJ" not in os.environ, reason="Julia not configured")
def test_ace_basis_derivatives_and_invariance(tmp_path):
    a = read(L.OLD / "geoms/TS_xtb.xyz")
    h = 1e-3
    X = [a.positions.copy()]
    for i in (0, 25):
        for s in (1, -1):
            b = a.positions.copy().ravel()
            b[i] += s * h
            X.append(b.reshape(16, 3))
    rng = np.random.default_rng(3)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    X.append(a.positions @ q + 1.5)
    np.savez(tmp_path / "i.npz", X=np.array(X), Z=a.numbers.astype(np.int64), hess=np.array([1]))
    json.dump(dict(order=2, totaldegree=6, rcut=4.0), open(tmp_path / "s.json", "w"))
    subprocess.run([os.environ["JL"], "-t", "8", "--project=" + os.environ["JLPROJ"], str(ROOT / "ace_basis.jl"),
                    str(tmp_path / "s.json"), str(tmp_path / "i.npz"), str(tmp_path / "o.npz")], check=True, stderr=subprocess.DEVNULL)
    with np.load(tmp_path / "o.npz") as o:
        E, F, H = o["E"], o["F"], o["H"]
    assert abs(E[-1] - E[0]).max() / abs(E[0]).max() < 1e-10
    Hf = np.zeros((48, 48, E.shape[1]))
    for k, (i, j) in enumerate(zip(*IU)):
        Hf[i, j] = Hf[j, i] = H[0, k]
    for n, i in enumerate((0, 25)):
        assert abs(-(E[1 + 2*n] - E[2 + 2*n]) / (2*h) - F[0, i]).max() < 1e-3
        assert abs(-(F[1 + 2*n] - F[2 + 2*n]) / (2*h) - Hf[i]).max() < 1e-2
