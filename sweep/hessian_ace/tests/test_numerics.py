"""Derivative consistency + invariance + regression tests (pytest). Independent of hessian_delta/."""
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "corrections"))
import hlib as L  # noqa: E402
from pairwise_delta import PairwiseDelta  # noqa: E402

TS = read(L.OLD / "geoms/TS_xtb.xyz")
RNG = np.random.default_rng(0)


def rand_rot():
    q = np.linalg.qr(RNG.normal(size=(3, 3)))[0]
    return q * np.sign(np.linalg.det(q))


def test_unit_constant():
    assert abs(L.CM - 521.4709) < 0.01
    # sanity: H2-like check of sqrt(eV/A^2/amu)->cm^-1
    assert abs(L.CM / 521.47 - 1) < 1e-4


def test_pair_matches_original():
    B = L.PairBasis()
    O = PairwiseDelta()
    E, G, _ = B.eval(TS)
    Eo, Fo = O._features(TS)
    assert np.allclose(E, Eo) and np.allclose(G, -Fo.reshape(48, -1))


@pytest.mark.parametrize("h", [1e-4])
def test_pair_gradient_and_hessian(h):
    B = L.PairBasis()
    _, G, H = B.eval(TS)
    for i in (0, 7, 20, 47):
        p, q = TS.copy(), TS.copy()
        p.positions.flat[i] += h
        q.positions.flat[i] -= h
        Ep, Gp, _ = B.eval(p, hess=False)
        Em, Gm, _ = B.eval(q, hess=False)
        assert np.allclose((Ep - Em) / (2 * h), G[i], atol=1e-5)
        assert np.allclose((Gp - Gm) / (2 * h), H[i], atol=1e-4)
    assert np.allclose(H, H.transpose(1, 0, 2))


def test_pair_invariances():
    B = L.PairBasis()
    E0 = B.eval(TS, False)[0]
    a = TS.copy()
    a.positions = a.positions @ rand_rot() + RNG.normal(size=3)
    assert np.allclose(B.eval(a, False)[0], E0)
    p = RNG.permutation(16)
    assert np.allclose(B.eval(TS[p], False)[0], E0)


def test_mace_hessian_fd_and_invariance():
    h = 1e-3
    H, asym = L.mace_hess(TS)
    assert asym < 1e-8
    for i in (0, 10, 25, 40):
        p, q = TS.copy(), TS.copy()
        p.positions.flat[i] += h
        q.positions.flat[i] -= h
        fd = -(L.mace_ef(p)[1] - L.mace_ef(q)[1]).ravel() / (2 * h)
        assert abs(fd - H[i]).max() < 5e-4
    # rotation covariance H' = R H R^T (row convention) and translational null vectors
    R = rand_rot()
    a = TS.copy()
    a.positions = a.positions @ R
    K = np.kron(np.eye(16), R)
    assert abs(L.mace_hess(a)[0] - K.T @ H @ K).max() < 1e-6
    T = np.tile(np.eye(3), (16, 1))
    assert abs(H @ T).max() < 1e-8


def test_xtb_hessian_null_vectors():
    H = L.read_xtb_hess(L.OLD / "xtb/TS_xtb")
    T = np.tile(np.eye(3), (16, 1))
    assert abs(H @ T).max() < 5e-3


def test_rotation_not_null_off_stationary():
    """H @ rotation = -(force rotated): zero only at stationary points."""
    H = L.mace_hess(TS)[0]
    f = L.mace_ef(TS)[1]
    for k in range(3):
        e = np.eye(3)[k]
        rot = np.cross(e, TS.positions).ravel()
        assert abs(H @ rot + np.cross(e, f).ravel()).max() < 1e-6


def test_modes_reconstruct_and_count():
    H = L.read_xtb_hess(L.OLD / "xtb/TS_xtb")
    w, fr, Q = L.modes(TS, H)
    assert len(w) == 42
    assert np.allclose(Q.T @ Q, np.eye(42))
    assert abs(fr[0] + 393.98) < 0.1
    assert abs(Q.T @ (np.repeat(TS.get_masses(), 3) ** 0.5 * np.tile([1.0, 0, 0], 16))).max() < 1e-10


def test_mass_weighting_h2o_like():
    """two-atom analytic: omega = sqrt(k/mu)."""
    from ase import Atoms
    a = Atoms("CH", [[0, 0, 0], [1.1, 0, 0]])
    k = 5.0
    H = np.zeros((6, 6))
    for i, j, s in ((0, 0, 1), (3, 3, 1), (0, 3, -1), (3, 0, -1)):
        H[i, j] = s * k
    s = np.repeat(a.get_masses(), 3) ** -0.5
    lam = np.linalg.eigvalsh(H * np.outer(s, s))[-1]
    mu = np.prod(a.get_masses()) / a.get_masses().sum()
    assert abs(lam - k / mu) < 1e-10


def test_kabsch_and_mirror():
    a = TS.copy()
    a.positions = a.positions @ rand_rot() + 3.0
    assert L.rmsd(a, TS) < 1e-8
    assert L.sym_min_rmsd(L.mirror_image(TS, TS), TS) < 0.05


def test_rotate_modes_consistency():
    H = L.read_xtb_hess(L.OLD / "xtb/TS_xtb")
    _, fr, Q = L.modes(TS, H)
    R = rand_rot()
    a = TS.copy()
    a.positions = a.positions @ R
    K = np.kron(np.eye(16), R)
    _, fr2, Q2 = L.modes(a, K.T @ H @ K)
    assert np.allclose(fr, fr2, atol=1e-6)
    o = abs((L.rotate_modes(Q, R) * Q2).sum(0))
    assert o.min() > 0.999


def test_regression_recovers_known_coefficients():
    """Synthetic: E/F/H generated from a known c are recovered by the stacked fit."""
    B = L.PairBasis()
    c = RNG.normal(size=B.nb)
    E, G, H = B.eval(TS)
    iu = np.triu_indices(48)
    A = np.vstack([-G, H[iu]])
    used = abs(A).max(0) > 1e-6
    s = np.linalg.lstsq(A[:, used], A @ c, rcond=None)[0]
    assert np.linalg.norm(A[:, used] @ s - A @ c) < 1e-8
    # only row-space (identifiable) components of c must be recovered
    Vt = np.linalg.svd(A[:, used], full_matrices=False)[2]
    assert np.allclose(Vt @ s, Vt @ c[used], atol=1e-4)
