"""Tests for the topology study that need no model downloads or Julia (pytest)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "hessian_ace")]
import hlib as L  # noqa: E402
import p3_data as P3  # noqa: E402
from ase.io import read  # noqa: E402


def test_directions_are_unit_and_free_of_rigid_motion():
    D = P3.D
    for s in ("A", "B"):
        for k in P3.ELIG[s][::3]:
            x = D["X"][P3.scan[k]]
            B = P3.directions(s, k, x)
            assert B.shape == (3, 48)
            assert np.allclose(np.linalg.norm(B, axis=1), 1)
            y = x - x.mean(0)
            for v in B:
                assert abs(v.reshape(16, 3).sum(0)).max() < 1e-8
                assert abs(np.cross(y, v.reshape(16, 3)).sum(0)).max() < 1e-6


def test_strict_setting_excludes_ts_neighbourhood():
    assert set(P3.ELIG["A"]).isdisjoint({8, 9, 10, 11, 12})
    assert 10 not in P3.ELIG["B"]


def test_pools_respect_strict_rule():
    f = ROOT / "data/pools.npz"
    if not f.exists():
        pytest.skip("pools not built")
    Z = np.load(f)
    tsx = L.Atoms(numbers=P3.Z, positions=P3.TSX)
    for k in ("A_rand", "A_targ"):
        keep = Z[f"{k}_keep"]
        r = [L.rmsd(L.Atoms(numbers=P3.Z, positions=x), tsx) for x in Z[f"{k}_X"][keep][::40]]
        assert min(r) >= 0.12 - 1e-9
        assert set(Z[f"{k}_parent"]).isdisjoint({8, 9, 10, 11, 12})


def test_hvp_from_packed_hessian():
    import p4_fit as P4
    rng = np.random.default_rng(0)
    h = rng.normal(size=(1176, 5))
    c, v = rng.normal(size=5), rng.normal(size=48)
    assert np.allclose(P4.hv(h, v) @ c, P4.full(h @ c) @ v)


def test_grouped_folds_and_one_se():
    import p4_fit as P4
    f = P4.make_folds(range(14))
    assert sorted(sum(f, [])) == list(range(14)) and len(f) == 7
    grid = [1, 2, 3, 4, 5]
    j, i = P4.one_se(np.array([1.0, 0.9, 0.95, 1.2, 2.0]), np.full(5, 0.1), grid)
    assert i == 1 and j == 2                       # strongest regularisation within one SE of the minimum


def test_stored_topology_records_failures():
    fs = list((ROOT / "results/topo").glob("*.json"))
    if not fs:
        pytest.skip("no topology results")
    for f in fs:
        d = json.load(open(f))
        n = 22 if not d.get("quick") else 7
        assert len(d["sella"]) == n
        for s in d["sella"]:
            assert "failure" in s                 # every run carries an explicit outcome
        for s in d["saddles"]:
            assert s["n_imag"] == 1 and s["fmax"] < d["tol"] * 1.02


def test_xtb_reference_is_single_concerted_saddle():
    f = ROOT / "results/topo/xTB.json"
    if not f.exists():
        pytest.skip("not run")
    d = json.load(open(f))
    assert d["concerted_saddles"] == [0] and len(d["saddles"]) == 1
    assert all(s["failure"] is None for s in d["sella"])
