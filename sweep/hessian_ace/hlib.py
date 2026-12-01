#!/usr/bin/env python3
"""Shared numerics for the Hessian / ACE delta study. Units: eV, Angstrom, amu.

Written independently of sweep/hessian_delta/hessian_analysis.py: the pairwise basis,
its first AND second derivatives are analytic and vectorised here (the older code used
finite differences), and vibrational projection uses an explicit 42-dim internal basis.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
from ase.units import Bohr, Hartree
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "hessian_delta"
CORR = HERE.parent / "corrections"
KC = 23.060548
# sqrt(eV/A^2/amu) -> cm^-1 from CODATA constants
CM = np.sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27) / (2 * np.pi * 2.99792458e10)
FORM = [(0, 5), (3, 4)]
H2EV, B2A = Hartree, Bohr


# --------------------------------------------------------------------- xTB (CLI)
def _xtb_env(threads):
    return dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_STACKSIZE="512M")


def _engrad(d):
    L = [s for s in (d / "in.engrad").read_text().split("\n")
         if s.strip() and not s.startswith("#")]
    n = int(L[0])
    return float(L[1]) * H2EV, -np.array([float(x) for x in L[2:2 + 3 * n]]).reshape(n, 3) * H2EV / B2A


def xtb_ef(atoms, acc=0.01, threads=1, keep=None):
    with tempfile.TemporaryDirectory() as t:
        d = Path(keep) if keep else Path(t)
        d.mkdir(parents=True, exist_ok=True)
        write(d / "in.xyz", Atoms(atoms.get_chemical_symbols(), atoms.positions), format="xyz")
        r = subprocess.run([os.environ["XTB"], "in.xyz", "--gfn", "2", "--grad", "--acc", str(acc), "--norestart"],
                           cwd=d, capture_output=True, text=True, env=_xtb_env(threads), errors="replace")
        if r.returncode != 0 or not (d / "in.engrad").exists():
            raise RuntimeError("xtb failed: " + r.stdout[-400:] + r.stderr[-400:])
        return _engrad(d)


def xtb_ef_many(list_atoms, workers=12, acc=0.01):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda a: xtb_ef(a, acc), list_atoms))


def xtb_hessian(atoms, h=0.005, workers=12, acc=0.01, scheme="central"):
    """Own finite-difference Hessian (independent of `xtb --hess`). h in Angstrom."""
    n = len(atoms)
    disp = []
    for i in range(3 * n):
        for sg in ((1, -1) if scheme == "central" else (1,)):
            a = atoms.copy()
            a.positions.flat[i] += sg * h
            disp.append(a)
    if scheme == "forward":
        disp.append(atoms.copy())
    f = [x[1].ravel() for x in xtb_ef_many(disp, workers, acc)]
    if scheme == "central":
        H = np.array([-(f[2 * i] - f[2 * i + 1]) / (2 * h) for i in range(3 * n)])
    else:
        H = np.array([-(f[i] - f[-1]) / h for i in range(3 * n)])
    return 0.5 * (H + H.T), float(abs(H - H.T).max())


def read_xtb_hess(d):
    t = (Path(d) / "hessian").read_text().split("$hessian")[1].split("$")[0]
    n3 = int(round(np.sqrt(len(t.split()))))
    h = np.array(t.split(), float).reshape(n3, n3)
    return 0.5 * (h + h.T) * H2EV / B2A**2


class XTBCLI(Calculator):
    implemented_properties = ["energy", "forces", "free_energy"]
    ncalls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = xtb_ef(atoms)
        self.ncalls += 1
        self.results = {"energy": e, "free_energy": e, "forces": f}


# --------------------------------------------------------------------- pairwise basis
class PairBasis:
    """Same functional form/ordering as corrections/pairwise_delta.py, but returns
    E (nb), G=dE/dx (3N,nb) and H=d2E/dx2 (3N,3N,nb), all analytic."""
    def __init__(self, cutoff=3.6, n_rbf=8, rmin=0.7,
                 pair_types=(("C", "C"), ("C", "H"), ("C", "O"), ("H", "H"), ("H", "O"), ("O", "O"))):
        self.cutoff, self.n_rbf = cutoff, n_rbf
        self.mu = np.linspace(rmin, cutoff, n_rbf)
        self.beta = 1.0 / ((self.mu[1] - self.mu[0]) ** 2 + 1e-9)
        self.pt = {t: i for i, t in enumerate(pair_types)}
        self.nb = len(pair_types) * n_rbf

    def radial(self, r):
        g = np.exp(-self.beta * (r - self.mu) ** 2)
        g1 = -2 * self.beta * (r - self.mu) * g
        g2 = (-2 * self.beta + 4 * self.beta**2 * (r - self.mu) ** 2) * g
        x = r / self.cutoff
        f = 0.5 * (np.cos(np.pi * x) + 1)
        f1 = -0.5 * np.pi / self.cutoff * np.sin(np.pi * x)
        f2 = -0.5 * (np.pi / self.cutoff) ** 2 * np.cos(np.pi * x)
        return g * f, g1 * f + g * f1, g2 * f + 2 * g1 * f1 + g * f2

    def eval(self, atoms, hess=True):
        pos, sym = atoms.positions, atoms.get_chemical_symbols()
        n = len(pos)
        E = np.zeros(self.nb)
        G = np.zeros((3 * n, self.nb))
        H = np.zeros((3 * n, 3 * n, self.nb)) if hess else None
        for i in range(n):
            for j in range(i + 1, n):
                idx = self.pt.get(tuple(sorted((sym[i], sym[j]))))
                d = pos[i] - pos[j]
                r = np.linalg.norm(d)
                if idx is None or r >= self.cutoff or r < 1e-6:
                    continue
                s = slice(idx * self.n_rbf, (idx + 1) * self.n_rbf)
                p, p1, p2 = self.radial(r)
                u = d / r
                E[s] += p
                G[3*i:3*i+3, s] += np.outer(u, p1)
                G[3*j:3*j+3, s] -= np.outer(u, p1)
                if hess:
                    uu = np.outer(u, u)
                    b = uu[..., None] * p2 + (np.eye(3) - uu)[..., None] * (p1 / r)
                    for a, c, sg in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                        H[3*a:3*a+3, 3*c:3*c+3, s] += sg * b
        return E, G, H


# --------------------------------------------------------------------- MACE
_MACE = None


def mace_calc(threads=4):
    global _MACE
    if _MACE is None:
        import torch
        torch.set_num_threads(threads)
        from mace.calculators import mace_off
        _MACE = mace_off(model="small", device=os.environ.get("MACE_DEVICE", "cpu"), default_dtype="float64")
    return _MACE


def mace_ef(atoms):
    c = mace_calc()
    a = atoms.copy()
    a.calc = c
    return a.get_potential_energy(), a.get_forces()


def mace_hess(atoms):
    a = atoms.copy()
    h = mace_calc().get_hessian(a).reshape(3 * len(a), -1)
    return 0.5 * (h + h.T), float(abs(h - h.T).max())


class Model:
    """E,F,H of: xTB | MACE | MACE + pair(c) ; `corr`: None or coefficient vector."""
    def __init__(self, name, coeffs=None, basis=None, kind="mace"):
        self.name, self.c, self.basis, self.kind = name, coeffs, basis, kind

    def ef(self, atoms):
        if self.kind == "xtb":
            return xtb_ef(atoms)
        e, f = mace_ef(atoms)
        if self.c is not None:
            E, G, _ = self.basis.eval(atoms, hess=False)
            e, f = e + E @ self.c, f - (G @ self.c).reshape(-1, 3)
        return e, f

    def hess(self, atoms):
        if self.kind == "xtb":
            return xtb_hessian(atoms)[0]
        h = mace_hess(atoms)[0]
        if self.c is not None:
            h = h + self.basis.eval(atoms)[2] @ self.c
        return h

    def ase(self):
        m = self

        class C(Calculator):
            implemented_properties = ["energy", "forces", "free_energy"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                e, f = m.ef(atoms)
                self.results = {"energy": float(e), "free_energy": float(e), "forces": f}
        return C()


# --------------------------------------------------------------------- geometry/modes
def forming(a):
    return [float(a.get_distance(*p)) for p in FORM]


def kabsch(X, Y, w=None):
    """proper rotation R (row-vector convention X@R ~ Y), centred; returns R, rmsd, cx, cy"""
    w = np.ones(len(X)) if w is None else w
    cx, cy = (X * w[:, None]).sum(0) / w.sum(), (Y * w[:, None]).sum(0) / w.sum()
    u, s, vt = np.linalg.svd((X - cx).T @ ((Y - cy) * w[:, None]))
    D = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = u @ D @ vt
    rmsd = np.sqrt((w * (((X - cx) @ R - (Y - cy)) ** 2).sum(1)).sum() / w.sum())
    return R, float(rmsd), cx, cy


def rmsd(a, b, heavy=False):
    X, Y = a.positions, b.positions
    if heavy:
        k = np.array(a.get_chemical_symbols()) != "H"
        X, Y = X[k], Y[k]
    return kabsch(X, Y)[1]


def cs_permutation(ts):
    """Atom permutation of the approximate Cs mirror of the DA TS (swaps 0<->3, 1<->2, 4<->5)."""
    X = ts.positions - ts.positions.mean(0)
    heavy = {0: 3, 3: 0, 1: 2, 2: 1, 4: 5, 5: 4}
    n = (X[3] - X[0]) / np.linalg.norm(X[3] - X[0])
    Xr = X - 2 * np.outer(X @ n, n)               # reflect through plane normal to 0->3
    perm = np.zeros(len(X), int)
    for k, v in heavy.items():
        perm[k] = v
    hs = [i for i, s in enumerate(ts.get_chemical_symbols()) if s == "H"]
    D = np.linalg.norm(Xr[hs][:, None] - X[hs][None], axis=2)
    r, c = linear_sum_assignment(D)
    for i, j in zip(r, c):
        perm[hs[i]] = hs[j]
    return perm, n


def mirror_image(a, ref):
    """Symmetry-equivalent copy of `a` (permute + mirror) using ref's Cs element."""
    perm, _ = cs_permutation(ref)
    X = a.positions.copy()
    X[:, 0] *= -1                                 # any improper op; rotation fixed by Kabsch
    b = a.copy()
    b.positions[:] = X[perm]
    return b


def sym_min_rmsd(a, ref, heavy=False):
    return min(rmsd(a, ref, heavy), rmsd(mirror_image(a, ref), ref, heavy))


def vib_basis(atoms):
    """(48,42) orthonormal mass-weighted basis orthogonal to the 6 trans/rot vectors."""
    m = atoms.get_masses()
    s = np.sqrt(np.repeat(m, 3))
    x = atoms.positions - (atoms.positions * m[:, None]).sum(0) / m.sum()
    V = []
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1
        V += [np.tile(e, len(m)) * s, np.cross(e, x).ravel() * s]
    Q = np.linalg.qr(np.array(V).T)[0]
    U = np.linalg.svd(np.eye(3 * len(m)) - Q @ Q.T)[0][:, :3 * len(m) - 6]
    return U


def modes(atoms, H):
    """42 vibrational modes: (lambda [eV/A^2/amu], freqs [cm^-1], Q (48,42) mass-weighted)."""
    s = np.repeat(atoms.get_masses(), 3) ** -0.5
    U = vib_basis(atoms)
    w, v = np.linalg.eigh(U.T @ (H * np.outer(s, s)) @ U)
    return w, np.sign(w) * np.sqrt(abs(w)) * CM, U @ v


def cart(atoms, q):
    c = q * np.repeat(atoms.get_masses(), 3) ** -0.5
    return c / np.linalg.norm(c)


def rotate_modes(Q, R):
    return (Q.reshape(-1, 3, Q.shape[1]).transpose(0, 2, 1) @ R).transpose(0, 2, 1).reshape(Q.shape)


# --------------------------------------------------------------------- saddle search
def saddle(model, a0, fmax=1e-4, steps=120, trust=0.15, follow=None, log=None):
    """Partitioned-RFO with the EXACT model Hessian every step (internal basis only).
    Returns dict; `converged` only if max atomic force < fmax."""
    a = a0.copy()
    prev = None
    hist = []
    for it in range(steps):
        e, f = model.ef(a)
        fm = float(np.linalg.norm(f, axis=1).max())
        hist.append((it, float(e), fm))
        if log:
            log.write(f"{it} {e:.6f} {fm:.2e} {forming(a)}\n")
            log.flush()
        H = model.hess(a)
        w, fr, Q = modes(a, H)
        if fm < fmax:
            return dict(converged=True, atoms=a, energy=float(e), fmax=fm, steps=it, w=w, freqs=fr, Q=Q, H=H)
        s = np.repeat(a.get_masses(), 3) ** -0.5
        g = Q.T @ (-f.ravel() * s)
        k = 0 if prev is None else int(np.argmax(abs(Q.T @ prev)))
        if prev is None and follow is not None:
            k = int(np.argmax(abs(Q.T @ follow)))
        prev = Q[:, k]
        step = np.zeros(len(w))
        # maximise along k, minimise elsewhere (RFO shifts)
        gk, wk = g[k], w[k]
        lp = 0.5 * wk + 0.5 * np.sqrt(wk**2 + 4 * gk**2)
        step[k] = -gk / (wk - lp) if abs(wk - lp) > 1e-12 else 0
        o = [i for i in range(len(w)) if i != k]
        A = np.zeros((len(o) + 1,) * 2)
        A[:-1, :-1] = np.diag(w[o])
        A[:-1, -1] = A[-1, :-1] = g[o]
        ln = np.linalg.eigvalsh(A)[0]
        step[o] = -g[o] / (w[o] - ln)
        dx = (Q @ step) * s
        nrm = np.linalg.norm(dx)
        if nrm > trust:
            dx *= trust / nrm
        a.positions += dx.reshape(-1, 3)
    return dict(converged=False, atoms=a, energy=float(e), fmax=fm, steps=steps, w=w, freqs=fr, Q=Q, H=H)


def relax(model, a0, fmax=2e-3, steps=600, maxstep=0.06):
    from ase.optimize import BFGS
    a = a0.copy()
    a.calc = model.ase()
    d = BFGS(a, logfile=None, maxstep=maxstep)
    ok = d.run(fmax=fmax, steps=steps)
    f = a.get_forces()
    e = float(a.get_potential_energy())
    b = a.copy()
    b.calc = None
    return dict(atoms=b, energy=e, fmax=float(np.linalg.norm(f, axis=1).max()), converged=bool(ok), steps=d.nsteps)


def load_old_models():
    """Every model of the first pilot, rebuilt from saved coefficients."""
    S = json.load(open(OLD / "results/summary.json"))["coeffs"]
    B = PairBasis()
    return {k: Model(k, None if c is None else np.array(c), B) for k, c in S.items()}
