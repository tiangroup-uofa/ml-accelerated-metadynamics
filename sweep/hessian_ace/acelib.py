#!/usr/bin/env python3
"""Models built on MACE + {PairBasis | linear ACE} with fitted coefficients, loadable by name.
models/<safe name>.json : {"type":"pair"|"ace", "coeffs":[...], "b0":..., "spec":{...}, "Z":[...]}"""
import json
import subprocess
from pathlib import Path

import numpy as np

import hlib as L

HERE = Path(__file__).resolve().parent
import os
JL = os.environ.get("JL", "julia")


class ACEServer:
    """Persistent Julia evaluator (one process per model)."""
    def __init__(self, path, threads=4):
        env = dict(os.environ)
        self.p = subprocess.Popen([JL, f"-t{threads}", "--heap-size-hint=500M", "--project=" + os.environ.get("JLPROJ", ""), str(HERE / "ace_server.jl"), str(path)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        while True:
            line = self.p.stdout.readline()
            if line.startswith("READY"):
                break
            if not line:
                raise RuntimeError("ACE server died")

    def call(self, X, hess=False, h=1e-3):
        self.p.stdin.write(f"efh {h}\n" if hess else "ef\n")
        self.p.stdin.write(" ".join(f"{v:.15g}" for v in np.asarray(X).ravel()) + "\n")
        self.p.stdin.flush()
        t = self.p.stdout.readline().split()
        iF = t.index("F")
        e = float(t[1])
        n3 = X.size
        f = np.array(t[iF + 1:iF + 1 + n3], float)
        H = np.array(t[t.index("H") + 1:], float).reshape(n3, n3) if hess else None
        return e, f, H

    def close(self):
        self.p.terminate()


class ACEModel(L.Model):
    """MACE + linear ACE (b0 constant offset is irrelevant for geometry)"""
    def __init__(self, name, path, threads=4):
        super().__init__(name)
        self.server = ACEServer(path, threads)

    def ef(self, atoms):
        e, f = L.mace_ef(atoms)
        de, df, _ = self.server.call(atoms.positions)
        return e + de, f + df.reshape(-1, 3)

    def hess(self, atoms):
        h = L.mace_hess(atoms)[0]
        return h + self.server.call(atoms.positions, hess=True)[2]


def safe(n):
    return n.replace("(", "_").replace(")", "").replace("+", "_")


def load(name):
    p = HERE / "models" / f"{safe(name)}.json"
    d = json.load(open(p))
    if d["type"] == "pair":
        return L.Model(name, np.array(d["coeffs"]), L.PairBasis())
    return ACEModel(name, p)
