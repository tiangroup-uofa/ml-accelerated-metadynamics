#!/usr/bin/env python3
"""run_queue.py NPAR SCRIPT NAME... : run SCRIPT once per NAME, NPAR at a time; skip if result exists."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
npar, script, names = int(sys.argv[1]), sys.argv[2], sys.argv[3:]


def go(n):
    s = n.replace("(", "_").replace(")", "").replace("+", "_")
    with open(HERE / f"logs/run_{s}.out", "w") as f:
        r = subprocess.run([sys.executable, "-W", "ignore", script, n], cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS="4"))
    print(n, r.returncode, flush=True)


with ThreadPoolExecutor(npar) as ex:
    list(ex.map(go, names))
