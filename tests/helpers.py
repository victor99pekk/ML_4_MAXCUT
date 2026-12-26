import subprocess
import sys
from pathlib import Path

import numpy as np

from solvers import cut_value

ROOT = Path(__file__).resolve().parents[1]


def run_script(script, cwd, **options):
    args = [str(a) for k, v in options.items() for a in (f"--{k}", v)]
    done = subprocess.run([sys.executable, ROOT / script, *args], cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def random_graph(n, seed, signed=False):
    """Complete graph with normal (signed) or uniform [0, 1] weights."""
    rng = np.random.default_rng(seed)
    W = np.triu(rng.normal(size=(n, n)) if signed else rng.random((n, n)), 1)
    return W + W.T


def brute_force(W):
    n = len(W)
    codes = np.arange(1 << (n - 1))[:, None]
    S = np.hstack([np.ones((len(codes), 1)), 1 - 2.0 * ((codes >> np.arange(n - 1)) & 1)])
    return cut_value(W, S).max()
