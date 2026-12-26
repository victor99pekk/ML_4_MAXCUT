
"""
gwmaxcut.py — Goemans–Williamson Max-Cut (SDP + randomized rounding).

Usage (Python):
    import numpy as np
    from gwmaxcut import solve, cut_value

    # W: symmetric (n x n) numpy array, diag=0
    s = np.random.default_rng(0)
    n = 20
    W = (s.random((n, n)) < 0.3).astype(float)
    W = np.triu(W, 1); W += W.T  # make symmetric adjacency
    np.fill_diagonal(W, 0.0)

    result = solve(W, trials=256, solver="SCS", seed=0, polish=True)
    print("GW value:", result["value"])
    print("SDP upper bound:", result["sdp_ub"])
    print("labels (±1):", result["labels"])

CLI (CSV in/out):
    python -m gwmaxcut --in path/to/adjacency.csv --trials 512 --out partition.txt

Weights may be negative, but the 0.878 guarantee holds only when all weights are nonnegative.

Dependencies:
    - numpy
    - cvxpy  (and a solver backend such as SCS (default), or MOSEK if licensed)
"""

from __future__ import annotations
import argparse
from typing import Optional, Tuple, Dict, Any

import numpy as np
import cvxpy as cp

from solvers import cut_value, one_flip


__all__ = [
    "solve",
    "solve_sdp",
    "round_vectors",
    "cut_value",
]


# -------------------------- helpers --------------------------
def _symmetrize_clean(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=float)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W


# -------------------------- SDP --------------------------
def solve_sdp(W: np.ndarray, solver: str = "SCS", eps: float = 1e-5, verbose: bool = False) -> Tuple[np.ndarray, float]:
    """
    Solve the Goemans-Williamson SDP: maximise sum_{i<j} W_ij (1 - v_i . v_j) / 2 over unit vectors.

    Returns:
        V: (n x n), row i is the vector v_i
        upper_bound: no cut can exceed this value, even if the solver stopped early
    """
    W = _symmetrize_clean(W)
    n = W.shape[0]
    scale = np.abs(W).max() or 1.0  # the solver's tolerance is absolute, so solve for weights in [-1, 1]
    X = cp.Variable((n, n), PSD=True)
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(W / scale, X))), [cp.diag(X) == 1])
    prob.solve(solver=solver, verbose=verbose, **({"eps": eps} if solver.upper() == "SCS" else {}))
    if X.value is None:
        raise RuntimeError("SDP did not return a solution. Try another solver or relax tolerances.")

    eigvals, eigvecs = np.linalg.eigh(0.5 * (X.value + X.value.T))
    V = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))
    V /= np.linalg.norm(V, axis=1, keepdims=True)

    # Weak duality: for every vector d, each cut is at most
    # sum(W)/4 + sum(d) + n * lambda_max(-W/4 - diag(d)). This d is optimal when V is.
    d = -0.25 * np.sum(W * (V @ V.T), axis=1)
    upper_bound = 0.25 * W.sum() + d.sum() + n * np.linalg.eigvalsh(-0.25 * W - np.diag(d))[-1]
    return V, float(upper_bound)


# -------------------------- rounding --------------------------
def round_vectors(V: np.ndarray, trials: int, rng: np.random.Generator) -> np.ndarray:
    """Cut the rows of V with `trials` random hyperplanes. Returns ±1 labels (trials x n)."""
    return np.where(rng.normal(size=(trials, V.shape[1])) @ V.T >= 0, 1, -1)


# -------------------------- main solver --------------------------
def solve(
    W: np.ndarray,
    trials: int = 256,
    solver: str = "SCS",
    seed: Optional[int] = None,
    polish: bool = True,
    solver_eps: float = 1e-5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Goemans–Williamson Max-Cut via SDP + random hyperplane rounding.

    Args:
        W: (n x n) symmetric weights, diagonal 0
        trials: number of random hyperplanes
        solver: "SCS" (default) or e.g. "MOSEK" if installed
        seed: RNG seed
        polish: if True, run 1-flip local search on every rounded partition
        solver_eps: tolerance for SCS
        verbose: pass to cvxpy solver

    Returns:
        dict with keys:
            - labels: ±1 int array (best found)
            - value: cut value achieved by labels
            - sdp_ub: upper bound on the optimal cut
            - V: SDP solution, row i is the unit vector of node i
    """
    W = _symmetrize_clean(W)
    V, upper_bound = solve_sdp(W, solver, solver_eps, verbose)
    labels = round_vectors(V, trials, np.random.default_rng(seed))
    labels, cuts = one_flip(W, labels) if polish else (labels, cut_value(W, labels))
    best = cuts.argmax()
    return {"labels": labels[best], "value": float(cuts[best]), "sdp_ub": upper_bound, "V": V}


# -------------------------- CLI --------------------------
def _read_csv_matrix(path: str) -> np.ndarray:
    import csv
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            rows.append([float(x) for x in row])
    W = np.array(rows, dtype=float)
    # If CSV is a flattened upper triangle or a vector, user should preprocess;
    # here we assume a square matrix file.
    if W.shape[0] != W.shape[1]:
        raise ValueError("CSV must contain a square matrix (n x n).")
    return _symmetrize_clean(W)


def _write_partition(path: str, labels: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(" ".join(map(str, labels.tolist())) + "\n")


def _main():
    p = argparse.ArgumentParser(description="Goemans–Williamson Max-Cut (SDP + randomized rounding)")
    p.add_argument("--in", dest="inp", required=True, help="Path to CSV adjacency/weight matrix (n x n)")
    p.add_argument("--trials", type=int, default=256, help="Number of random hyperplanes for rounding")
    p.add_argument("--solver", type=str, default="SCS", help="cvxpy solver name (e.g., SCS, MOSEK)")
    p.add_argument("--seed", type=int, default=None, help="RNG seed")
    p.add_argument("--no-polish", action="store_true", help="Disable 1-flip local search polish")
    p.add_argument("--out", type=str, default=None, help="Optional output file for labels (±1)")
    args = p.parse_args()

    W = _read_csv_matrix(args.inp)
    res = solve(W, trials=args.trials, solver=args.solver, seed=args.seed, polish=(not args.no_polish))
    print(f"GW cut value: {res['value']:.6f}")
    print(f"SDP upper bound: {res['sdp_ub']:.6f}")
    print("labels (±1):", " ".join(map(str, res["labels"].tolist())))

    if args.out:
        _write_partition(args.out, res["labels"])
        print(f"Wrote labels to: {args.out}")


if __name__ == "__main__":
    _main()
