"""Max-cut solvers used to label graphs that have no planted solution."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


def cut_value(W, s):
    """Cut value of ±1 labels s, or of each row of s."""
    s = np.asarray(s, dtype=float)
    return 0.25 * (W.sum() - np.sum((s @ W) * s, axis=-1))


def multistart_1flip(W, starts, rng):
    """
    Steepest-ascent 1-flip local search from `starts` random partitions, run as one batch.
    W must be symmetric with a zero diagonal. Weights may be negative.
    Returns: labels (starts, n) in ±1, cut values (starts,).
    """
    S = rng.choice([-1.0, 1.0], size=(starts, len(W)))
    field = S @ W
    tol = 1e-9 * np.abs(W).sum(axis=1).max()
    while True:
        gain = S * field  # change in cut value when that node switches side
        node = gain.argmax(axis=1)
        rows = np.flatnonzero(gain[np.arange(starts), node] > tol)
        if rows.size == 0:
            return S.astype(int), cut_value(W, S)
        node = node[rows]
        field[rows] -= 2 * S[rows, node, None] * W[node]
        S[rows, node] *= -1


def exact_max_cut(W, time_limit=60.0):
    """
    Solve max-cut as a mixed-integer program with HiGHS. Weights may be negative.
    Returns: (±1 labels or None, whether the labels are proven optimal).
    """
    n = len(W)
    I, J = np.nonzero(np.triu(W, 1))
    m = len(I)
    e = np.arange(m)

    def constraint(si, sj, sy, upper):
        """si*x_i + sj*x_j + sy*y_ij <= upper for every edge ij."""
        A = sp.csr_matrix((np.r_[np.full(m, si), np.full(m, sj), np.full(m, sy)],
                           (np.r_[e, e, e], np.r_[I, J, n + e])), (m, n + m))
        return LinearConstraint(A, -np.inf, upper)

    # Variables: node sides x, then y_ij, which these constraints force to |x_i - x_j|.
    constraints = [constraint(-1, -1, 1, 0), constraint(1, 1, 1, 2),
                   constraint(1, -1, -1, 0), constraint(-1, 1, -1, 0)]
    upper = np.ones(n + m)
    upper[0] = 0  # swapping sides changes nothing, so fix node 0
    result = milp(np.r_[np.zeros(n), -W[I, J]], constraints=constraints, bounds=Bounds(0, upper),
                  integrality=np.r_[np.ones(n), np.zeros(m)], options={"time_limit": time_limit})
    if result.x is None:
        return None, False
    return np.where(result.x[:n] > 0.5, -1, 1), result.status == 0


def best_known_cut(W, rng, starts=1000, exact_seconds=0.0):
    """
    Best cut from 1-flip local search and, if exact_seconds > 0, the exact solver.
    Returns: (±1 labels, whether they are proven optimal).
    """
    labels, cuts = multistart_1flip(W, starts, rng)
    best = labels[cuts.argmax()]
    if exact_seconds > 0:
        exact, proven = exact_max_cut(W, exact_seconds)
        if proven or (exact is not None and cut_value(W, exact) > cuts.max()):
            return exact, proven
    return best, False
