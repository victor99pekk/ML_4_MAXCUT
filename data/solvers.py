"""Max-cut solvers, used as baselines and to label graphs that have no planted solution."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


def cut_value(W, s):
    """Cut value of ±1 labels s, or of each row of s."""
    s = np.asarray(s, dtype=float)
    return 0.25 * (W.sum() - np.sum((s @ W) * s, axis=-1))


def random_partitions(count, n, rng):
    return rng.choice([-1.0, 1.0], size=(count, n))


def one_flip(W, S):
    """
    Steepest-ascent 1-flip local search from each row of S (±1), run as one batch.
    W must be symmetric with a zero diagonal. Weights may be negative.
    Returns: labels, one row per row of S, and their cut values.
    """
    S = np.array(S, dtype=float)
    each = np.arange(len(S))
    field = S @ W
    tol = 1e-9 * np.abs(W).sum(axis=1).max()
    while True:
        gain = S * field  # change in cut value when that node switches side
        node = gain.argmax(axis=1)
        rows = np.flatnonzero(gain[each, node] > tol)
        if rows.size == 0:
            return S.astype(int), cut_value(W, S)
        node = node[rows]
        field[rows] -= 2 * S[rows, node, None] * W[node]
        S[rows, node] *= -1


def multistart_1flip(W, starts, rng):
    """1-flip local search from `starts` random partitions. Returns: labels (starts, n), cuts (starts,)."""
    return one_flip(W, random_partitions(starts, len(W), rng))


def tabu_search(W, starts, steps, rng):
    """
    Tabu search from `starts` random partitions, run as one batch.

    Every step switches the best node even if the cut gets worse, which lets the search leave
    local optima. A switched node is locked for the next n/10 to n/5 steps, unless switching
    it gives the best cut seen so far.
    Returns: the best labels of each start (starts, n) in ±1, and their cut values.
    """
    n = len(W)
    each = np.arange(starts)
    S = random_partitions(starts, n, rng)
    field = S @ W
    cut = cut_value(W, S)
    best_S, best_cut = S.copy(), cut.copy()
    locked_until = np.zeros((starts, n), dtype=int)
    tol = 1e-9 * np.abs(W).sum()
    for step in range(steps):
        gain = S * field
        allowed = (locked_until <= step) | (cut[:, None] + gain > best_cut[:, None] + tol)
        node = np.where(allowed, gain, -np.inf).argmax(axis=1)
        cut += gain[each, node]
        field -= 2 * S[each, node, None] * W[node]
        S[each, node] *= -1
        locked_until[each, node] = step + 1 + rng.integers(n // 10, n // 5, starts, endpoint=True)
        better = cut > best_cut + tol
        best_cut[better] = cut[better]
        best_S[better] = S[better]
    return best_S.astype(int), cut_value(W, best_S)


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


def best_known_cut(W, rng, starts=20, steps=2000, exact_seconds=0.0):
    """
    Best cut from tabu search and, if exact_seconds > 0, the exact solver.
    Returns: (±1 labels, whether they are proven optimal).
    """
    labels, cuts = tabu_search(W, starts, steps, rng)
    best = labels[cuts.argmax()]
    if exact_seconds > 0:
        exact, proven = exact_max_cut(W, exact_seconds)
        if proven or (exact is not None and cut_value(W, exact) > cuts.max()):
            return exact, proven
    return best, False
