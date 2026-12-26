"""
Generate Max-Cut datasets.

Families
    projection_planting  signed dense graphs with several planted optimal partitions
    bqp_planting         planted, but one hub row reveals the answer: a sanity check only
    karloff              known optimum where a single GW rounding averages 0.88-0.91 of it.
                         Every graph of one size comes from the same base graph, so use
                         this family for testing, not for training
    fs                   Feige-Schechtman graphs: the SDP bound is far above the true cut
    random_dense         complete graphs with uniform [0, 1] weights

The first three have a proven optimum. The other two are labelled with the best cut found
by tabu search, or by an exact solver when --exact_seconds is set.
"""
import argparse
import itertools
import json
import math
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from solvers import best_known_cut, cut_value

SPLITS = ["train", "validation", "test", "debug"]
GW_WORST_ANGLE = 133.56  # degrees between SDP vectors where GW's 0.878 ratio is attained


# ------------------------------ Planted optimum --------------------------------
def generate_psd_matrix(n, rng):
    """Random symmetric matrix that is diagonally dominant, hence positive semidefinite."""
    A = rng.random((n, n))
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    np.fill_diagonal(A, A.sum(axis=1))
    return A


def gen_projection_planting(n, rng, nbr_planted):
    """
    Plant `nbr_planted` optimal partitions x_1..x_k.

    Q = P S P + P/2 is positive semidefinite, and Q x_i = 0 because P projects out every x_i.
    So x^T Q x >= 0 with equality at each x_i, which makes every x_i a maximum cut of Q.
    Dropping the diagonal and rescaling do not change that.

    With one planted partition, W is almost 0 inside a side and 1 across, so a single row
    gives the answer. With n/2 partitions, tabu search still finds one at n = 70 but not at
    n = 140. With 0.3n partitions it finds one at n = 140 too.
    """
    if not 1 <= nbr_planted < n:
        raise ValueError(f"need 1 <= nbr_planted < nbr_nodes, got {nbr_planted} and {n}")
    X = rng.choice([-1.0, 1.0], size=(n, nbr_planted))
    basis, _ = np.linalg.qr(X)
    P = np.eye(n) - basis @ basis.T
    Q = P @ generate_psd_matrix(n, rng) @ P + 0.5 * P
    Q = 0.5 * (Q + Q.T)
    np.fill_diagonal(Q, 0.0)
    return Q / np.sqrt(np.sum(Q ** 2) / (n * (n - 1))), X.T


def gen_bqp_planting(n, rng, base=10.0):
    """
    Plant x* in the boolean quadratic problem min 1/2 x^T Q x - c^T x over {-1, 1}^(n-1).

    With lambda_i = sum_j |Q_ij| and c = (Q + diag(lambda)) x*, the problem is convex once
    diag(lambda) is added, and x* is its minimum. Node 0 turns the linear term into edges:
    w_ij = q_ij and w_0i = -c_i. Q needs a zero diagonal for the convexity argument.
    """
    Q = rng.normal(scale=base, size=(n - 1, n - 1))
    Q = 0.5 * (Q + Q.T)
    np.fill_diagonal(Q, 0.0)
    x = rng.choice([-1.0, 1.0], size=n - 1)
    c = Q @ x + np.abs(Q).sum(axis=1) * x
    W = np.zeros((n, n))
    W[1:, 1:] = Q
    W[0, 1:] = W[1:, 0] = -c
    return W, np.r_[1.0, x][None]


def gen_karloff(n, rng):
    """
    Karloff's graph: nodes are the m/2-subsets of m items, joined when they share one item.

    Splitting by "contains item i" is a maximum cut for every i, and it equals the SDP bound.
    The SDP solution mixes all of these cuts, so a random hyperplane loses 9-12% on average.
    Extra nodes come from splitting a node into weighted copies, which leaves both the
    maximum cut and the SDP bound unchanged. Node order is random.
    """
    sizes = [m for m in (6, 8, 10, 12) if math.comb(m, m // 2) <= n]
    if not sizes:
        raise ValueError("karloff graphs need at least 20 nodes")
    m = sizes[-1]
    member = np.array([[i in subset for i in range(m)]
                       for subset in itertools.combinations(range(m), m // 2)], dtype=float)
    base = len(member)
    origin = rng.permutation(np.r_[np.arange(base), rng.integers(0, base, n - base)])
    share = rng.uniform(0.2, 1.0, size=n)
    share /= np.bincount(origin, share)[origin]
    W = (member @ member.T == 1).astype(float)[np.ix_(origin, origin)] * np.outer(share, share)
    return W, 2 * member[origin].T - 1


# ------------------------------ No planted optimum ------------------------------
def gen_fs(n, rng, dim):
    """
    Feige-Schechtman graph: random points on the sphere in R^dim, joined when the angle
    between them is at least GW_WORST_ANGLE. `dim` must stay small: in high dimension all
    pairs are close to 90 degrees and the graph has no edges.
    """
    for _ in range(1000):
        V = rng.normal(size=(n, dim))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        W = (V @ V.T <= np.cos(np.deg2rad(GW_WORST_ANGLE))).astype(float)
        if W.any():
            return W
    raise ValueError(f"no edges with nbr_nodes={n}, dim={dim}; lower --dim")


def gen_random_dense(n, rng):
    W = np.triu(rng.random((n, n)), 1)
    return W + W.T


# ------------------------------ Dataset I/O -----------------------------------
def make_graph(index, options):
    """Returns (W, solutions (k, n) in {0,1}, cut value, whether that cut is proven optimal)."""
    n, graph_type = options["nbr_nodes"], options["graph_type"]
    # Every graph has its own seed, so splits never share graphs and --workers changes nothing.
    rng = np.random.default_rng([options["seed"], SPLITS.index(options["data_type"]), n, index])
    if graph_type == "projection_planting":
        W, solutions = gen_projection_planting(n, rng, options["nbr_planted"])
    elif graph_type == "bqp_planting":
        W, solutions = gen_bqp_planting(n, rng)
    elif graph_type == "karloff":
        W, solutions = gen_karloff(n, rng)
    elif graph_type == "fs":
        W, solutions = gen_fs(n, rng, options["dim"]), None
    elif graph_type == "random_dense":
        W, solutions = gen_random_dense(n, rng), None
    else:
        raise ValueError(f"Unknown graph_type '{graph_type}'")

    W = W.astype(np.float32)  # as stored; everything below describes the stored graph
    exact_W = W.astype(float)
    certified = True
    if solutions is None:
        best, certified = best_known_cut(exact_W, rng, options["starts"], options["steps"], options["exact_seconds"])
        solutions = best[None]
    # x and -x are the same cut. Put node 0 in set 1, then sort, so that the training target
    # (the first solution) depends only on the graph.
    solutions = solutions * solutions[:, :1]
    solutions = solutions[np.lexsort(solutions.T[::-1])]
    return W, (solutions == 1).astype(np.int8), float(cut_value(exact_W, solutions[0])), certified


def make_dataset(options, out_file):
    """
    Save options["nbr_graphs"] graphs to a .npz file with arrays
        W          (N, n, n) float32   weights
        solutions  (N, k, n) 0/1       best partitions, node 0 always in set 1
        cuts       (N,)                cut value of the solutions
        certified  (N,) bool           True if that value is the proven optimum
        info       JSON string         the options used
    """
    count, n = options["nbr_graphs"], options["nbr_nodes"]
    W = np.empty((count, n, n), dtype=np.float32)
    solutions, cuts, certified = [], np.empty(count), np.empty(count, dtype=bool)
    make = partial(make_graph, options=options)

    def collect(graphs):
        for i, (W[i], solution, cuts[i], certified[i]) in enumerate(graphs):
            solutions.append(solution)

    if options["workers"] > 1:
        with Pool(options["workers"]) as pool:
            collect(pool.imap(make, range(count), chunksize=8))
    else:
        collect(map(make, range(count)))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    part = out_file.with_suffix(".part.npz")  # so that an interrupted run leaves no broken file
    np.savez(part, W=W, solutions=np.stack(solutions), cuts=cuts, certified=certified,
             info=json.dumps(options))
    part.replace(out_file)
    pairs = count * n * (n - 1)
    print(f"edge weights: mean={W.sum(dtype=float) / pairs:.3f}, density={np.count_nonzero(W) / pairs:.2f}, "
          f"negative={np.count_nonzero(W < 0) / pairs:.2f}")
    print(f"proven optimal labels: {certified.sum()}/{count}")
    print(f"Saved {count} graphs to '{out_file}'")


# ------------------------------ CLI Interface ---------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nbr_nodes", type=int, required=True, help="Number of nodes in each graph")
    parser.add_argument("--data_type", choices=SPLITS, default="debug")
    parser.add_argument("--nbr_graphs", type=int, default=1000, help="Number of graphs to generate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graph_type", default="projection_planting",
                        choices=["projection_planting", "bqp_planting", "karloff", "fs", "random_dense"])
    parser.add_argument("--nbr_planted", type=int,
                        help="projection_planting: number of planted partitions (default nbr_nodes / 2)")
    parser.add_argument("--dim", type=int, default=3, help="fs: dimension of the sphere")
    parser.add_argument("--starts", type=int, default=20, help="fs, random_dense: tabu searches per graph")
    parser.add_argument("--steps", type=int, default=2000, help="fs, random_dense: steps per tabu search")
    parser.add_argument("--exact_seconds", type=float, default=0.0,
                        help="fs, random_dense: time limit per graph for the exact solver (0 = skip it)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes")
    parser.add_argument("--data_dir", default="data")
    options = vars(parser.parse_args())
    if options["nbr_planted"] is None:
        options["nbr_planted"] = max(1, options["nbr_nodes"] // 2)

    data_dir = Path(options.pop("data_dir"))
    out_file = data_dir / options["data_type"] / f"{options['graph_type']}_n={options['nbr_nodes']}.npz"
    start = time.time()
    make_dataset(options, out_file)
    print(f"Done in {time.time() - start:.1f} seconds.")


if __name__ == "__main__":
    main()
