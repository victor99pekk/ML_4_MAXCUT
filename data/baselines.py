"""
Score classical methods on a dataset written by gen_maxcut_data.py.

    random       random partitions
    one_row      put the nodes with the largest weights to node 0 on the other side, best threshold.
                 If this is close to 1.0 the family leaks its answer
    1_flip       local search from random partitions
    tabu         tabu search from random partitions
    gw           Goemans-Williamson: one SDP, then random hyperplanes
    gw_1_flip    the same hyperplanes, each followed by 1-flip local search

cut_ratio is the summed cut divided by the summed stored cut, as in neural_network/common.py.
It is reported for an average try and for the best try on each graph. "solved" is the share of
graphs where the best try reaches the stored cut, which is the optimum if it is certified.
Times are per graph for all tries, on one CPU thread.
"""
import argparse
import json
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

# One thread per process, so that times are comparable and --workers does not overload the CPU.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from gwmaxcut import round_vectors, solve_sdp  # noqa: E402
from solvers import cut_value, multistart_1flip, one_flip, random_partitions, tabu_search  # noqa: E402


def one_row_partitions(W):
    """The n-1 partitions that separate node 0 from the p nodes with the largest weights to it."""
    n = len(W)
    rank = np.empty(n, dtype=int)
    rank[1 + np.argsort(-W[0, 1:], kind="stable")] = np.arange(n - 1)
    rank[0] = n
    return np.where(rank < np.arange(1, n)[:, None], -1, 1)


def run_baselines(W, rng, tries=1000, tabu_starts=20, tabu_steps=10000):
    """Returns ({method: (cut value of every try, seconds)}, SDP upper bound on the maximum cut)."""
    results = {}

    def record(name, cuts, start):
        results[name] = (cuts, time.perf_counter() - start)

    start = time.perf_counter()
    record("random", cut_value(W, random_partitions(tries, len(W), rng)), start)
    start = time.perf_counter()
    record("one_row", cut_value(W, one_row_partitions(W)).max(keepdims=True), start)
    start = time.perf_counter()
    record("1_flip", multistart_1flip(W, tries, rng)[1], start)
    start = time.perf_counter()
    record("tabu", tabu_search(W, tabu_starts, tabu_steps, rng)[1], start)
    start = time.perf_counter()
    V, bound = solve_sdp(W)
    labels = round_vectors(V, tries, rng)
    record("gw", cut_value(W, labels), start)
    record("gw_1_flip", one_flip(W, labels)[1], start)
    return results, bound


def _run_one(task, seed, **settings):
    index, W = task
    results, bound = run_baselines(W.astype(float), np.random.default_rng([seed, index]), **settings)
    return {name: (cuts.mean(), cuts.max(), len(cuts), seconds)
            for name, (cuts, seconds) in results.items()}, bound


def evaluate(W, stored_cuts, certified, seed=0, workers=1, **settings):
    """Returns the summary that is printed and saved."""
    run = partial(_run_one, seed=seed, **settings)
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(run, enumerate(W), chunksize=1)
    else:
        rows = list(map(run, enumerate(W)))

    total = stored_cuts.sum()
    methods = {}
    for name in rows[0][0]:
        average, best, tries, seconds = np.array([row[name] for row, _ in rows]).T
        methods[name] = {
            "tries": int(tries[0]),
            "cut_ratio_average": average.sum() / total,
            "cut_ratio_best": best.sum() / total,
            "solved": float(np.mean(best >= stored_cuts * (1 - 1e-5))),
            "ms_per_graph": 1000 * seconds.mean(),
        }
    return {
        "graphs": len(W),
        "certified": float(certified.mean()),
        "sdp_bound_ratio": sum(bound for _, bound in rows) / total,
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph_type", default="projection_planting")
    parser.add_argument("--nbr_nodes", type=int, required=True)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test", "debug"])
    parser.add_argument("--nbr_graphs", type=int, help="Use only the first graphs of the file")
    parser.add_argument("--tries", type=int, default=1000, help="random, 1_flip, gw: tries per graph")
    parser.add_argument("--tabu_starts", type=int, default=20)
    parser.add_argument("--tabu_steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="results/baselines")
    args = parser.parse_args()

    name = f"{args.graph_type}_n={args.nbr_nodes}"
    with np.load(Path(args.data_dir) / args.split / f"{name}.npz") as f:
        W, cuts, certified = (f[key][:args.nbr_graphs] for key in ("W", "cuts", "certified"))
        info = json.loads(str(f["info"]))
    settings = {key: getattr(args, key) for key in ("tries", "tabu_starts", "tabu_steps", "seed")}
    result = evaluate(W, cuts, certified, workers=args.workers, **settings)

    print(f"{name} {args.split}: {result['graphs']} graphs, {result['certified']:.0%} proven optimal, "
          f"SDP bound / stored cut = {result['sdp_bound_ratio']:.4f}")
    print(f"{'method':<11}{'tries':>7}{'average':>10}{'best':>9}{'solved':>9}{'ms/graph':>10}")
    for method, row in result["methods"].items():
        print(f"{method:<11}{row['tries']:>7}{row['cut_ratio_average']:>10.4f}{row['cut_ratio_best']:>9.4f}"
              f"{row['solved']:>9.1%}{row['ms_per_graph']:>10.1f}")

    out_file = Path(args.out_dir) / args.split / f"{name}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"dataset": info, "settings": settings, **result}, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
