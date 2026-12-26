import numpy as np
import pytest

from gen_maxcut_data import gen_fs, gen_karloff, make_dataset, make_graph
from solvers import best_known_cut, cut_value, exact_max_cut, multistart_1flip


def options(graph_type, n, **changes):
    return {"nbr_nodes": n, "graph_type": graph_type, "data_type": "debug", "seed": 0, "nbr_graphs": 6,
            "nbr_planted": 4, "dim": 3, "starts": 50, "exact_seconds": 0.0, "workers": 1, **changes}


def brute_force(W):
    n = len(W)
    codes = np.arange(1 << (n - 1))[:, None]
    S = np.hstack([np.ones((len(codes), 1)), 1 - 2.0 * ((codes >> np.arange(n - 1)) & 1)])
    return cut_value(W, S).max()


@pytest.mark.parametrize("graph_type, changes", [
    ("projection_planting", {"nbr_planted": 1}),
    ("projection_planting", {"nbr_planted": 5}),
    ("bqp_planting", {}),
    ("fs", {"exact_seconds": 30.0}),
    ("random_dense", {"exact_seconds": 30.0}),
])
@pytest.mark.parametrize("n", [6, 13])
def test_certified_cuts_match_brute_force(graph_type, changes, n):
    for index in range(20 if graph_type != "random_dense" else 3):
        W, solutions, cut, certified = make_graph(index, options(graph_type, n, **changes))
        W = W.astype(float)
        assert certified and np.array_equal(W, W.T) and not np.diag(W).any()
        assert cut == pytest.approx(brute_force(W), rel=1e-5)
        assert cut_value(W, 2 * solutions - 1) == pytest.approx(np.full(len(solutions), cut), rel=1e-5)


@pytest.mark.parametrize("n", [20, 70, 85])
def test_karloff_cut_equals_eigenvalue_bound(n):
    # No cut exceeds n/4 times the largest Laplacian eigenvalue. The planted cuts of the unsplit
    # graph reach that bound, and splitting nodes must not change the cut value.
    m = 6 if n < 70 else 8
    base = {6: 20, 8: 70}[m]
    W, solutions = gen_karloff(n, np.random.default_rng(1))
    whole, _ = gen_karloff(base, np.random.default_rng(0))
    bound = base / 4 * np.linalg.eigvalsh(np.diag(whole.sum(axis=1)) - whole)[-1]
    assert len(solutions) == m
    assert cut_value(W, solutions) == pytest.approx(np.full(m, bound))
    assert multistart_1flip(W, 200, np.random.default_rng(0))[1].max() <= bound + 1e-6


def test_default_planting_does_not_leak_through_one_row():
    accuracy = []
    for index in range(30):
        W, solutions, _, _ = make_graph(index, options("projection_planting", 70, nbr_planted=35))
        guess = W[0] <= np.median(W[0])
        match = (guess == solutions.astype(bool)).mean(axis=1)
        accuracy.append(np.maximum(match, 1 - match).max())
    assert np.mean(accuracy) < 0.75


def test_training_target_depends_only_on_the_graph():
    W, solutions, _, _ = make_graph(0, options("projection_planting", 12))
    assert (solutions[:, 0] == 1).all()
    assert solutions.tolist() == sorted(solutions.tolist())


def test_seeds_are_reproducible_and_splits_do_not_overlap():
    def graphs(**changes):
        return {make_graph(i, options("random_dense", 8, **changes))[0].tobytes() for i in range(20)}
    splits = [graphs(data_type=s) for s in ("train", "validation", "test")]
    assert splits[0] == graphs(data_type="train")
    assert len(set.union(*splits, graphs(data_type="train", seed=1))) == 80


def test_workers_do_not_change_the_dataset(tmp_path):
    files = []
    for workers in (1, 2):
        path = tmp_path / f"{workers}.npz"
        make_dataset(options("random_dense", 8, workers=workers), path)
        files.append(np.load(path))
    for key in ("W", "solutions", "cuts", "certified"):
        assert np.array_equal(files[0][key], files[1][key])


def test_fs_density_matches_the_spherical_cap():
    W = gen_fs(400, np.random.default_rng(0), dim=3)
    cap = (1 + np.cos(np.deg2rad(133.56))) / 2  # share of the 3D sphere beyond that angle
    assert W.sum() / (400 * 399) == pytest.approx(cap, abs=0.01)


def test_heuristic_labels_are_not_marked_optimal():
    W = make_graph(0, options("random_dense", 10))[0].astype(float)
    assert best_known_cut(W, np.random.default_rng(0), starts=10)[1] is False


def test_solvers_handle_negative_weights():
    rng = np.random.default_rng(0)
    for _ in range(5):
        W = np.triu(rng.normal(size=(10, 10)), 1)
        W += W.T
        best = brute_force(W)
        x, proven = exact_max_cut(W)
        labels, cuts = multistart_1flip(W, 200, rng)
        assert proven and cut_value(W, x) == pytest.approx(best)
        assert cuts.max() == pytest.approx(best) and cut_value(W, labels) == pytest.approx(cuts)
