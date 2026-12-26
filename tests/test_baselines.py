import json

import numpy as np
import pytest

from baselines import evaluate, one_row_partitions, run_baselines
from gen_maxcut_data import gen_bqp_planting, gen_projection_planting
from helpers import brute_force, random_graph, run_script
from solvers import cut_value, one_flip, random_partitions, tabu_search


def test_one_flip_improves_every_start_to_a_local_optimum():
    W = random_graph(30, 0, signed=True)
    starts = random_partitions(50, 30, np.random.default_rng(0))
    before = starts.copy()
    labels, cuts = one_flip(W, starts)
    assert np.array_equal(starts, before)
    assert cuts == pytest.approx(cut_value(W, labels)) and (cuts >= cut_value(W, before)).all()
    for i in range(30):
        flipped = labels.copy()
        flipped[:, i] *= -1
        assert (cut_value(W, flipped) <= cuts + 1e-6).all()


@pytest.mark.parametrize("n", [2, 3, 6, 13])
def test_tabu_finds_the_optimum_of_small_graphs(n):
    for seed in range(5):
        W = random_graph(n, seed, signed=True)
        labels, cuts = tabu_search(W, 5, 200, np.random.default_rng(seed))
        assert cuts == pytest.approx(cut_value(W, labels))
        assert cuts.max() == pytest.approx(brute_force(W))


def test_tabu_leaves_local_optima():
    # Same number of starts: tabu search has to do better than stopping at the first local optimum.
    W, _ = gen_projection_planting(70, np.random.default_rng(0), 35)
    one = one_flip(W, random_partitions(10, 70, np.random.default_rng(1)))[1]
    tabu = tabu_search(W, 10, 1000, np.random.default_rng(1))[1]
    assert tabu.mean() > one.mean() * 1.01


def test_one_row_partitions_follow_the_weights_to_node_0():
    W = np.zeros((4, 4))
    W[0] = [0, 5, -1, 2]
    assert one_row_partitions(W).tolist() == [[1, -1, 1, 1], [1, -1, 1, -1], [1, -1, -1, -1]]


@pytest.mark.parametrize("make, leaks", [
    (lambda rng: gen_bqp_planting(40, rng), True),
    (lambda rng: gen_projection_planting(40, rng, 1), True),
    (lambda rng: gen_projection_planting(40, rng, 20), False),
])
def test_one_row_exposes_leaking_families(make, leaks):
    ratios = []
    for seed in range(10):
        W, solutions = make(np.random.default_rng(seed))
        ratios.append(cut_value(W, one_row_partitions(W)).max() / cut_value(W, solutions[0]))
    assert (np.mean(ratios) > 0.97) == leaks


def test_methods_never_beat_the_sdp_bound_and_polishing_helps():
    W = random_graph(12, 0, signed=True)
    results, bound = run_baselines(W, np.random.default_rng(0), tries=50, tabu_starts=5, tabu_steps=100)
    assert set(results) == {"random", "one_row", "1_flip", "tabu", "gw", "gw_1_flip"}
    assert max(cuts.max() for cuts, _ in results.values()) == pytest.approx(brute_force(W))
    assert brute_force(W) <= bound
    plain, polished = results["gw"][0], results["gw_1_flip"][0]
    assert (polished >= plain - 1e-9).all() and polished.mean() > plain.mean()


def test_summary_is_measured_against_the_stored_cuts():
    W = np.stack([random_graph(10, seed, signed=True) for seed in range(4)])
    best = np.array([brute_force(w) for w in W])
    settings = {"tries": 50, "tabu_starts": 5, "tabu_steps": 100}
    summary = evaluate(W, best, np.ones(4, bool), **settings)
    assert summary["methods"]["tabu"]["cut_ratio_best"] == pytest.approx(1.0)
    assert summary["methods"]["tabu"]["solved"] == 1.0 and summary["sdp_bound_ratio"] >= 1.0
    halved = evaluate(W, 2 * best, np.ones(4, bool), workers=2, **settings)
    for name, row in halved["methods"].items():
        assert row["cut_ratio_best"] == pytest.approx(summary["methods"][name]["cut_ratio_best"] / 2)
        assert row["solved"] == 0.0


def test_command_line(tmp_path):
    run_script("data/gen_maxcut_data.py", tmp_path, nbr_nodes=20, nbr_graphs=5, data_type="test", graph_type="karloff")
    out = run_script("data/baselines.py", tmp_path, nbr_nodes=20, graph_type="karloff", nbr_graphs=3, tries=20,
                     tabu_steps=50)
    saved = json.loads((tmp_path / "results/baselines/test/karloff_n=20.json").read_text())
    assert saved["graphs"] == 3 and saved["certified"] == 1.0 and saved["settings"]["tries"] == 20
    assert saved["dataset"]["graph_type"] == "karloff" and "gw_1_flip" in out
