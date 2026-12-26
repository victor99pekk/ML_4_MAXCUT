import json

import pytest

from helpers import run_script
from summarize import load_runs, spread

GRID = {"sizes": 20, "seeds": 0, "train_graphs": 64, "test_graphs": 5, "epochs": 1, "tries": 3}


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    path = tmp_path_factory.mktemp("grid")
    stale = path / "results/runs/random_dense_n=20/lstm_seed=0.part"  # left by an interrupted run
    stale.mkdir(parents=True)
    (stale / "leftover").touch()
    return path, run_script("neural_network/run_experiments.py", path, **GRID)


def test_grid_trains_every_model_and_skips_finished_runs(finished):
    path, out = finished
    assert "0 of 8 runs are already done" in out
    runs = sorted((path / "results/runs").glob("*/*"))
    assert len(runs) == 8 and not any(r.name.endswith(".part") or (r / "leftover").exists() for r in runs)
    for run in runs:
        config, evaluation = (json.loads((run / f"{name}.json").read_text()) for name in ("config", "evaluation"))
        assert config["graph_encoding"] == ("gat" in run.name) and run.name.startswith(config["model"])
        assert config["data"]["train"]["nbr_graphs"] == 64
        is_gnn = config["model"] == "gnn"
        assert ("test_many_tries" in evaluation) == is_gnn
        assert len(evaluation["transfer"]) == (5 if is_gnn else 3)
    assert "8 of 8 runs are already done" in run_script("neural_network/run_experiments.py", path, **GRID)


def test_other_data_options_are_refused(finished):
    path, _ = finished
    with pytest.raises(AssertionError, match="was made with other options"):
        run_script("neural_network/run_experiments.py", path, **{**GRID, "seeds": 1, "train_graphs": 65})


def test_summary_lists_models_and_baselines(finished):
    path, _ = finished
    run_script("data/baselines.py", path, nbr_nodes=20, data_dir="data/experiments", tries=20, tabu_steps=50)
    run_script("neural_network/summarize.py", path)
    text = (path / "results/summary.md").read_text()
    planted = text.split("## projection_planting_n=20")[1].split("##")[0]
    for name in ("Random partition", "One row", "GW", "Tabu", "LSTM", "Transformer", "Transformer + GAT", "GNN"):
        assert f"| {name} |" in planted
    runs = load_runs(path / "results/runs")
    _, evaluation = runs["projection_planting_n=20", "gnn"][0]
    assert f"| GNN | {evaluation['test']['cut_ratio']:.3f} |" in planted
    assert f"| {evaluation['test_many_tries']['cut_ratio_1_flip_best']:.3f} |" in planted
    assert (path / "results/summary.png").exists()


def test_spread_is_mean_and_sample_deviation():
    assert spread([0.5, 0.7]) == "0.600 ± 0.141"
    assert spread([0.5]) == "0.500"
    assert spread([None]) == "–"
