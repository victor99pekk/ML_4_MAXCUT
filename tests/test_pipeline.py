import json

import numpy as np
import pytest
import torch

from common import Dataset, load_dataset, score
from evaluate_model import find_latest_run, load_run
from helpers import run_script
from train_network import measure_inference_speed, training_loop

N = 6


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    path = tmp_path_factory.mktemp("work")
    for split, count in [("train", 120), ("validation", 30), ("test", 30)]:
        run_script("data/gen_maxcut_data.py", path, nbr_nodes=N, nbr_graphs=count,
                   data_type=split, graph_type="random_dense")
    run_script("data/gen_maxcut_data.py", path, nbr_nodes=N + 3, nbr_graphs=10, data_type="test",
               graph_type="random_dense")
    return path


@pytest.mark.parametrize("model_name, graph_encoding", [("lstm", False), ("transformer", True), ("gnn", False)])
def test_generate_train_save_reload(workdir, model_name, graph_encoding):
    run_script("neural_network/train_network.py", workdir, nbr_nodes=N, model=model_name,
               graph_type="random_dense", graph_encoding=graph_encoding, epochs=3, eval_every=100, hidden_dim=32)
    run_dir = find_latest_run(workdir / "neural_network/experiments", model_name, N)
    assert {p.name for p in run_dir.iterdir()} == {"weights.pth", "config.json", "metrics.json", "history.png"}

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["completed"] and metrics["samples_seen"] == 360
    assert metrics["best_val_cut_ratio"] == max(h["cut_ratio"] for h in metrics["history"])

    model, config = load_run(run_dir)
    assert config["graph_encoding"] is graph_encoding and config["data"]["train"]["nbr_graphs"] == 120
    data = load_dataset(workdir / "data", "test", "random_dense", N)
    assert score(model, data, polish=True) == pytest.approx(metrics["test"])

    out = run_script("neural_network/evaluate_model.py", workdir, model=model_name, nbr_nodes=N)
    assert json.loads(out[out.index("{"):])["cut_ratio"] == pytest.approx(metrics["test"]["cut_ratio"])


class Stub(torch.nn.Module):
    """Puts node 0 alone on one side; `on_loss` decides what a training step does."""

    def __init__(self, on_loss=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.on_loss = on_loss

    def forward(self, adj, target_seq=None):
        if target_seq is not None:
            return self.on_loss(self.w)
        return torch.eye(adj.shape[1])[:1].expand(len(adj), -1)


def run_loop(model, run_dir, **changes):
    X = np.ones((8, 3, 3), dtype=np.float32)
    data = Dataset(X, np.tile([1, 0, 0], (8, 1, 1)), np.full(8, 2.0), np.ones(8, bool), {})
    history = []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = {"epochs": 2, "batch_size": 4, "eval_every": 100, "patience": 5, **changes}
    return training_loop(model, optimizer, data, data, config, run_dir, history), history


def test_training_errors_propagate(tmp_path):
    def boom(_):
        raise ValueError("boom")
    with pytest.raises(ValueError, match="boom"):
        run_loop(Stub(boom), tmp_path)
    with pytest.raises(RuntimeError, match="loss is nan"):
        run_loop(Stub(lambda w: w.sum() * float("nan")), tmp_path)


def test_training_stops_without_progress(tmp_path):
    result, history = run_loop(Stub(lambda w: w.sum()), tmp_path, epochs=50, eval_every=8, patience=3)
    assert result["stopped_early"] and result["completed"]
    assert len(history) == 4 and result["samples_seen"] == 32  # the first score is the best one


def test_learning_rate_drops_when_progress_stalls(tmp_path):
    _, history = run_loop(Stub(lambda w: w.sum()), tmp_path, epochs=50, eval_every=8, patience=8)
    # The first score is the best one. Three more without progress are one too many for patience // 4.
    assert [round(h["learning_rate"], 4) for h in history[:5]] == [0.1, 0.1, 0.1, 0.1, 0.03]


def test_gradients_are_clipped(tmp_path):
    model = Stub(lambda w: 1000 * w.sum())
    run_loop(model, tmp_path)
    assert model.w.item() == pytest.approx(1 - 4 * 0.1, rel=1e-4)  # 4 SGD steps of at most lr * 1.0


def test_gnn_is_tested_on_other_sizes_and_with_more_tries(workdir):
    run_script("neural_network/train_network.py", workdir, nbr_nodes=N, model="gnn", graph_type="random_dense",
               epochs=1, hidden_dim=16)
    out = run_script("neural_network/evaluate_model.py", workdir, model="gnn", nbr_nodes=N, test_nodes=N + 3, tries=4)
    result = json.loads(out[out.index("{"):])
    assert f"n={N + 3}" in out and result["graphs"] == 10 and result["tries"] == 4
    assert result["cut_ratio"] <= result["cut_ratio_best"] <= result["cut_ratio_1_flip_best"]


def test_ctrl_c_still_saves_weights(tmp_path):
    def interrupt(_):
        raise KeyboardInterrupt
    result, history = run_loop(Stub(interrupt), tmp_path)
    assert result["completed"] is False and history[0]["cut_ratio"] == 1.0
    assert (tmp_path / "weights.pth").exists()


def test_model_still_usable_after_compiled_timing(monkeypatch):
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda m: compiled.append(m) or torch.nn.Sequential(m))
    model = Stub()
    measure_inference_speed(model, np.ones((2, 3, 3), dtype=np.float32), compile_model=True)
    assert compiled == [model]
    model.eval()
    assert list(model.children()) == []
