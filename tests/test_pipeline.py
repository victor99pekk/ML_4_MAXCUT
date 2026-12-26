import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from common import Dataset, load_dataset, score
from evaluate_model import find_latest_run, load_run
from train_network import measure_inference_speed, training_loop

ROOT = Path(__file__).resolve().parents[1]
N = 6


def run_script(script, cwd, **options):
    args = [str(a) for k, v in options.items() for a in (f"--{k}", v)]
    done = subprocess.run([sys.executable, ROOT / script, *args], cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    path = tmp_path_factory.mktemp("work")
    for split, count in [("train", 120), ("validation", 30), ("test", 30)]:
        run_script("data/gen_maxcut_data.py", path, nbr_nodes=N, nbr_graphs=count,
                   data_type=split, graph_type="random_dense", starts=20)
    return path


@pytest.mark.parametrize("model_name", ["lstm", "transformer"])
def test_generate_train_save_reload(workdir, model_name):
    run_script("neural_network/train_network.py", workdir, nbr_nodes=N, model=model_name,
               graph_type="random_dense", graph_encoding="False", epochs=3, eval_every=100, embedding_dim=16, hidden_dim=32)
    run_dir = find_latest_run(workdir / "neural_network/experiments", model_name, N)
    assert {p.name for p in run_dir.iterdir()} == {"weights.pth", "config.json", "metrics.json", "history.png"}

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["completed"] and metrics["samples_seen"] == 360
    assert metrics["best_val_cut_ratio"] == max(h["cut_ratio"] for h in metrics["history"])

    model, config = load_run(run_dir)
    assert config["graph_encoding"] is False and config["data"]["train"]["nbr_graphs"] == 120
    assert score(model, load_dataset(workdir / "data", "test", "random_dense", N)) == pytest.approx(metrics["test"])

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
        return [[0, adj.shape[1]] for _ in range(len(adj))]


def run_loop(model, run_dir):
    X = np.ones((8, 3, 3), dtype=np.float32)
    data = Dataset(X, np.tile([1, 0, 0], (8, 1, 1)), np.full(8, 2.0), np.ones(8, bool), {})
    history = []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = {"epochs": 2, "batch_size": 4, "eval_every": 100}
    return training_loop(model, optimizer, data, data, config, run_dir, history), history


def test_training_errors_propagate(tmp_path):
    def boom(_):
        raise ValueError("boom")
    with pytest.raises(ValueError, match="boom"):
        run_loop(Stub(boom), tmp_path)
    with pytest.raises(RuntimeError, match="loss is nan"):
        run_loop(Stub(lambda w: w.sum() * float("nan")), tmp_path)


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
