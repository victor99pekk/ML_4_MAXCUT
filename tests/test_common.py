import argparse

import numpy as np
import pytest
import torch

from common import Dataset, build_target_sequences, partition_accuracy_batch, score, str2bool
from helpers import random_graph
from solvers import cut_value, one_flip


def test_str2bool_reads_false_as_false():
    assert str2bool("False") is False
    assert str2bool("True") is True
    with pytest.raises(argparse.ArgumentTypeError):
        str2bool("{compile_model}")


def test_target_sequences_list_set_1_then_end():
    Y = np.array([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]])
    assert build_target_sequences(Y).tolist() == [
        [0, 2, 4, -100, -100], [4, -100, -100, -100, -100], [0, 1, 2, 3, 4], [1, 2, 3, 4, -100]]


def test_partition_accuracy_ignores_side_names():
    target = torch.tensor([[[1, 0, 1, 0]]] * 3)
    pred = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 1]])
    assert partition_accuracy_batch(pred, target).tolist() == [1.0, 1.0, 0.75]
    # With several solutions, the closest one counts.
    two = torch.tensor([[[1, 0, 1, 0], [1, 0, 1, 1]]])
    assert partition_accuracy_batch(pred[2:], two).tolist() == [1.0]


class RandomModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, adj):
        return (torch.rand(adj.shape[:2]) < 0.5).float()


def test_score_averages_tries_and_polishes_them():
    W = np.stack([random_graph(9, seed, signed=True) for seed in range(6)])
    best = np.full(6, 10.0)
    data = Dataset(W, np.ones((6, 1, 9), dtype=np.int8), best, np.ones(6, bool), {})
    state = torch.get_rng_state()
    result = score(RandomModel(), data, tries=5, polish=True, batch_size=4)
    assert torch.equal(state, torch.get_rng_state())
    assert result == score(RandomModel(), data, tries=5, polish=True, batch_size=4)

    torch.manual_seed(0)
    model, S = RandomModel(), []
    for batch in (torch.as_tensor(W[:4]), torch.as_tensor(W[4:])):
        S.append(torch.stack([model(batch) for _ in range(5)], dim=1).numpy() * 2 - 1)
    S = np.concatenate(S)
    cuts = np.stack([cut_value(w, s) for w, s in zip(W, S)])
    polished = np.stack([one_flip(w, s)[1] for w, s in zip(W, S)])
    assert result["cut_ratio"] == pytest.approx(cuts.mean(axis=1).sum() / 60)
    assert result["cut_ratio_best"] == pytest.approx(cuts.max(axis=1).sum() / 60)
    assert result["cut_ratio_1_flip"] == pytest.approx(polished.mean(axis=1).sum() / 60)
    assert result["cut_ratio_1_flip_best"] == pytest.approx(polished.max(axis=1).sum() / 60)
    assert result["cut_ratio_1_flip"] > result["cut_ratio"]


def test_score_reports_collapsed_partitions():
    class OneSide(RandomModel):
        def forward(self, adj):
            return torch.ones(adj.shape[:2])
    W = random_graph(5, 0)[None]
    data = Dataset(W, np.ones((1, 1, 5), dtype=np.int8), np.ones(1), np.ones(1, bool), {})
    result = score(OneSide(), data)
    assert result["one_sided"] == 1.0 and result["cut_ratio"] == pytest.approx(0.0)
