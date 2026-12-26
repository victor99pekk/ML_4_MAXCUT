import argparse

import numpy as np
import pytest
import torch

from common import (build_model, build_target_sequences, cut_value_batch, load_dataset,
                    partition_accuracy_batch, sequences_to_masks, str2bool)
from gwmaxcut import cut_value


def test_str2bool_reads_false_as_false():
    assert str2bool("False") is False
    assert str2bool("True") is True
    with pytest.raises(argparse.ArgumentTypeError):
        str2bool("{compile_model}")


def test_load_dataset_accepts_one_row_and_both_label_formats(tmp_path):
    W = np.array([[0, 0.5, -1], [0.5, 0, 2], [-1, 2, 0]])
    for name, labels in [("01", [1, 0, 1]), ("pm1", [1, -1, 1])]:
        path = tmp_path / f"{name}.csv"
        path.write_text(",".join(map(str, [*W.ravel(), *labels, 2.5])) + "\n")
        X, Y, cuts = load_dataset(path)
        assert np.allclose(X, W[None]) and Y.tolist() == [[1, 0, 1]] and cuts.tolist() == [2.5]


def test_load_dataset_rejects_bad_row_length(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("0,1,1,0,1\n")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_targets_round_trip_to_labels():
    Y = np.array([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
    seqs = build_target_sequences(Y, 4)
    assert seqs[0] == [0, 2, 4, -100, -100]
    assert sequences_to_masks(seqs, 4, "cpu").int().tolist() == Y.tolist()
    # Nodes emitted after EOS do not count.
    assert sequences_to_masks([[2, 4, 0, 1, 3]], 4, "cpu").int().tolist() == [[0, 0, 1, 0]]


def test_cut_value_batch_matches_gw_cut_value():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 7, 7))
    A = np.triu(A, 1) + np.triu(A, 1).transpose(0, 2, 1)
    Y = rng.integers(0, 2, (5, 7))
    ours = cut_value_batch(torch.tensor(A), torch.tensor(Y, dtype=torch.double))
    assert np.allclose(ours, [cut_value(W, 2 * y - 1) for W, y in zip(A, Y)])


def test_partition_accuracy_ignores_side_names():
    target = torch.tensor([[1, 0, 1, 0]] * 3)
    pred = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 1]])
    assert partition_accuracy_batch(pred, target).tolist() == [1.0, 1.0, 0.75]


def test_graph_encoding_is_refused_until_implemented():
    with pytest.raises(NotImplementedError):
        build_model({"model": "lstm", "graph_encoding": True})
