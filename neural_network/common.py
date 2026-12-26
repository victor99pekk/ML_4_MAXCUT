"""Helpers shared by training, evaluation and the tests."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from models.PointerNet import PointerNetwork
from models.TransformerPointer import TransformerNetwork

MODELS = {"lstm": PointerNetwork, "transformer": TransformerNetwork}


def str2bool(value):
    """argparse type for booleans. `type=bool` would turn the string "False" into True."""
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {value!r}")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Dataset(NamedTuple):
    W: np.ndarray          # (N, n, n) float32 weights
    solutions: np.ndarray  # (N, k, n) 0/1, the best known partitions of each graph
    cuts: np.ndarray       # (N,) cut value of those partitions
    certified: np.ndarray  # (N,) bool, True if the cut value is the proven optimum
    info: dict             # generator options

    def head(self, count):
        return Dataset(*(a[:count] for a in self[:4]), self.info)


def load_dataset(data_dir, split, graph_type, n):
    """Read a file written by data/gen_maxcut_data.py."""
    with np.load(Path(data_dir) / split / f"{graph_type}_n={n}.npz") as f:
        return Dataset(f["W"], f["solutions"], f["cuts"], f["certified"], json.loads(str(f["info"])))


def build_target_sequences(Y, n):
    """Node indices of set 1 in ascending order, then EOS (= n), padded with -100."""
    seqs = []
    for sol in Y:
        chosen = [i for i, v in enumerate(sol) if v == 1]
        seqs.append(chosen + [n] + [-100] * (n - len(chosen)))
    return seqs


def sequences_to_masks(sequences, n, device):
    """List[List[int]] -> (batch, n) mask in {0,1} for nodes before EOS."""
    batch = len(sequences)
    m = torch.zeros(batch, n, device=device)
    for i, seq in enumerate(sequences):
        eos_pos = seq.index(n) if n in seq else len(seq)
        if eos_pos > 0:
            m[i, torch.tensor(seq[:eos_pos], device=device, dtype=torch.long)] = 1.0
    return m


def cut_value_batch(adj: torch.Tensor, m: torch.Tensor):
    """
    adj: (b, n, n), m: (b, n) in {0,1}
    Returns: (b,) cut values
    """
    # cut = m^T A (1-m)
    one_minus = 1.0 - m
    # (b, n) @ (b, n, n) -> (b, n)
    left = torch.bmm(m.unsqueeze(1), adj).squeeze(1)            # (b, n)
    val = (left * one_minus).sum(dim=1)                         # (b,)
    return val


def partition_accuracy_batch(pred: torch.Tensor, solutions: torch.Tensor):
    """
    pred: (b, n), solutions: (b, k, n), both in {0,1}
    Fraction of nodes on the right side compared with the closest solution, ignoring which
    side is called 1. Returns (b,).
    """
    matches = (pred.bool().unsqueeze(1) == solutions.bool()).float().mean(dim=2)
    return torch.maximum(matches, 1.0 - matches).amax(dim=1)


@torch.no_grad()
def score(model, data, batch_size=256):
    """
    Decode every graph and compare it with the stored solutions.
    cut_ratio is the summed cut divided by the summed stored cut. That is cut / optimal only
    if certified is 1.0; otherwise the stored cuts are the best known and can be beaten.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n = data.W.shape[1]
    total_cut, total_acc = 0.0, 0.0
    for start in range(0, len(data.W), batch_size):
        adj = torch.as_tensor(data.W[start:start + batch_size], device=device)
        solutions = torch.as_tensor(data.solutions[start:start + batch_size], device=device)
        pred = sequences_to_masks(model(adj), n, device)
        total_cut += cut_value_batch(adj, pred).sum().item()
        total_acc += partition_accuracy_batch(pred, solutions).sum().item()
    model.train(was_training)
    return {
        "cut_ratio": total_cut / float(data.cuts.sum()),
        "partition_accuracy": total_acc / len(data.W),
        "graphs": len(data.W),
        "certified": float(data.certified.mean()),
    }


def build_model(config):
    if config["graph_encoding"]:
        # The current models build the GAT layer but never call it, so a run with
        # graph_encoding=True would be reported as GAT while being the plain model.
        raise NotImplementedError("graph_encoding=True is not wired into the models yet")
    return MODELS[config["model"]](
        input_dim=config["nbr_nodes"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        graph_encoding=False,
    )
