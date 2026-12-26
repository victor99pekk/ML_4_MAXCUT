"""Helpers shared by training, evaluation and the tests."""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from models.Gnn import GraphNetwork
from models.PointerNet import PointerNetwork
from models.TransformerPointer import TransformerNetwork

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from solvers import cut_value, one_flip  # noqa: E402

# Default hidden_dim per model. Each gives about 1.1 million parameters at n = 140.
MODELS = {"lstm": 256, "transformer": 104, "gnn": 96}


def str2bool(value):
    """argparse type for booleans. `type=bool` would turn the string "False" into True."""
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {value!r}")


def get_device():
    """The GPU if there is one. MAXCUT_DEVICE=cpu overrides that."""
    default = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(os.environ.get("MAXCUT_DEVICE", default))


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


def build_target_sequences(Y):
    """(N, n) labels in {0,1} -> (N, n+1): indices of set 1 ascending, then n as end token, then -100."""
    N, n = Y.shape
    ends = np.full((N, 1), n)
    seqs = np.sort(np.hstack([np.where(Y == 1, np.arange(n), n), ends]), axis=1)
    after_end = np.hstack([np.zeros((N, 1), bool), seqs[:, :-1] == n])
    return np.where(after_end, -100, seqs)


def partition_accuracy_batch(pred: torch.Tensor, solutions: torch.Tensor):
    """
    pred: (b, n), solutions: (b, k, n), both in {0,1}
    Fraction of nodes on the right side compared with the closest solution, ignoring which
    side is called 1. Returns (b,).
    """
    matches = (pred.bool().unsqueeze(1) == solutions.bool()).float().mean(dim=2)
    return torch.maximum(matches, 1.0 - matches).amax(dim=1)


@torch.no_grad()
def score(model, data, tries=1, polish=False, batch_size=256):
    """
    Partition every graph `tries` times and compare with the stored solutions. Only the GNN
    gives different partitions in different tries.

    cut_ratio is the summed cut divided by the summed stored cut, for an average try. It is
    cut / optimal only if certified is 1.0; otherwise the stored cuts are the best known and
    can be beaten. cut_ratio_best uses the best try on each graph. The _1_flip versions first
    improve every partition with 1-flip local search (polish=True).
    one_sided is the share of partitions with all nodes on the same side: a collapsed model.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    count = len(data.W)
    partitions, accuracy = [], 0.0
    with torch.random.fork_rng():  # same tries on every call, and training randomness is untouched
        torch.manual_seed(0)
        for start in range(0, count, batch_size):
            adj = torch.as_tensor(data.W[start:start + batch_size], device=device)
            solutions = torch.as_tensor(data.solutions[start:start + batch_size], device=device)
            batch = torch.stack([model(adj) for _ in range(tries)], dim=1)  # (b, tries, n)
            accuracy += sum(partition_accuracy_batch(p, solutions).sum().item() for p in batch.unbind(1))
            partitions.append(batch.cpu().numpy())
    model.train(was_training)

    S = 2.0 * np.concatenate(partitions) - 1
    W = data.W.astype(float)
    total = data.cuts.sum()

    def ratios(suffix, cuts):
        result = {f"cut_ratio{suffix}": float(cuts.mean(axis=1).sum() / total)}
        if tries > 1:
            result[f"cut_ratio{suffix}_best"] = float(cuts.max(axis=1).sum() / total)
        return result

    result = ratios("", np.stack([cut_value(w, s) for w, s in zip(W, S)]))
    if polish:
        result |= ratios("_1_flip", np.stack([one_flip(w, s)[1] for w, s in zip(W, S)]))
    return result | {
        "tries": tries,
        "partition_accuracy": accuracy / (count * tries),
        "one_sided": float((np.abs(S.sum(axis=2)) == S.shape[2]).mean()),
        "graphs": count,
        "certified": float(data.certified.mean()),
    }


def build_model(config):
    if config["model"] == "gnn":
        if config["graph_encoding"]:
            raise ValueError("graph_encoding is an option of the lstm and transformer models")
        return GraphNetwork(config["hidden_dim"])
    network = {"lstm": PointerNetwork, "transformer": TransformerNetwork}[config["model"]]
    return network(config["nbr_nodes"], config["hidden_dim"], config["graph_encoding"])
