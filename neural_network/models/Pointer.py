import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Gat import EdgeAttention


def unit_rms(adj):
    """Scale every graph to root-mean-square weight 1. This does not change its maximum cut."""
    return adj / adj.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)


class PointerModel(nn.Module):
    """
    Encoder-decoder that points at the nodes of set 1 in ascending order, then at an end token.
    Trained on known partitions. The input layer reads whole rows of the weight matrix, so a
    model works for one graph size only.

    Subclasses define
        encode(nodes)               -> one vector per node, initial decoder state
        decode(inputs, keys, state) -> one vector per input, new decoder state
    """

    def __init__(self, nbr_nodes: int, hidden_dim: int, graph_encoding: bool):
        super().__init__()
        self.edge_attention = EdgeAttention(nbr_nodes, hidden_dim) if graph_encoding else None
        self.row_embed = nn.Linear(nbr_nodes, hidden_dim)
        self.start = nn.Parameter(torch.empty(hidden_dim).uniform_(-0.1, 0.1))
        self.end_key = nn.Parameter(torch.empty(hidden_dim).uniform_(-0.1, 0.1))

    def forward(self, adj: torch.Tensor, target_seq: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            adj: (b, n, n) symmetric weights
            target_seq: (b, L) node indices, then n as end token, then -100 as padding
        Returns:
            With target_seq, the mean cross-entropy per real token (padding does not count).
            Without it, the greedy partition: (b, n), 1.0 for nodes in set 1.
        """
        b, n, _ = adj.shape
        adj = unit_rms(adj)
        nodes = self.row_embed(adj if self.edge_attention is None else self.edge_attention(adj))
        encoded, state = self.encode(nodes)
        keys = torch.cat([encoded, self.end_key.expand(b, 1, -1)], dim=1)       # what can be pointed at
        choices = torch.cat([nodes, torch.zeros_like(nodes[:, :1])], dim=1)     # decoder input after a choice
        start = self.start.expand(b, 1, -1)
        if target_seq is None:
            return self._greedy(start, choices, keys, state)

        real = target_seq != -100
        length = int(real.sum(dim=1).max())
        real, target_seq = real[:, :length], target_seq[:, :length]
        previous = target_seq[:, :-1].masked_fill(~real[:, :-1], n)
        inputs = torch.cat([start, choices.gather(1, previous.unsqueeze(2).expand(-1, -1, choices.shape[2]))], dim=1)
        decoded, _ = self.decode(inputs, keys, state)
        # Nodes chosen at earlier steps cannot be chosen again, exactly as in _greedy.
        taken = torch.zeros(b, length, n + 1, dtype=torch.bool, device=adj.device)
        taken[:, 1:] = F.one_hot(previous, n + 1).cumsum(dim=1) > 0
        return F.cross_entropy(self._logits(decoded, keys, taken)[real], target_seq[real])

    def _logits(self, decoded, keys, taken):
        scores = decoded @ keys.transpose(1, 2) / keys.shape[2] ** 0.5
        return scores.masked_fill(taken, float("-inf"))

    def _greedy(self, inputs, choices, keys, state):
        b, end = len(keys), keys.shape[1] - 1
        rows = torch.arange(b, device=keys.device)
        taken = torch.zeros(b, end + 1, dtype=torch.bool, device=keys.device)
        for _ in range(end + 1):
            decoded, state = self.decode(inputs, keys, state)
            choice = self._logits(decoded, keys, taken.unsqueeze(1)).squeeze(1).argmax(dim=1)
            choice = choice.masked_fill(taken[:, end], end)  # finished graphs stay finished
            taken[rows, choice] = True
            if taken[:, end].all():
                break
            inputs = choices[rows, choice].unsqueeze(1)
        return taken[:, :end].float()
