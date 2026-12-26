import torch
import torch.nn as nn
from torch_geometric.nn import DenseGraphConv


def split_mean(adj):
    """
    Split W into its mean off-diagonal weight and the rest, so that W = scale * (rest + mean)
    off the diagonal.
    `rest` has rows of norm about 1 for every graph size and family.
    Returns: rest (b, n, n), mean (b, 1, 1), scale (b, 1, 1).
    """
    n = adj.shape[1]
    off_diagonal = 1 - torch.eye(n, device=adj.device)
    mean = adj.sum(dim=(1, 2), keepdim=True) / (n * (n - 1))
    rest = (adj - mean) * off_diagonal

    def row_norm(x):
        return (x.square().sum(dim=(1, 2), keepdim=True) / n).sqrt()

    # The second term only matters when all weights are (nearly) equal and `rest` vanishes.
    scale = torch.maximum(row_norm(rest), 0.01 * row_norm(adj)).clamp_min(1e-12)
    return rest / scale, mean / scale, scale


class GraphNetwork(nn.Module):
    """
    Graph neural network with one output per node, trained directly on the cut value.

    It needs no labels, works for every graph size and does not depend on the node order.
    Nodes start from random features: with equal features, nodes in the same position of the
    graph could never end up on different sides. So every call is a new random try.

    Messages use the weights with their mean removed, and the mean gets its own term. On graphs
    with only positive weights the mean is so large that it hides everything else, and without
    this split the model puts all nodes on one side.
    """

    def __init__(self, hidden_dim: int, nbr_layers: int = 16, noise_dim: int = 16):
        super().__init__()
        self.name = "GraphNetwork"
        self.noise_dim = noise_dim
        self.embed = nn.Linear(noise_dim, hidden_dim)
        self.convs = nn.ModuleList(DenseGraphConv(hidden_dim, hidden_dim) for _ in range(nbr_layers))
        self.mean_fields = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(nbr_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(nbr_layers))
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(),
                          nn.Linear(2 * hidden_dim, hidden_dim))
            for _ in range(nbr_layers))
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, adj: torch.Tensor, target_seq: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            adj: (b, n, n) symmetric weights with a zero diagonal, any sign
            target_seq: only selects the training mode; its values are not used
        Returns:
            With target_seq, the loss. Without it, the partition: (b, n), 1.0 for nodes in set 1.
        """
        b, n, _ = adj.shape
        rest, mean, scale = split_mean(adj)
        mean_to_spread = mean * n ** 0.5
        h = self.embed(torch.randn(b, n, self.noise_dim, device=adj.device))
        for norm, conv, mean_field, mlp in zip(self.norms, self.convs, self.mean_fields, self.mlps):
            x = norm(h)
            h = h + conv(x, rest) + mean_field(mean_to_spread * x.mean(dim=1, keepdim=True))
            h = h + mlp(h)
        logits = self.out(h).squeeze(2)
        if target_seq is None:
            return (logits > 0).float()
        # s in (-1, 1) is the mean of a random +-1 label. sum(W)/4 - s'Ws/4 is then the expected
        # cut, so minimising s'Ws maximises the cut.
        s = torch.tanh(logits)
        return torch.einsum("bi,bij,bj->b", s, adj / scale, s).mean() / n
