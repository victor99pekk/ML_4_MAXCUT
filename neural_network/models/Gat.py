import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAttention(nn.Module):
    """
    Graph attention that reweights the edges: Q_ij = A_ij * alpha_ij.

    alpha_ij = softmax over the neighbours j of i of LeakyReLU(a_dst . Wx_i + a_src . Wx_j),
    where x_i is row i of A. These are the attention weights of torch_geometric's GATConv; they
    are computed densely here because the graphs are complete or nearly so.
    Rows are multiplied by the number of neighbours, so uniform attention gives Q = A.
    """

    def __init__(self, nbr_nodes: int, hidden_dim: int):
        super().__init__()
        self.project = nn.Linear(nbr_nodes, hidden_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(hidden_dim, 1))
        self.a_dst = nn.Parameter(torch.empty(hidden_dim, 1))
        for weight in (self.project.weight, self.a_src, self.a_dst):
            nn.init.xavier_uniform_(weight)

    def attention(self, adj: torch.Tensor) -> torch.Tensor:
        """(b, n, n) attention weights; each row sums to 1 over the neighbours."""
        x = self.project(adj)
        scores = F.leaky_relu(x @ self.a_dst + (x @ self.a_src).transpose(1, 2), 0.2)
        no_edge = adj == 0
        # A finite minimum instead of -inf keeps nodes without neighbours free of NaN.
        scores = scores.masked_fill(no_edge, torch.finfo(scores.dtype).min)
        return scores.softmax(dim=2).masked_fill(no_edge, 0.0)

    def forward(self, adj: torch.Tensor) -> torch.Tensor:
        degree = (adj != 0).sum(dim=2, keepdim=True)
        return adj * self.attention(adj) * degree
