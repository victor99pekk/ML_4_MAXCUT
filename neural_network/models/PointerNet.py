import torch.nn as nn

from models.Pointer import PointerModel


class PointerNetwork(PointerModel):
    """Pointer network with an LSTM encoder and an LSTM decoder."""

    def __init__(self, nbr_nodes: int, hidden_dim: int, graph_encoding: bool = False):
        super().__init__(nbr_nodes, hidden_dim, graph_encoding)
        self.name = "LSTM-PointerNetwork"
        self.encoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def encode(self, nodes):
        return self.encoder(nodes)

    def decode(self, inputs, keys, state):
        return self.decoder(inputs, state)
