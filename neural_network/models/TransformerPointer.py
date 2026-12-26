import torch
import torch.nn as nn

from models.Pointer import PointerModel


class TransformerNetwork(PointerModel):
    """Pointer network with a transformer encoder and a transformer decoder."""

    def __init__(self, nbr_nodes: int, hidden_dim: int, graph_encoding: bool = False,
                 n_heads: int = 4, num_encoder_layers: int = 4, num_decoder_layers: int = 3):
        super().__init__(nbr_nodes, hidden_dim, graph_encoding)
        self.name = "TransformerNetwork"
        # Targets are sorted by node index, so the model has to know each node's index and
        # the current step.
        self.node_position = nn.Parameter(0.1 * torch.randn(nbr_nodes, hidden_dim))
        self.step_position = nn.Parameter(0.1 * torch.randn(nbr_nodes + 1, hidden_dim))
        # Normalising before each block (norm_first) keeps training stable without warm-up.
        options = {"d_model": hidden_dim, "nhead": n_heads, "dim_feedforward": 4 * hidden_dim,
                   "dropout": 0.0, "batch_first": True, "norm_first": True}
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**options), num_encoder_layers,
                                             norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**options), num_decoder_layers,
                                             norm=nn.LayerNorm(hidden_dim))

    def encode(self, nodes):
        return self.encoder(nodes + self.node_position), None

    def decode(self, inputs, keys, state):
        """The state is every earlier input; the decoder attends to all of them."""
        seen = inputs if state is None else torch.cat([state, inputs], dim=1)
        length = seen.shape[1]
        causal = nn.Transformer.generate_square_subsequent_mask(length, device=seen.device)
        decoded = self.decoder(seen + self.step_position[:length], keys, tgt_mask=causal, tgt_is_causal=True)
        return decoded[:, -inputs.shape[1]:], seen
