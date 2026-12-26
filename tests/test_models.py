import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from common import MODELS, Dataset, build_model, build_target_sequences, score
from gen_maxcut_data import make_graph
from helpers import random_graph
from models.Gat import EdgeAttention
from models.Gnn import split_mean
from models.Pointer import unit_rms
from solvers import multistart_1flip
from test_data import options

POINTER_MODELS = [("lstm", False), ("lstm", True), ("transformer", False), ("transformer", True)]
ALL_MODELS = POINTER_MODELS + [("gnn", False)]


def make_model(name, graph_encoding, n, hidden_dim=32):
    torch.manual_seed(0)
    return build_model({"model": name, "graph_encoding": graph_encoding, "nbr_nodes": n, "hidden_dim": hidden_dim})


def planted(n, count):
    W, solutions, cuts, certified = zip(*(make_graph(i, options("projection_planting", n)) for i in range(count)))
    return Dataset(np.stack(W), np.stack(solutions), np.array(cuts), np.array(certified), {})


def targets_of(data):
    return torch.as_tensor(build_target_sequences(data.solutions[:, 0]))


@pytest.mark.parametrize("name, graph_encoding", ALL_MODELS)
def test_model_overfits_32_graphs(name, graph_encoding):
    data = planted(12, 32)
    model = make_model(name, graph_encoding, 12, hidden_dim=64)
    adj, targets = torch.as_tensor(data.W), targets_of(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(300):
        optimizer.zero_grad()
        model(adj, targets).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    result = score(model, data)
    assert result["cut_ratio"] > (0.97 if name == "gnn" else 0.99), result
    assert result["one_sided"] == 0.0


@pytest.mark.parametrize("name, graph_encoding", ALL_MODELS)
def test_every_parameter_gets_a_gradient(name, graph_encoding):
    data = planted(9, 4)
    model = make_model(name, graph_encoding, 9)
    model(torch.as_tensor(data.W), targets_of(data)).backward()
    assert [k for k, p in model.named_parameters() if p.grad is None or not p.grad.any()] == []


@pytest.mark.parametrize("name, graph_encoding", POINTER_MODELS)
def test_loss_matches_a_step_by_step_reference(name, graph_encoding):
    n = 7
    data = planted(n, 5)
    model = make_model(name, graph_encoding, n).eval()
    targets = targets_of(data)
    losses = []
    for W, target in zip(torch.as_tensor(data.W), targets):
        adj = unit_rms(W[None])
        nodes = model.row_embed(model.edge_attention(adj) if graph_encoding else adj)
        encoded, state = model.encode(nodes)
        keys = torch.cat([encoded[0], model.end_key[None]])
        x, chosen = model.start, []
        for token in target[target != -100].tolist():
            decoded, state = model.decode(x[None, None], keys[None], state)
            allowed = [j for j in range(n + 1) if j not in chosen]
            scores = keys[allowed] @ decoded[0, 0] / keys.shape[1] ** 0.5
            losses.append(F.cross_entropy(scores[None], torch.tensor([allowed.index(token)])))
            chosen.append(token)
            x = nodes[0, token] if token < n else None
    assert model(torch.as_tensor(data.W), targets).item() == pytest.approx(torch.stack(losses).mean().item(), rel=1e-4)


@pytest.mark.parametrize("name, graph_encoding", POINTER_MODELS)
def test_greedy_partition_does_not_depend_on_the_batch(name, graph_encoding):
    adj = torch.as_tensor(planted(9, 12).W)
    model = make_model(name, graph_encoding, 9).eval()
    with torch.no_grad():
        together, alone = model(adj), torch.cat([model(a[None]) for a in adj])
    assert together.shape == (12, 9) and set(together.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(together, alone)


def test_edge_attention_matches_pyg_gatconv():
    n = 8
    W, _, _, _ = make_graph(0, options("fs", n))  # has missing edges
    layer = EdgeAttention(n, 16)
    conv = GATConv(n, 16, add_self_loops=False, bias=False)
    with torch.no_grad():
        conv.lin.weight.copy_(layer.project.weight)
        conv.att_src.copy_(layer.a_src.view(1, 1, -1))
        conv.att_dst.copy_(layer.a_dst.view(1, 1, -1))
        source, target = np.nonzero(W)
        _, (edges, alpha) = conv(torch.as_tensor(W), torch.as_tensor(np.stack([source, target])),
                                 return_attention_weights=True)
        ours = layer.attention(torch.as_tensor(W)[None])[0]
    expected = torch.zeros(n, n)
    expected[edges[1], edges[0]] = alpha[:, 0]
    assert 0 < len(source) < n * (n - 1)
    assert torch.allclose(ours, expected, atol=1e-6)


def test_edge_attention_is_a_times_alpha_and_survives_isolated_nodes():
    adj = torch.tensor([[[0.0, 2.0, -1.0, 0.0], [2.0, 0.0, 3.0, 0.0], [-1.0, 3.0, 0.0, 0.0], [0.0] * 4]])
    layer = EdgeAttention(4, 8)
    alpha, out = layer.attention(adj), layer(adj)
    assert alpha.sum(dim=2)[0].tolist() == pytest.approx([1, 1, 1, 0])
    assert torch.allclose(out, 2 * adj * alpha)  # every connected node has 2 neighbours
    out.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())
    torch.nn.init.zeros_(layer.a_src)
    torch.nn.init.zeros_(layer.a_dst)
    assert torch.allclose(layer(adj), adj)  # uniform attention changes nothing


def test_gnn_follows_the_node_order_and_takes_any_size(monkeypatch):
    model = make_model("gnn", False, None).eval()
    adj = torch.as_tensor(planted(15, 3).W)
    order = torch.randperm(15)
    noise = torch.randn(3, 15, model.noise_dim)
    with torch.no_grad():
        monkeypatch.setattr(torch, "randn", lambda *shape, device: noise)
        plain = model(adj)
        monkeypatch.setattr(torch, "randn", lambda *shape, device: noise[:, order])
        assert torch.equal(model(adj[:, order][:, :, order]), plain[:, order])
        monkeypatch.undo()
        for n in (2, 9, 40):
            assert model(torch.as_tensor(planted(max(n, 5), 2).W[:, :n, :n])).shape == (2, n)


def test_split_mean_adds_up_and_ignores_the_scale():
    W = torch.as_tensor(np.stack([random_graph(20, 0), random_graph(20, 1, signed=True)])).float()
    rest, mean, scale = split_mean(W)
    off_diagonal = 1 - torch.eye(20)
    assert torch.allclose(scale * (rest + mean * off_diagonal), W, atol=1e-5)
    assert torch.allclose(rest.sum(dim=(1, 2)), torch.zeros(2), atol=1e-3)
    assert torch.allclose(split_mean(1000 * W)[0], rest, atol=1e-5)
    assert all(torch.isfinite(x).all() for x in split_mean(off_diagonal[None]))  # all weights equal


def test_gnn_does_not_collapse_on_positive_weights():
    W = np.stack([random_graph(40, seed) for seed in range(64)]).astype(np.float32)
    best = np.array([multistart_1flip(w.astype(float), 50, np.random.default_rng(0))[1].max() for w in W])
    data = Dataset(W, np.ones((64, 1, 40), dtype=np.int8), best, np.zeros(64, bool), {})
    model = make_model("gnn", False, None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(150):
        optimizer.zero_grad()
        model(torch.as_tensor(W), torch.zeros(1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    result = score(model, data)
    assert result["one_sided"] == 0.0 and result["cut_ratio"] > 0.96  # a random partition: about 0.87


def test_gnn_loss_is_the_expected_cut():
    # With s = tanh(logits), sum(W)/4 - s'Ws/4 is the cut averaged over random labels with mean s.
    model = make_model("gnn", False, None)
    W = torch.as_tensor(planted(6, 1).W)
    seen = {}
    model.out.register_forward_hook(lambda m, i, o: seen.update(s=torch.tanh(o[0, :, 0])))
    loss = model(W, target_seq=torch.zeros(1, 7))
    A = (W / split_mean(W)[2])[0]
    labels = torch.tensor([[1.0 if code >> i & 1 else -1.0 for i in range(6)] for code in range(64)])
    chance = ((1 + labels * seen["s"]) / 2).prod(dim=1)
    cuts = 0.25 * (A.sum() - torch.einsum("bi,ij,bj->b", labels, A, labels))
    assert (chance * cuts).sum().item() == pytest.approx((A.sum() / 4 - 6 * loss / 4).item(), abs=1e-5)


@pytest.mark.parametrize("n", [70, 140])
def test_default_sizes_have_similar_parameter_counts(n):
    counts = [sum(p.numel() for p in make_model(name, g, n, MODELS[name]).parameters()) for name, g in ALL_MODELS]
    assert max(counts) < 1.1 * min(counts)


def test_gnn_refuses_graph_encoding():
    with pytest.raises(ValueError):
        make_model("gnn", True, 5)
