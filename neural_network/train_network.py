import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (MODELS, build_model, build_target_sequences, get_device,
                    load_dataset, score, str2bool)


def new_run_dir(out_dir):
    i = 1
    while (Path(out_dir) / f"nbr_{i}").exists():
        i += 1
    run_dir = Path(out_dir) / f"nbr_{i}"
    run_dir.mkdir(parents=True)
    return run_dir


def training_loop(model, optimizer, train_data, val_data, config, run_dir, history):
    """
    Train for config["epochs"] epochs. Every config["eval_every"] samples, and once at the
    end, score the model on validation graphs. The best weights go to run_dir/weights.pth.
    Ctrl-C ends training early; any other exception propagates.
    """
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    X_train, Y_train, _ = train_data
    n, batch_size = X_train.shape[1], config["batch_size"]
    X = torch.as_tensor(X_train, device=device)
    targets = torch.tensor(build_target_sequences(Y_train, n), device=device)
    best = float("-inf")
    samples_seen, since_eval, loss_sum = 0, 0, 0.0

    def evaluate_and_checkpoint():
        nonlocal best, since_eval, loss_sum
        entry = {"samples_seen": samples_seen,
                 "train_loss": loss_sum / since_eval if since_eval else None,
                 **score(model, *val_data)}
        history.append(entry)
        if entry["cut_ratio"] > best:
            best = entry["cut_ratio"]
            torch.save(model.state_dict(), run_dir / "weights.pth")
        since_eval, loss_sum = 0, 0.0
        print(f"samples {samples_seen}: train loss {entry['train_loss']}, "
              f"val cut/optimal {entry['cut_ratio']:.5f}, "
              f"val partition accuracy {entry['partition_accuracy']:.5f}")

    completed = False
    model.train()
    try:
        for _ in range(config["epochs"]):
            for idx in torch.randperm(len(X), device=device).split(batch_size):
                optimizer.zero_grad()
                with torch.amp.autocast(device.type, enabled=use_amp):
                    loss = model(X[idx], target_seq=targets[idx])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {loss.item()} after {samples_seen} samples")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                samples_seen += len(idx)
                since_eval += len(idx)
                loss_sum += loss.item() * len(idx)
                if since_eval >= config["eval_every"]:
                    evaluate_and_checkpoint()
        completed = True
    except KeyboardInterrupt:
        print("\n[Ctrl-C] leaving training loop early")
    if since_eval or not history:
        evaluate_and_checkpoint()
    return {"samples_seen": samples_seen, "completed": completed, "best_val_cut_ratio": best}


@torch.no_grad()
def measure_inference_speed(model, X, compile_model=False):
    """Average milliseconds per graph, one graph at a time, after one warm-up call."""
    was_training = model.training
    model.eval()
    # Keep the compiled wrapper out of `model`: storing it as an attribute makes the model
    # its own submodule, and every later model.eval() recurses forever.
    run = torch.compile(model) if compile_model else model
    device = next(model.parameters()).device
    X = torch.as_tensor(X, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    run(X[:1])
    sync()
    start = time.perf_counter()
    for i in range(len(X)):
        run(X[i:i + 1])
    sync()
    elapsed = time.perf_counter() - start
    model.train(was_training)
    return 1000 * elapsed / len(X)


def plot_history(history, title, path):
    samples = [h["samples_seen"] for h in history]
    fig, (ax_loss, ax_cut) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(samples, [h["train_loss"] for h in history])
    ax_loss.set(xlabel="Training samples seen", ylabel="Training loss")
    ax_cut.plot(samples, [h["cut_ratio"] for h in history], label="cut / optimal")
    ax_cut.plot(samples, [h["partition_accuracy"] for h in history], label="partition accuracy")
    ax_cut.set(xlabel="Training samples seen", ylabel="Validation score")
    ax_cut.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train a network for Max-Cut")
    parser.add_argument("--nbr_nodes", type=int, default=10, help="Number of nodes")
    parser.add_argument("--model", default="lstm", choices=sorted(MODELS), help="Model type to use")
    parser.add_argument("--graph_encoding", type=str2bool, default=False, help="Use graph encoding (GAT)")
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--eval_every", type=int, default=5000, help="Training samples between validations")
    parser.add_argument("--val_graphs", type=int, default=200, help="Validation graphs used per validation")
    parser.add_argument("--seed", type=int, default=0, help="Seed for weights and batch order")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="neural_network/experiments")
    config = vars(parser.parse_args())

    n = config["nbr_nodes"]
    data = {split: load_dataset(Path(config["data_dir"]) / split / f"{split}_n={n}.csv")
            for split in ("train", "validation", "test")}
    for split, (X, _, _) in data.items():
        if X.shape[1] != n:
            raise ValueError(f"{split} graphs have {X.shape[1]} nodes, expected {n}")

    torch.manual_seed(config["seed"])
    model = build_model(config).to(get_device())
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    config["parameters"] = sum(p.numel() for p in model.parameters())
    config["device"] = str(get_device())

    run_dir = new_run_dir(config["out_dir"])
    write_json(run_dir / "config.json", config)
    print(f"Run directory: {run_dir}")

    val_data = tuple(a[:config["val_graphs"]] for a in data["validation"])
    history = []
    start = time.perf_counter()
    result = training_loop(model, optimizer, data["train"], val_data, config, run_dir, history)
    result["train_seconds"] = time.perf_counter() - start

    model.load_state_dict(torch.load(run_dir / "weights.pth", weights_only=True))
    result["test"] = score(model, *data["test"])
    result["inference_ms_per_graph"] = measure_inference_speed(model, data["test"][0][:200])
    result["history"] = history
    write_json(run_dir / "metrics.json", result)
    plot_history(history, f"{model.name}, n={n}", run_dir / "history.png")
    print(f"Test cut/optimal {result['test']['cut_ratio']:.5f}, "
          f"partition accuracy {result['test']['partition_accuracy']:.5f}, "
          f"{result['inference_ms_per_graph']:.2f} ms per graph")
    print(f"Saved weights, config, metrics and plot to {run_dir}")


if __name__ == "__main__":
    main()
