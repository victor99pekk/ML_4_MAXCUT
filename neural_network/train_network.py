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


GRADIENT_CLIP = 1.0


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
    The learning rate drops to 30% whenever a quarter of config["patience"] scores in a row bring
    no new best cut ratio, and training stops early after config["patience"] of them.
    Ctrl-C also ends training early; any other exception propagates.
    """
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    X = torch.as_tensor(train_data.W, device=device)
    targets = torch.as_tensor(build_target_sequences(train_data.solutions[:, 0]), device=device)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.3, patience=config["patience"] // 4, threshold=0.0)
    best = float("-inf")
    samples_seen, since_eval, loss_sum, since_best = 0, 0, 0.0, 0

    def evaluate_and_checkpoint():
        nonlocal best, since_eval, loss_sum, since_best
        entry = {"samples_seen": samples_seen,
                 "learning_rate": optimizer.param_groups[0]["lr"],
                 "train_loss": loss_sum / since_eval if since_eval else None,
                 **score(model, val_data)}
        history.append(entry)
        since_best += 1
        if entry["cut_ratio"] > best:
            best, since_best = entry["cut_ratio"], 0
            torch.save(model.state_dict(), run_dir / "weights.pth")
        scheduler.step(entry["cut_ratio"])
        since_eval, loss_sum = 0, 0.0
        print(f"samples {samples_seen}: train loss {entry['train_loss']}, "
              f"val cut ratio {entry['cut_ratio']:.5f}, "
              f"val partition accuracy {entry['partition_accuracy']:.5f}")
        if entry["one_sided"] > 0.5:
            print(f"WARNING: collapsed, {entry['one_sided']:.0%} of the partitions put every node on one side")

    completed, stopped_early = False, False
    model.train()
    try:
        for _ in range(config["epochs"]):
            # Drawn on the CPU: score() cannot restore the random state of Apple GPUs.
            for idx in torch.randperm(len(X)).to(device).split(config["batch_size"]):
                optimizer.zero_grad()
                with torch.amp.autocast(device.type, enabled=use_amp):
                    loss = model(X[idx], target_seq=targets[idx])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {loss.item()} after {samples_seen} samples")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                scaler.step(optimizer)
                scaler.update()
                samples_seen += len(idx)
                since_eval += len(idx)
                loss_sum += loss.item() * len(idx)
                if since_eval >= config["eval_every"]:
                    evaluate_and_checkpoint()
                    if since_best >= config["patience"]:
                        stopped_early = True
                        break
            if stopped_early:
                print(f"Stopping: no better cut ratio in the last {since_best} validations")
                break
        completed = True
    except KeyboardInterrupt:
        print("\n[Ctrl-C] leaving training loop early")
    if since_eval or not history:
        evaluate_and_checkpoint()
    return {"samples_seen": samples_seen, "completed": completed, "stopped_early": stopped_early,
            "best_val_cut_ratio": best}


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
        elif device.type == "mps":
            torch.mps.synchronize()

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
    ax_cut.plot(samples, [h["cut_ratio"] for h in history], label="cut ratio")
    ax_cut.plot(samples, [h["partition_accuracy"] for h in history], label="partition accuracy")
    ax_cut.set(xlabel="Training samples seen", ylabel="Validation score")
    ax_cut.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def train(config, data, run_dir):
    """
    Train one model and save weights.pth, config.json, metrics.json and history.png in run_dir.
    data maps "train", "validation" and "test" to datasets. Returns the best model.
    """
    config = {**config, "data": {split: data[split].info for split in ("train", "validation", "test")}}
    if config["hidden_dim"] is None:
        config["hidden_dim"] = MODELS[config["model"]]
    torch.manual_seed(config["seed"])
    model = build_model(config).to(get_device())
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    config["parameters"] = sum(p.numel() for p in model.parameters())
    config["device"] = str(get_device())
    write_json(run_dir / "config.json", config)
    print(f"Run directory: {run_dir}")

    val_data = data["validation"].head(config["val_graphs"])
    history = []
    start = time.perf_counter()
    result = training_loop(model, optimizer, data["train"], val_data, config, run_dir, history)
    result["train_seconds"] = time.perf_counter() - start

    model.load_state_dict(torch.load(run_dir / "weights.pth", weights_only=True))
    result["test"] = score(model, data["test"], polish=True)
    result["inference_ms_per_graph"] = measure_inference_speed(model, data["test"].W[:200])
    result["history"] = history
    write_json(run_dir / "metrics.json", result)
    plot_history(history, f"{model.name}, {config['graph_type']}, n={config['nbr_nodes']}", run_dir / "history.png")
    print(f"Test cut ratio {result['test']['cut_ratio']:.5f}, "
          f"after 1-flip {result['test']['cut_ratio_1_flip']:.5f}, "
          f"{result['inference_ms_per_graph']:.2f} ms per graph")
    print(f"Saved weights, config, metrics and plot to {run_dir}")
    return model


def make_parser():
    parser = argparse.ArgumentParser(description="Train a network for Max-Cut")
    parser.add_argument("--nbr_nodes", type=int, default=10, help="Number of nodes")
    parser.add_argument("--graph_type", default="projection_planting", help="Family to train on")
    parser.add_argument("--model", default="lstm", choices=sorted(MODELS), help="Model type to use")
    parser.add_argument("--graph_encoding", type=str2bool, default=False,
                        help="lstm, transformer: reweight the edges with graph attention (GAT) first")
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=20,
                        help="Stop after this many validations without a new best cut ratio")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int,
                        help=f"Default per model, for about equal parameter counts: {MODELS}")
    parser.add_argument("--eval_every", type=int, default=5000, help="Training samples between validations")
    parser.add_argument("--val_graphs", type=int, default=200, help="Validation graphs used per validation")
    parser.add_argument("--seed", type=int, default=0, help="Seed for weights and batch order")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="neural_network/experiments")
    return parser


def main():
    config = vars(make_parser().parse_args())
    data = {split: load_dataset(config["data_dir"], split, config["graph_type"], config["nbr_nodes"])
            for split in ("train", "validation", "test")}
    train(config, data, new_run_dir(config["out_dir"]))


if __name__ == "__main__":
    main()
