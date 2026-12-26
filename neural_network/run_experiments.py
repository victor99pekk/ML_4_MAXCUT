"""
Run the experiment grid: every model on both training families, at n = 20 and n = 140, 3 seeds.

Missing datasets are generated first. Every finished run is saved in
<out_dir>/<family>_n=<n>/<model>_seed=<seed>/, and finished runs are skipped, so the same
command continues after an interruption. summarize.py turns the results into tables.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from common import get_device, load_dataset, score
from gen_maxcut_data import make_dataset
from train_network import make_parser, train, write_json

MODELS = ["lstm", "transformer", "transformer_gat", "gnn"]
FAMILIES = ["projection_planting", "random_dense"]
# label_steps: tabu steps per search for the training labels of random_dense. Validation and
# test labels use the generator's default of 2,000.
SIZES = {
    20: {"train_graphs": 100_000, "epochs": 5, "eval_every": 25_000, "label_steps": 200},
    140: {"train_graphs": 40_000, "epochs": 10, "eval_every": 10_000, "label_steps": 1000},
}
TEST_GRAPHS = 300
TRIES = 1000  # as many as the random, 1-flip and GW baselines get


def ensure_data(data_dir, split, graph_type, n, count, steps=2000, workers=1):
    """Generate the dataset unless it exists. Returns it."""
    path = Path(data_dir) / split / f"{graph_type}_n={n}.npz"
    options = {"nbr_nodes": n, "data_type": split, "nbr_graphs": count, "seed": 0, "graph_type": graph_type,
               "nbr_planted": n // 2, "dim": 3, "starts": 20, "steps": steps, "exact_seconds": 0.0, "workers": workers}
    if path.exists():
        data = load_dataset(data_dir, split, graph_type, n)
        different = {k: data.info.get(k) for k, v in options.items() if k != "workers" and data.info.get(k) != v}
        if different:
            raise SystemExit(f"{path} was made with other options: {different}. Move it away or use another --data_dir")
        return data
    print(f"Generating {count} {graph_type} graphs, n={n}, {split}", flush=True)
    make_dataset(options, path)
    return load_dataset(data_dir, split, graph_type, n)


def transfer_targets(model_name, graph_type, n):
    """Test sets the model was not trained for. Only the GNN can change the graph size."""
    other_family = next(f for f in FAMILIES if f != graph_type)
    targets = [(other_family, n), ("karloff", n), ("fs", n)]
    if model_name == "gnn":
        targets += [(graph_type, m) for m in (20, 70, 140) if m != n]
    return targets


def run_one(model_name, graph_type, n, seed, data, args, run_dir):
    size = SIZES[n]
    config = vars(make_parser().parse_args([]))
    config.update(model=model_name.removesuffix("_gat"), graph_encoding=model_name.endswith("_gat"),
                  graph_type=graph_type, nbr_nodes=n, seed=seed, epochs=args.epochs or size["epochs"],
                  eval_every=size["eval_every"], patience=12, val_graphs=TEST_GRAPHS, data_dir=args.data_dir)
    del config["out_dir"]
    # Build the run next to its final place: a directory without ".part" is always complete.
    part = run_dir.with_name(run_dir.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    model = train(config, data, part)
    if not json.loads((part / "metrics.json").read_text())["completed"]:
        raise SystemExit("Interrupted. Run the same command again to continue")

    evaluation = {"test": score(model, data["test"], polish=True), "transfer": {}}
    if model_name == "gnn":
        evaluation["test_many_tries"] = score(model, data["test"], tries=args.tries, polish=True)
    for family, m in transfer_targets(model_name, graph_type, n):
        target = ensure_data(args.data_dir, "test", family, m, args.test_graphs, workers=args.workers)
        evaluation["transfer"][f"{family}_n={m}"] = score(model, target, polish=True)
    write_json(part / "evaluation.json", evaluation)
    part.rename(run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train_graphs", type=int, help="Default: per size, see SIZES")
    parser.add_argument("--test_graphs", type=int, default=TEST_GRAPHS)
    parser.add_argument("--epochs", type=int, help="Default: per size, see SIZES")
    parser.add_argument("--tries", type=int, default=TRIES, help="gnn: random tries per test graph")
    parser.add_argument("--workers", type=int, default=2, help="Processes for generating data")
    parser.add_argument("--data_dir", default="data/experiments")
    parser.add_argument("--out_dir", default="results/runs")
    args = parser.parse_args()

    # Seed by seed, so that an unfinished grid already covers every model and family.
    todo = [(n, family, seed, model) for n in args.sizes for seed in args.seeds
            for family in args.families for model in args.models]
    total = len(todo)

    def directory(n, family, seed, model):
        return Path(args.out_dir) / f"{family}_n={n}" / f"{model}_seed={seed}"

    todo = [run for run in todo if not directory(*run).exists()]
    print(f"{total - len(todo)} of {total} runs are already done")
    print(f"Training on: {get_device()}")
    if get_device().type == "cpu" and any(run[0] > 20 for run in todo):
        print("WARNING: no GPU found. The n = 140 runs would take days")
    loaded, data = None, None
    for i, (n, family, seed, model) in enumerate(todo, 1):
        if loaded != (n, family):
            data = None  # free the previous dataset first
            size = SIZES[n]
            data = {
                "train": ensure_data(args.data_dir, "train", family, n, args.train_graphs or size["train_graphs"],
                                     size["label_steps"], args.workers),
                "validation": ensure_data(args.data_dir, "validation", family, n, args.test_graphs, workers=args.workers),
                "test": ensure_data(args.data_dir, "test", family, n, args.test_graphs, workers=args.workers),
            }
            loaded = (n, family)
        print(f"\n=== run {i} of {len(todo)}: {model}, {family}, n={n}, seed {seed}", flush=True)
        start = time.time()
        run_one(model, family, n, seed, data, args, directory(n, family, seed, model))
        print(f"Finished in {(time.time() - start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
