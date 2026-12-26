import argparse
import json
import sys
from pathlib import Path

import torch

from common import MODELS, build_model, get_device, load_dataset, score, str2bool
from train_network import measure_inference_speed


def find_latest_run(out_dir, model_name, n):
    """Most recently saved run of this model and graph size."""
    matches = []
    for path in Path(out_dir).glob("nbr_*/config.json"):
        config = json.loads(path.read_text())
        weights = path.parent / "weights.pth"
        if config["model"] == model_name and config["nbr_nodes"] == n and weights.exists():
            matches.append((weights.stat().st_mtime, path.parent))
    if not matches:
        raise FileNotFoundError(f"no saved {model_name} run with n={n} in {out_dir}; train one first")
    return max(matches)[1]


def load_run(run_dir):
    config = json.loads((Path(run_dir) / "config.json").read_text())
    model = build_model(config).to(get_device())
    model.load_state_dict(torch.load(Path(run_dir) / "weights.pth", map_location=get_device(), weights_only=True))
    return model.eval(), config


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained Max-Cut model")
    parser.add_argument("--run", help="Run directory. Default: latest run matching --model and --nbr_nodes")
    parser.add_argument("--model", default="lstm", choices=sorted(MODELS))
    parser.add_argument("--nbr_nodes", type=int, default=10)
    parser.add_argument("--graph_type", help="Family to test on. Default: the one the run was trained on")
    parser.add_argument("--test_nodes", type=int, help="gnn: graph size to test on. Default: the training size")
    parser.add_argument("--tries", type=int, default=1, help="gnn: random tries per graph")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--compile_model", type=str2bool, default=False, help="Time inference with torch.compile")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="neural_network/experiments")
    args = parser.parse_args()
    if args.compile_model and sys.platform == "darwin":
        # Compiled code can load a second OpenMP runtime, which deadlocks when Python exits.
        parser.error("--compile_model True is not supported on macOS")

    run_dir = Path(args.run) if args.run else find_latest_run(args.out_dir, args.model, args.nbr_nodes)
    model, config = load_run(run_dir)
    graph_type = args.graph_type or config["graph_type"]
    test_nodes = args.test_nodes or config["nbr_nodes"]
    if config["model"] != "gnn" and (test_nodes != config["nbr_nodes"] or args.tries > 1):
        parser.error("--test_nodes and --tries need a gnn: the other models handle one size and are deterministic")
    data = load_dataset(args.data_dir, args.split, graph_type, test_nodes)
    result = score(model, data, tries=args.tries, polish=True)
    result["inference_ms_per_graph"] = measure_inference_speed(model, data.W[:200], args.compile_model)
    print(f"Run: {run_dir} ({config['model']}, n={config['nbr_nodes']}, "
          f"trained on {config['graph_type']}), tested on: {graph_type} {args.split}, n={test_nodes}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
