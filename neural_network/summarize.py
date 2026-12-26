"""
Turn the results of run_experiments.py and data/baselines.py into results/summary.md and
results/summary.png. Model scores are the mean and standard deviation over seeds.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"lstm": "LSTM", "transformer": "Transformer", "transformer_gat": "Transformer + GAT", "gnn": "GNN"}


def load_runs(out_dir):
    """{(family_n, model): [(metrics, evaluation), ...]}, one entry per finished seed."""
    runs = defaultdict(list)
    for path in sorted(Path(out_dir).glob("*/*_seed=*/evaluation.json")):
        model = path.parent.name.split("_seed=")[0]
        metrics = json.loads((path.parent / "metrics.json").read_text())
        runs[path.parent.parent.name, model].append((metrics, json.loads(path.read_text())))
    return runs


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    return f"{np.mean(values):.3f}" + (f" ± {np.std(values, ddof=1):.3f}" if len(values) > 1 else "")


def baseline_rows(path):
    """Rows (name, one try, one try + 1-flip, best, best + 1-flip, ms per graph)."""
    methods = json.loads(path.read_text())["methods"]

    def cell(method, kind):
        return f"{methods[method][f'cut_ratio_{kind}']:.3f}"

    def ms(method):
        return f"{methods[method]['ms_per_graph']:.0f}"

    return [
        ("Random partition", cell("random", "average"), cell("1_flip", "average"),
         cell("random", "best"), cell("1_flip", "best"), ms("1_flip")),
        ("One row", cell("one_row", "best"), "–", "–", "–", ms("one_row")),
        ("GW", cell("gw", "average"), cell("gw_1_flip", "average"),
         cell("gw", "best"), cell("gw_1_flip", "best"), ms("gw_1_flip")),
        ("Tabu", cell("tabu", "average"), "–", cell("tabu", "best"), "–", ms("tabu")),
    ]


def model_row(model, runs):
    test = [evaluation["test"] for _, evaluation in runs]
    many = [evaluation.get("test_many_tries", {}) for _, evaluation in runs]
    return (NAMES[model], spread([t["cut_ratio"] for t in test]), spread([t["cut_ratio_1_flip"] for t in test]),
            spread([m.get("cut_ratio_best") for m in many]), spread([m.get("cut_ratio_1_flip_best") for m in many]),
            f"{np.mean([metrics['inference_ms_per_graph'] for metrics, _ in runs]):.1f}")


def table(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--baselines", default="results/baselines/test")
    parser.add_argument("--out", default="results/summary", help="Path without extension")
    args = parser.parse_args()
    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"no finished runs in {args.runs}")

    text = ["""# Results

Cut value divided by the stored cut, over all test graphs. The stored cut is the optimum for
`projection_planting` and `karloff`, and the best known cut for `random_dense` and `fs`.
"One try" is an average single attempt. "Best" is the best of 1,000 tries per graph (20 for tabu);
only the GNN and the baselines are random. "+ 1-flip" improves every try with 1-flip local search,
so for a random partition it is the plain 1-flip baseline. Models show mean ± standard deviation
over seeds. Times are per graph: one try for the models (one graph at a time), all tries for the
baselines (one CPU thread).
"""]
    datasets = sorted({key[0] for key in runs}, key=lambda d: (int(d.split("n=")[1]), d))
    header = ["Method", "One try", "One try + 1-flip", "Best", "Best + 1-flip", "ms per graph", "Seeds"]
    figure, axes = plt.subplots(1, len(datasets), figsize=(1 + 4 * len(datasets), 4), squeeze=False)
    for dataset, ax in zip(datasets, axes[0]):
        rows = []
        baseline_file = Path(args.baselines) / f"{dataset}.json"
        if baseline_file.exists():
            rows += [(*row, "–") for row in baseline_rows(baseline_file)]
        models = [m for m in NAMES if (dataset, m) in runs]
        rows += [(*model_row(m, runs[dataset, m]), str(len(runs[dataset, m]))) for m in models]
        devices = sorted({json.loads(p.read_text())["device"] for p in Path(args.runs).glob(f"{dataset}/*/config.json")})
        text.append(f"## {dataset}\n\nModels ran on: {', '.join(devices)}\n\n" + table(header, rows))

        names = [row[0] for row in rows]
        values = [float(row[1].split()[0]) for row in rows]
        ax.barh(names, values, color=["#9aa5b1"] * (len(rows) - len(models)) + ["#2f6fab"] * len(models))
        for y, value in enumerate(values):
            ax.text(value + 0.01, y, f"{value:.3f}", va="center", fontsize=8)
        ax.set(title=dataset, xlim=(0, 1.15), xlabel="cut / stored cut, one try")
        ax.invert_yaxis()

    rows = []
    for (dataset, model), finished in sorted(runs.items()):
        for target in finished[0][1]["transfer"]:
            scores = [evaluation["transfer"][target] for _, evaluation in finished if target in evaluation["transfer"]]
            rows.append((NAMES[model], dataset, target, spread([s["cut_ratio"] for s in scores]),
                         spread([s["cut_ratio_1_flip"] for s in scores])))
    text.append("## Tested on graphs the model was not trained for\n\n"
                + table(["Model", "Trained on", "Tested on", "One try", "One try + 1-flip"], rows))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(text))
    figure.tight_layout()
    figure.savefig(out.with_suffix(".png"), dpi=150)
    print(f"Saved {out}.md and {out}.png")


if __name__ == "__main__":
    main()
