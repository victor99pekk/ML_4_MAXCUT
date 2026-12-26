# `Max-Cut`: Learning based approaches

This repository contains the code for my study `maximum cut: learning based approaches` read the paper at this link: [https://victor99pekk.github.io/ML_4_MAXCUT/](https://victor99pekk.github.io/ML_4_MAXCUT/) 

In this study I __(i)__ explored ways of generating training with planted solutions for the (SL) of the `NP-hard` problem maxcut, __(ii)__ trained `neural models` to solve maxcut, __(iii)__ studied the properties of the graphs we can generate with planted solutions, as well as studied the `Geonman & Williamson` lower bound to derive `FS-graphs` which are harder for heuristic algorithms to solve and where learning based approaches might have a benefit.

`run_on_gpu.ipynb` provides an easy tutorial how you can generate data and train the models used in this project. This can be done on either GPUs (free via opening this the notebook in google colba) with cuda, or on a cpu.\
__link__: [run_on_gpu.ipynb](run_on_gpu.ipynb)

### Setup
Install [uv](https://docs.astral.sh/uv/), then run from the repository root:
```bash
make setup
make gen_data data_type=train nbr_nodes=10 nbr_graphs=10000
make gen_data data_type=validation nbr_nodes=10
make gen_data data_type=test nbr_nodes=10
make train model=transformer nbr_nodes=10 epochs=5
make evaluate model=transformer nbr_nodes=10
make test
```
`graph_type` is one of the following. `make gen_data` stores whether each label is a proven optimum.

| Family | Label | Use |
|---|---|---|
| `projection_planting` | proven, planted | main benchmark, at n = 140: no baseline below solves it. At n = 70 tabu search does |
| `karloff` | proven, n >= 20 | test only: hard for a single GW rounding, easy for local search |
| `random_dense` | best known | ordinary dense graphs, easy for tabu search |
| `fs` | best known, or exact with `args="--exact_seconds 20"` | the SDP bound is far above the true cut |
| `bqp_planting` | proven, planted | sanity check: one row reveals the answer |

### Baselines
`make baselines graph_type=projection_planting nbr_nodes=140 workers=4` scores classical methods on the generated test split. The table shows the best cut found on each graph divided by the stored cut (100 graphs per family, n = 140). The random, 1-flip and Goemans-Williamson (GW) columns use 1,000 tries per graph, and tabu search uses 20 starts of 10,000 steps.

| Family | Random | One row | 1-flip | GW | GW + 1-flip | Tabu |
|---|---|---|---|---|---|---|
| `projection_planting` | 0.590 | 0.483 | 0.958 | 0.862 | 0.958 | 0.965 |
| `karloff` | 0.731 | 0.746 | 1.000 | 1.000 | 1.000 | 1.000 |
| `random_dense` | 0.950 | 0.941 | 0.9996 | 0.997 | 0.9999 | 1.000 |
| `fs` | 0.618 | 0.611 | 1.000 | 0.9999 | 1.000 | 1.000 |
| `bqp_planting` | 0.289 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

"One row" splits the nodes by their weight to node 0 only, so a value near 1 means that the family leaks its answer. The labels of `random_dense` and `fs` come from tabu search, so 1.000 there means "best known", not optimal. Averages per try, the share of solved graphs and times are in [results/baselines](results/baselines/).

### Models
Choose one with `make train model=...`. With the default sizes each has about 1.1 million parameters at n = 140.

| Model | Trained on | Graph sizes | Output |
|---|---|---|---|
| `lstm` | planted or best known partitions | the training size only | nodes of set 1, one at a time |
| `transformer` | planted or best known partitions | the training size only | nodes of set 1, one at a time |
| `transformer graph_encoding=True` | same | same | same, after graph attention reweights the edges: `Q_ij = A_ij * alpha_ij` |
| `gnn` | cut value, no labels needed | any | a side for every node, a new random try on every call |

Training uses Adam with gradient clipping. It lowers the learning rate when the validation cut ratio stalls, and stops after 20 validations without a better one (`args="--patience 20"`). `make evaluate` also reports the cut after 1-flip local search. A trained GNN can be tested on other sizes and with several tries per graph:
```bash
make evaluate model=gnn nbr_nodes=70 args="--test_nodes 140 --tries 100"
```

Each training run saves its best weights, settings, metrics and a plot in `neural_network/experiments/nbr_<i>/`.

### Other links in repo
`(i)`     [data generation](data/gen_maxcut_data.py)\
`(ii)`    [Neural models](neural_network/models/)\
`(iii)`   [baselines](data/baselines.py)\
`(iv)`   [training of networks](neural_network/train_network.py)\
`(v)`   [sources](pdfs/)