# Results

Cut value divided by the stored cut, over all test graphs. The stored cut is the optimum for
`projection_planting` and `karloff`, and the best known cut for `random_dense` and `fs`.
"One try" is an average single attempt. "Best" is the best of 1,000 tries per graph (20 for tabu);
only the GNN and the baselines are random. "+ 1-flip" improves every try with 1-flip local search,
so for a random partition it is the plain 1-flip baseline. Models show mean ± standard deviation
over seeds. Times are per graph: one try for the models (one graph at a time), all tries for the
baselines (one CPU thread).

## projection_planting_n=20

Models ran on: mps

| Method | One try | One try + 1-flip | Best | Best + 1-flip | ms per graph | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Random partition | 0.318 | 0.937 | 0.884 | 1.000 | 1 | – |
| One row | 0.688 | – | – | – | 0 | – |
| GW | 0.779 | 0.942 | 1.000 | 1.000 | 11 | – |
| Tabu | 0.999 | – | 1.000 | – | 256 | – |
| LSTM | 0.784 | 0.940 | – | – | 5.1 | 1 |

## projection_planting_n=140

Models ran on: cuda

| Method | One try | One try + 1-flip | Best | Best + 1-flip | ms per graph | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Random partition | 0.340 | 0.933 | 0.588 | 0.957 | 55 | – |
| One row | 0.482 | – | – | – | 0 | – |
| GW | 0.763 | 0.933 | 0.861 | 0.958 | 424 | – |
| Tabu | 0.960 | – | 0.964 | – | 567 | – |
| LSTM | 0.435 ± 0.002 | 0.933 ± 0.000 | – | – | 45.1 | 3 |
| Transformer | 0.543 ± 0.005 | 0.932 ± 0.001 | – | – | 237.1 | 3 |
| Transformer + GAT | 0.531 ± 0.004 | 0.932 ± 0.001 | – | – | 232.3 | 3 |
| GNN | 0.933 ± 0.001 | 0.940 ± 0.000 | 0.956 ± 0.001 | 0.959 ± 0.000 | 8.9 | 3 |

## random_dense_n=140

Models ran on: cuda

| Method | One try | One try + 1-flip | Best | Best + 1-flip | ms per graph | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Random partition | 0.927 | 0.991 | 0.949 | 1.000 | 58 | – |
| One row | 0.941 | – | – | – | 0 | – |
| GW | 0.987 | 0.996 | 0.997 | 1.000 | 507 | – |
| Tabu | 1.000 | – | 1.000 | – | 455 | – |
| LSTM | 0.939 ± 0.000 | 0.992 ± 0.000 | – | – | 45.1 | 3 |
| Transformer | 0.946 ± 0.005 | 0.992 ± 0.000 | – | – | 267.3 | 3 |
| Transformer + GAT | 0.955 ± 0.003 | 0.992 ± 0.000 | – | – | 267.5 | 3 |
| GNN | 0.997 ± 0.000 | 0.997 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8.6 | 3 |

## Tested on graphs the model was not trained for

| Model | Trained on | Tested on | One try | One try + 1-flip |
| --- | --- | --- | --- | --- |
| GNN | projection_planting_n=140 | random_dense_n=140 | 0.983 ± 0.006 | 0.994 ± 0.000 |
| GNN | projection_planting_n=140 | karloff_n=140 | 0.902 ± 0.029 | 0.987 ± 0.009 |
| GNN | projection_planting_n=140 | fs_n=140 | 0.976 ± 0.002 | 0.981 ± 0.002 |
| GNN | projection_planting_n=140 | projection_planting_n=20 | 0.910 ± 0.027 | 0.957 ± 0.003 |
| GNN | projection_planting_n=140 | projection_planting_n=70 | 0.929 ± 0.001 | 0.936 ± 0.001 |
| LSTM | projection_planting_n=140 | random_dense_n=140 | 0.204 ± 0.035 | 0.993 ± 0.000 |
| LSTM | projection_planting_n=140 | karloff_n=140 | 0.401 ± 0.135 | 0.970 ± 0.001 |
| LSTM | projection_planting_n=140 | fs_n=140 | 0.360 ± 0.176 | 0.985 ± 0.001 |
| Transformer | projection_planting_n=140 | random_dense_n=140 | 0.184 ± 0.152 | 0.993 ± 0.000 |
| Transformer | projection_planting_n=140 | karloff_n=140 | 0.290 ± 0.313 | 0.971 ± 0.001 |
| Transformer | projection_planting_n=140 | fs_n=140 | 0.220 ± 0.240 | 0.984 ± 0.003 |
| Transformer + GAT | projection_planting_n=140 | random_dense_n=140 | 0.223 ± 0.260 | 0.992 ± 0.001 |
| Transformer + GAT | projection_planting_n=140 | karloff_n=140 | 0.449 ± 0.215 | 0.974 ± 0.003 |
| Transformer + GAT | projection_planting_n=140 | fs_n=140 | 0.318 ± 0.128 | 0.983 ± 0.001 |
| LSTM | projection_planting_n=20 | random_dense_n=20 | 0.902 | 0.980 |
| LSTM | projection_planting_n=20 | karloff_n=20 | 0.889 | 0.978 |
| LSTM | projection_planting_n=20 | fs_n=20 | 0.761 | 0.933 |
| GNN | random_dense_n=140 | projection_planting_n=140 | 0.872 ± 0.001 | 0.934 ± 0.000 |
| GNN | random_dense_n=140 | karloff_n=140 | 0.959 ± 0.004 | 0.991 ± 0.001 |
| GNN | random_dense_n=140 | fs_n=140 | 0.983 ± 0.004 | 0.987 ± 0.002 |
| GNN | random_dense_n=140 | random_dense_n=20 | 0.991 ± 0.001 | 0.998 ± 0.000 |
| GNN | random_dense_n=140 | random_dense_n=70 | 0.996 ± 0.000 | 0.997 ± 0.000 |
| LSTM | random_dense_n=140 | projection_planting_n=140 | 0.365 ± 0.027 | 0.933 ± 0.000 |
| LSTM | random_dense_n=140 | karloff_n=140 | 0.566 ± 0.024 | 0.972 ± 0.003 |
| LSTM | random_dense_n=140 | fs_n=140 | 0.454 ± 0.012 | 0.981 ± 0.002 |
| Transformer | random_dense_n=140 | projection_planting_n=140 | 0.322 ± 0.036 | 0.933 ± 0.001 |
| Transformer | random_dense_n=140 | karloff_n=140 | 0.655 ± 0.043 | 0.976 ± 0.001 |
| Transformer | random_dense_n=140 | fs_n=140 | 0.600 ± 0.038 | 0.983 ± 0.000 |
| Transformer + GAT | random_dense_n=140 | projection_planting_n=140 | 0.323 ± 0.064 | 0.934 ± 0.000 |
| Transformer + GAT | random_dense_n=140 | karloff_n=140 | 0.722 ± 0.054 | 0.977 ± 0.002 |
| Transformer + GAT | random_dense_n=140 | fs_n=140 | 0.719 ± 0.086 | 0.984 ± 0.001 |
