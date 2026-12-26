# Get the directory where this Makefile lives
ROOT_DIR := $(CURDIR)

# Defaults, override like: make train model=lstm nbr_nodes=20
data_type ?= debug
graph_type ?= projection_planting
nbr_nodes ?= 10
nbr_graphs ?= 1000
model ?= transformer
graph_encoding ?= False
learning_rate ?= 0.001
seed ?= 0
workers ?= 1
epochs ?= 1000
split ?= test
compile_model ?= False

# Default target (so 'make' runs this)
.PHONY: all
all: gen_data

# Install the locked environment into .venv
.PHONY: setup
setup:
	uv sync

# Generate data
.PHONY: gen_data
gen_data:
# make gen_data data_type=debug nbr_nodes=21
# make gen_data graph_type=fs nbr_nodes=40 args="--exact_seconds 20"
	uv run python $(ROOT_DIR)/data/gen_maxcut_data.py --nbr_nodes $(nbr_nodes) --graph_type $(graph_type) --data_type $(data_type) --nbr_graphs $(nbr_graphs) --seed $(seed) --workers $(workers) $(args)

# make train model=transformer graph_encoding=True nbr_nodes=70
# make train model=gnn nbr_nodes=140
.PHONY: train
train:
	uv run python $(ROOT_DIR)/neural_network/train_network.py --nbr_nodes $(nbr_nodes) --graph_type $(graph_type) --model $(model) --graph_encoding $(graph_encoding) --learning_rate $(learning_rate) --epochs $(epochs) --seed $(seed) $(args)

# Evaluates the latest saved run with this model and number of nodes.
# Test it on another family with args="--graph_type karloff"
# gnn: other sizes and several tries with args="--test_nodes 140 --tries 100"
.PHONY: evaluate
evaluate:
	uv run python $(ROOT_DIR)/neural_network/evaluate_model.py --nbr_nodes $(nbr_nodes) --model $(model) --split $(split) --compile_model $(compile_model) $(args)

# Scores random, one-row, 1-flip, tabu and Goemans-Williamson on a generated dataset.
# make baselines graph_type=karloff nbr_nodes=70 workers=4 args="--nbr_graphs 100"
.PHONY: baselines
baselines:
	uv run python $(ROOT_DIR)/data/baselines.py --nbr_nodes $(nbr_nodes) --graph_type $(graph_type) --split $(split) --seed $(seed) --workers $(workers) $(args)

# Trains every model on both families at n = 20 and n = 140 with 3 seeds. Run it again to continue
# after an interruption. A part of the grid: make experiments args="--sizes 20 --seeds 0"
.PHONY: experiments
experiments:
	uv run python -u $(ROOT_DIR)/neural_network/run_experiments.py --workers $(workers) $(args)

# Writes results/summary.md and results/summary.png
.PHONY: summary
summary:
	uv run python $(ROOT_DIR)/neural_network/summarize.py $(args)

.PHONY: test
test:
	uv run pytest
