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
	uv run python $(ROOT_DIR)/data/gen_maxcut_data.py --nbr_nodes $(nbr_nodes) --graph_type $(graph_type) --data_type $(data_type) --nbr_graphs $(nbr_graphs)

.PHONY: train
train:
	uv run python $(ROOT_DIR)/neural_network/train_network.py --nbr_nodes $(nbr_nodes) --model $(model) --graph_encoding $(graph_encoding) --learning_rate $(learning_rate) --epochs $(epochs)

# Evaluates the latest saved run with this model and number of nodes
.PHONY: evaluate
evaluate:
	uv run python $(ROOT_DIR)/neural_network/evaluate_model.py --nbr_nodes $(nbr_nodes) --model $(model) --split $(split) --compile_model $(compile_model)

.PHONY: test
test:
	uv run pytest
