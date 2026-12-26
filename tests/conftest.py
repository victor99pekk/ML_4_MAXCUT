import os

# Tests run on the CPU, also in the scripts they start. Tiny graphs are slow on a GPU.
os.environ["MAXCUT_DEVICE"] = "cpu"
