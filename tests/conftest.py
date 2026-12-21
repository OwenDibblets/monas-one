import os

# Hubs made by tests start with an empty memory store; the seed tests switch the starter set on themselves.
os.environ.setdefault("MONAS_SEED", "0")
