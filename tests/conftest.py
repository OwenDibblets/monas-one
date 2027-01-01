import json
import os
from pathlib import Path

import pytest

# Hubs made by tests start with an empty memory store; the seed tests switch the starter set on themselves.
os.environ.setdefault("MONAS_SEED", "0")


@pytest.fixture(autouse=True)
def _fake_starter_memory(monkeypatch):
    """The shipped starter set is empty; tests load a made-up one instead."""
    from monas import memstore
    rows = json.loads((Path(__file__).parent / "fake_seed.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(memstore.MemoryStore, "_seed_rows", lambda self: rows)
