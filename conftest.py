import os
import sys

# Make `bootstrap/` importable from tests/ regardless of how pytest is
# invoked (uv run pytest vs. python -m pytest have different sys.path
# defaults). src/litbench is already importable via the editable install
# from `uv sync`.
sys.path.insert(0, os.path.dirname(__file__))
