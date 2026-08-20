.PHONY: dev-install test lint site-lumi fetch-weights check-site clean

# Control plane, any machine (PLAN.md S5.7).
dev-install:
	uv sync --extra resolve --extra dev

test:
	uv run pytest -q

lint:
	uv run python -m py_compile $$(find src tests -name '*.py')

# --- LUMI only below; not runnable from this Triton session (S7 M0-A/B/C) ---

site-lumi:
	bash bootstrap/lumi.sh

fetch-weights:
	uv run python -m litbench.potentials.fetch

check-site:
	uv run python bootstrap/check_site.py

clean:
	rm -rf .venv .pytest_cache **/__pycache__
