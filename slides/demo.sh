#!/usr/bin/env bash
# The free half of the litbench demo: no GPU allocation, no LLM tokens.
# Everything here reads artefacts already on disk or refuses before working.
set -euo pipefail

export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=/scratch/project_462001520/litbench/dev-venv
export UV_CACHE_DIR=/scratch/project_462001520/litbench/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/project_462001520/litbench/uv-python
cd "$(dirname "$0")/.."

rule() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

rule "health check"
uv run litbench doctor --site site/lumi.yaml

rule "SLIDE 7 — the spec a machine produced from a PDF"
uv run litbench review specs/proposed-ekuma2012.yaml

rule "SLIDE 8 — the refusal (expect exit 5)"
uv run litbench compile specs/ekuma2012-srtio3.yaml --site site/lumi.yaml \
    --potential mace-mp-0 --out runs/demo-refusal --allow-network || true

rule "SLIDE 12 — how well the machine read the paper"
uv run python -m litbench.agents.text_extractor.eval \
    --gold specs/ekuma2012-srtio3.yaml \
    --agent specs/proposed-ekuma2012.yaml

rule "SLIDE 9 — silicon: what MACE predicted"
sed -n '/## Against the paper/,/^###/p' report/m05-volsym/quick.md

rule "SLIDE 11 — SrTiO3: the number we throw away"
sed -n '/## Against the paper/,/^###/p' report/m05-ordinary/quick.md
