# Running the demo — every command, in order

Reproduces every number in `litbench-demo-deck.md`. Nothing here is
pseudocode; each block is copy-pasteable.

**Three of these steps spend real resources.** They are marked 💰 (GPU
allocation) or 🌐 (LLM tokens). Everything else is free.

---

## 0. Environment — every session, before anything else

```bash
export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=/scratch/project_462001520/litbench/dev-venv
export UV_CACHE_DIR=/scratch/project_462001520/litbench/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/project_462001520/litbench/uv-python
cd /users/harshise/benchmarking-agent/GenQ
```

Without those four exports nothing works — the virtualenv lives on `/scratch`,
not in the repo.

**Check everything is healthy:**

```bash
make doctor
```

Every failure prints the exact command that fixes it. Expect
`all checks passed`.

---

## 1. Slides 6–7 — read a PDF, get a spec  🌐

```bash
uv run litbench extract papers/ekuma2012-srtio3.pdf --out specs/proposed-ekuma2012.yaml
```

~7 minutes, ~15k tokens. Prints the field table live, writes the YAML.

**Needs:** `AITTA_API_KEY` in an untracked `.env`, and the extract extra
installed once:

```bash
uv sync --extra resolve --extra dev --extra extract
```

**Options worth knowing:**

```bash
# a different model — see the registry in src/litbench/agents/llm.py
uv run litbench extract papers/x.pdf --out specs/x.yaml --model gemma-4-31b

# send the whole paper instead of the two detected windows (slower, sometimes better)
uv run litbench extract papers/x.pdf --out specs/x.yaml --whole-paper

# scope it to a section a human points at (PLAN §6.1)
uv run litbench extract papers/x.pdf --out specs/x.yaml --target "Table 2"
```

**To do it on a new paper**, drop the PDF in `papers/` first:

```bash
curl -sL -o papers/my-paper.pdf https://arxiv.org/pdf/XXXX.XXXXX
uv run litbench extract papers/my-paper.pdf --out specs/my-paper.yaml
```

---

## 2. The human gate

```bash
uv run litbench review specs/proposed-ekuma2012.yaml
```

Shows only the fields needing attention, runs the physics validators, and
prints the four-way outcome. Free, no network.

**To record an approval** (writes `reviewed_by` / `reviewed_at` / code SHA
into the spec):

```bash
uv run litbench review specs/proposed-ekuma2012.yaml --approve
uv run litbench review specs/proposed-ekuma2012.yaml --approve --reviewed-by "your name"
```

---

## 3. Slide 8 — the refusal

```bash
uv run litbench compile specs/ekuma2012-srtio3.yaml \
    --site site/lumi.yaml --potential mace-mp-0 \
    --out runs/demo-refusal --allow-network
```

Prints the refusal and exits **5**. Free — it refuses before doing any work.

```
refusing to compile: ekuma2012-srtio3 x mace-mp-0 is functional_out_of_distribution.
  the paper used PW91 and the potential was trained on PBE+PBE+U.
```

**The other refusal, from the structure resolver** (databases disagree —
silicon in spacegroup 227 is both diamond *and* a 34-atom clathrate):

```bash
uv run litbench resolve specs/ekuma2012-srtio3.yaml --out /tmp/x.cif --allow-network
```

---

## 4. Slides 9–10 — the silicon result  💰

The scorable paper. One command, ~2 minutes wall, ~1 GPU-minute.

```bash
make bench-quick SPEC=specs/bosoni2024-si-diamond.yaml
```

Asks you to confirm first (it prices the run before asking), then compiles,
submits one batched job, waits, collects, and writes `report/quick.md`.

**Non-interactive**, and writing to the deck's report path:

```bash
uv run litbench bench-quick --site site/lumi.yaml --yes \
    --spec specs/bosoni2024-si-diamond.yaml \
    --out runs/m05-volsym --report-dir report/m05-volsym \
    --allocation-gpu-hours 5000
```

**Read the numbers:**

```bash
cat report/m05-volsym/quick.md
```

Slide 9's table is under `## Against the paper`; Slide 10's error bars are
under `## Protocol-induced spread`.

---

## 5. Slide 11 — the number we threw away  💰

Same paper as Slide 8, but overriding the refusal on purpose.

```bash
# compile, forcing past the functional mismatch
uv run litbench compile specs/ekuma2012-srtio3.yaml \
    --site site/lumi.yaml --potential mace-mp-0 \
    --out runs/m05-ordinary --allow-network --allow-functional-mismatch

# submit (writes scripts only, without --execute)
uv run litbench submit runs/m05-ordinary --site site/lumi.yaml --execute

# wait for it
watch -n 10 squeue -u $USER      # or: make status

# collect and score
uv run litbench collect runs/m05-ordinary --site site/lumi.yaml
```

Then regenerate the report with the paper's reference values attached:

```bash
uv run python - <<'EOF'
import yaml
from pathlib import Path
from litbench.schema.spec import BenchmarkSpec
from litbench.execute.manifest import Manifest
from litbench.execute.collect import collect_results
from litbench.score.quick import write_report, references_from_spec
from litbench.site_config import SiteConfig

site = SiteConfig.load("site/lumi.yaml")
manifest = Manifest.load(Path("runs/m05-ordinary/manifest.json"))
rows = collect_results(manifest, Path(site.project_root) / "results")
spec = BenchmarkSpec.model_validate(yaml.safe_load(open("specs/ekuma2012-srtio3.yaml")))
print(write_report(
    rows, Path("report/m05-ordinary"),
    allocation_gpu_hours=5000,
    references=references_from_spec(spec),
    reference_note="Reference values are the stated observables of specs/ekuma2012-srtio3.yaml.",
))
EOF
```

---

## 6. Slide 12 — the scorecard

The reading agent scored against the hand annotation:

```bash
uv run python -m litbench.agents.text_extractor.eval \
    --gold  specs/ekuma2012-srtio3.yaml \
    --agent specs/proposed-ekuma2012.yaml \
    --json-out NOTES/data/agent1-eval.json
```

Prints the per-field verdicts and:

```
precision_on_stated 1.00 | recall_on_stated 0.86 | fabricated 0
```

---

## 7. The tests, if anyone asks "is this real"

```bash
make test          # 247 tests, offline, no cluster needed
make test-compute  # 209 more, inside the container, CPU only, no allocation
make test-network  # 3, against the live materials databases
```

---

# The whole thing, as one script

Free steps only — no GPU, no LLM. Good for a dry run.

```bash
#!/usr/bin/env bash
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=/scratch/project_462001520/litbench/dev-venv
export UV_CACHE_DIR=/scratch/project_462001520/litbench/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/project_462001520/litbench/uv-python
cd /users/harshise/benchmarking-agent/GenQ

echo "=== health ==="
uv run litbench doctor --site site/lumi.yaml

echo "=== the spec a machine produced ==="
uv run litbench review specs/proposed-ekuma2012.yaml

echo "=== the refusal (expect exit 5) ==="
uv run litbench compile specs/ekuma2012-srtio3.yaml --site site/lumi.yaml \
    --potential mace-mp-0 --out runs/demo-refusal --allow-network || true

echo "=== the scorecard ==="
uv run python -m litbench.agents.text_extractor.eval \
    --gold specs/ekuma2012-srtio3.yaml --agent specs/proposed-ekuma2012.yaml

echo "=== results already on disk ==="
sed -n '/## Against the paper/,/^###/p' report/m05-volsym/quick.md
sed -n '/## Against the paper/,/^###/p' report/m05-ordinary/quick.md
```

Saved as `slides/demo.sh` — run it with `bash slides/demo.sh`.
**Verified: it runs clean end to end.**

---

# If you are demoing live

- **Do not run step 1 on stage.** Seven minutes of silence. Run it beforehand
  and show the output, or run it and cut away.
- **Step 3 is the best live command** — instant, free, and the refusal is the
  story.
- **Step 4 takes ~2 minutes** including the queue, which is watchable if you
  narrate the sweep grid while it runs.
- **Have `report/m05-volsym/quick.md` open in a tab** as a fallback. The
  numbers are already there; nothing needs to run for Slides 9–11.
- **Queue time has never been the problem** — every job in this project has
  started within ~2 minutes — but it is a shared machine, so have the fallback.
