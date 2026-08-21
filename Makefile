.PHONY: dev-install test test-compute test-network lint site-lumi fetch-weights \
        check-site smoke-lumi bench-quick status doctor clean

SITE ?= site/lumi.yaml
# Read straight out of the site YAML so there is exactly one place these
# live (PLAN.md S5.6: "Nothing cluster-specific goes in src/" -- or in here).
SITE_GET = uv run python -c "import functools;from litbench.site_config import SiteConfig;print(functools.reduce(getattr,'$(1)'.split('.'),SiteConfig.load('$(SITE)')))"

# Control plane, any machine (PLAN.md S5.7).
dev-install:
	uv sync --extra resolve --extra dev

test:
	uv run pytest -q

# The OPTIMADE resolver against the real databases. Kept out of `make test`
# on purpose: a provider being down is not a litbench regression, and a suite
# that goes red for someone else's outage stops being read. Control plane
# only -- it needs the network (S5.1).
test-network:
	uv run pytest -q -m network

lint:
	uv run python -m py_compile $$(find src tests bootstrap -name '*.py')

# --- LUMI only below (S7 M0-A/B/C) ---

# M0-A. Needs LITBENCH_PROJECT_ROOT and LITBENCH_LAIF_BASE_IMAGE; see
# NOTES/lumi-environment.md for the pinned base image tag.
site-lumi:
	bash bootstrap/lumi.sh

# M0-B, first half. Login node only -- this is the step that has the network.
fetch-weights:
	uv run python -m litbench.potentials.fetch \
	    --model-cache "$$($(call SITE_GET,model_cache))"

# M0-B, second half: the S5.8 CPU-vs-GCD gate. Needs a GCD, so it runs
# through the container inside a dev-g allocation rather than on the login
# node. `--update-registry` writes the pass/fail back into rocm_status, which
# is what compile/to_ase.py then refuses to run without.
check-site:
	srun --account="$$($(call SITE_GET,account))" \
	     --partition="$$($(call SITE_GET,partitions.debug))" \
	     --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=7 --time=00:20:00 \
	     singularity exec \
	       --bind "$$($(call SITE_GET,project_root))":"$$($(call SITE_GET,project_root))" \
	       --bind "$$(pwd)":"$$(pwd)" \
	       "$$($(call SITE_GET,container_path))" \
	       env PYTHONPATH="$$(pwd)/src:$$(pwd)" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	       /opt/venv/bin/python bootstrap/check_site.py \
	         --registry "$$($(call SITE_GET,model_cache))/registry.json" \
	         --update-registry \
	         --json-out NOTES/data/check-site.json

# M0-C: the HPC spine. Emits and submits the 4-task offline self-test array
# plus its afterok collect job (PLAN.md S7 M0-C steps 1-2).
smoke-lumi:
	uv run litbench smoke --site $(SITE) --submit

# The pilot demo: one command, a few minutes, real numbers. Human confirms the
# selection first (PLAN.md S6), then one batched dev-g task runs the whole
# sweep grid (S5.2) and the report carries the measured protocol spread (S4.4)
# and a corpus-scale GCD-hour estimate (S9).
ALLOCATION_GPU_HOURS ?= 5000
SPEC ?= specs/example-si-diamond.yaml
# PICK_YES=--yes for non-interactive use; the default keeps the human gate.
PICK_YES ?=
bench-quick:
	uv run litbench pick --site $(SITE) $(PICK_YES)
	uv run litbench bench-quick --site $(SITE) --yes --spec $(SPEC) \
	    --allocation-gpu-hours $(ALLOCATION_GPU_HOURS)

# What is queued right now.
status:
	@squeue -u $$USER

# The things that actually break on a fresh LUMI account, each with its fix.
doctor:
	uv run litbench doctor --site $(SITE)

# Compute-plane tests: matcalc/MACE live only in the image, so the tests that
# exercise them run there. CPU only, no allocation -- this is a login-node run.
test-compute:
	$$(uv run python -c "import functools;from litbench.site_config import SiteConfig;print(functools.reduce(getattr,'container_runtime'.split('.'),SiteConfig.load('$(SITE)')))") \
	    exec --bind "$$(readlink -f .)":"$$(readlink -f .)" \
	    --bind "$$($(call SITE_GET,project_root))":"$$($(call SITE_GET,project_root))" \
	    "$$($(call SITE_GET,container_path))" \
	    env PYTHONPATH="$$(readlink -f .)/src:$$(readlink -f .)" \
	        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	    "$$($(call SITE_GET,container_python))" -m pytest -q -p no:cacheprovider tests/

clean:
	rm -rf .venv .pytest_cache **/__pycache__
