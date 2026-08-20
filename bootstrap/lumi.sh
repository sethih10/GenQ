#!/bin/bash
# PLAN.md S5.7/S7 M0-A: `make site-lumi`. Builds the ROCm compute image by
# layering env/litbench-rocm.yml onto a LUMI AI Factory ROCm/PyTorch base
# image. NOT runnable from Triton -- this only makes sense on a LUMI login
# node, run manually until M0-A has actually happened once and the exact
# LAIF base image tag is known and recorded.
set -euo pipefail

: "${LITBENCH_PROJECT_ROOT:?set LITBENCH_PROJECT_ROOT, e.g. /project/project_465XXXXXX/litbench}"
# TODO(M0-A): pin the exact timestamped LAIF base image tag once chosen and
# record it in NOTES/lumi-environment.md -- "latest" is not reproducible.
: "${LITBENCH_LAIF_BASE_IMAGE:?set LITBENCH_LAIF_BASE_IMAGE, e.g. /appl/local/laifs/containers/lumi-multitorch-torch-<tag>.sif}"

module load CrayEnv cotainr

OUT="${LITBENCH_PROJECT_ROOT}/litbench-rocm.sif"

cotainr build "${OUT}" \
    --system=lumi-g \
    --base-image="${LITBENCH_LAIF_BASE_IMAGE}" \
    --conda-env="$(dirname "$0")/../env/litbench-rocm.yml"

# PLAN.md S5.7: the image identifier is env-file hash + base tag, and it
# goes into every provenance record. Compute and print it so it can be
# copied into NOTES/lumi-environment.md and the potentials registry.
ENV_HASH=$(sha256sum "$(dirname "$0")/../env/litbench-rocm.yml" | cut -d' ' -f1 | head -c 16)
echo "built ${OUT}"
echo "image identifier: ${LITBENCH_LAIF_BASE_IMAGE##*/}+${ENV_HASH}"
echo "record this identifier in NOTES/lumi-environment.md before using it for a reportable run"
