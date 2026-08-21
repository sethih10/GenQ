#!/bin/bash
# PLAN.md S5.7 / S7 M0-A: `make site-lumi`. Builds the ROCm compute image by
# layering env/litbench-rocm.txt into the venv of a LUMI AI Factory
# ROCm/PyTorch base image.
#
# Only makes sense on a LUMI login node (uan*). The M0-A decision to use
# `singularity build` + PRoot rather than cotainr is recorded, with its
# reasoning, in NOTES/lumi-environment.md -- read that before changing this.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "${HERE}/.." && pwd)"

: "${LITBENCH_PROJECT_ROOT:?set LITBENCH_PROJECT_ROOT, e.g. /project/project_465XXXXXX/litbench}"
# Pin the exact timestamped LAIF tag -- "latest" is a symlink and is not
# reproducible (PLAN.md S5.7). The current pin is recorded in
# NOTES/lumi-environment.md; keep the two in sync.
: "${LITBENCH_LAIF_BASE_IMAGE:?set LITBENCH_LAIF_BASE_IMAGE, e.g. /appl/local/laifs/containers/<release>/lumi-multitorch-torch-<tag>.sif}"

REQ="${REPO}/env/litbench-rocm.txt"
[ -f "${REQ}" ] || { echo "missing ${REQ}" >&2; exit 1; }
[ -f "${LITBENCH_LAIF_BASE_IMAGE}" ] || { echo "base image not found: ${LITBENCH_LAIF_BASE_IMAGE}" >&2; exit 1; }

# PLAN.md S5.7: "The image is identified by the hash of its env file plus
# the base tag, and that identifier goes into every provenance record."
REQ_SHA="$(sha256sum "${REQ}" | cut -d' ' -f1)"
BASE_TAG="$(basename "${LITBENCH_LAIF_BASE_IMAGE}" .sif)"
IMAGE_IDENTIFIER="${BASE_TAG}+${REQ_SHA:0:16}"

mkdir -p "${LITBENCH_PROJECT_ROOT}"
OUT="${LITBENCH_PROJECT_ROOT}/litbench-rocm.sif"
RENDERED_DEF="${LITBENCH_PROJECT_ROOT}/litbench-rocm.def"

# PRoot's sandbox unpack of a ~12 GB base image must not land in /tmp, and
# must not land on /project either -- an unpacked sandbox is hundreds of
# thousands of files and /project's quota is 100k (PLAN.md S5.6). Scratch
# has the 2M-file quota; default there.
: "${LITBENCH_BUILD_TMPDIR:=/scratch/$(id -gn)/litbench-build}"
mkdir -p "${LITBENCH_BUILD_TMPDIR}/cache"
export SINGULARITY_TMPDIR="${LITBENCH_BUILD_TMPDIR}"
export SINGULARITY_CACHEDIR="${LITBENCH_BUILD_TMPDIR}/cache"
export TMPDIR="${LITBENCH_BUILD_TMPDIR}"

# Render the def. Kept as a file next to the .sif so the exact recipe that
# produced a given image is recoverable from the image's own directory.
sed -e "s|{{ LITBENCH_LAIF_BASE_IMAGE }}|${LITBENCH_LAIF_BASE_IMAGE}|g" \
    -e "s|{{ LITBENCH_REQUIREMENTS }}|${REQ}|g" \
    -e "s|{{ LITBENCH_REQUIREMENTS_SHA256 }}|${REQ_SHA}|g" \
    -e "s|{{ LITBENCH_IMAGE_IDENTIFIER }}|${IMAGE_IDENTIFIER}|g" \
    "${HERE}/litbench-rocm.def" > "${RENDERED_DEF}"

echo "base image      : ${LITBENCH_LAIF_BASE_IMAGE}"
echo "requirements    : ${REQ} (sha256 ${REQ_SHA})"
echo "image identifier: ${IMAGE_IDENTIFIER}"
echo "build tmpdir    : ${LITBENCH_BUILD_TMPDIR}"
echo

module load CrayEnv PRoot

# Build beside the live image and swap atomically. `singularity build` refuses
# to overwrite an existing target, and forcing it would mean a failed rebuild
# destroys the image every already-submitted job is about to `exec` -- on a
# machine where a queued array can start hours after you typed the command.
STAGING="${OUT}.new"
rm -f "${STAGING}"
singularity build --fix-perms "${STAGING}" "${RENDERED_DEF}"
mv -f "${STAGING}" "${OUT}"

# The lock file is the reproducibility artefact: the full transitive closure
# actually installed, not just the top-level pins a human edits.
singularity exec "${OUT}" cat /opt/litbench-rocm.lock.txt > "${REPO}/env/litbench-rocm.lock.txt"

echo
echo "built ${OUT}"
echo "image identifier: ${IMAGE_IDENTIFIER}"
echo "lock written to : ${REPO}/env/litbench-rocm.lock.txt"
echo "record the identifier in NOTES/lumi-environment.md and site/lumi.yaml"
echo "  (image_identifier:) before using this image for a reportable run."
