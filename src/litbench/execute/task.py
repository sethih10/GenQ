"""One array task: load the manifest, run *this* task, stamp provenance.

This is what `execute/jobgen.py`'s generated sbatch scripts invoke, and it is
the only place in the codebase where an MLIP is actually evaluated. PLAN.md
S10 step 6's job body:

    python -m litbench.execute.task \\
      --manifest runs/<spec>/manifest.json \\
      --task-index $SLURM_ARRAY_TASK_ID \\
      --scratch $SLURM_SUBMIT_DIR/scratch

The four standing rules that shape this file, none of which is optional:

- **S5.1 -- the compute plane has no network.** The offline self-test runs
  before anything else and its report goes into provenance. Weights and
  structure come from local paths that `Task.require_runnable()` checks; a
  task that would have to fetch something fails here and is blamed on the
  control plane.
- **S5.4 -- assume every run is a partial run.** The output path is derived
  from the task's content hash, an already-complete task is a no-op, and
  results are written to scratch and only then copied to project storage.
- **S5.5 -- no number ships without provenance.** Git SHA, spec hash,
  potential name/version/weights checksum, container image identifier, the
  protocol params actually used, Slurm job ID, node, and wall time. All of
  it, every time, or the run is not reportable.
- **S8 -- never default silently.** A workflow that cannot run raises; it
  does not return a partial result that looks like a measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Any, Optional

from litbench.compile.to_ase import CalculatorConfig
from litbench.execute.manifest import Manifest, Task
from litbench.execute.offline import check_offline_discipline

RESULT_FILENAME = "result.json"
PROVENANCE_FILENAME = "provenance.json"


class OfflineDisciplineError(RuntimeError):
    """PLAN.md S5.1's rule, violated on the compute plane."""


def resolve_device(requested: str = "auto") -> str:
    """`auto` -> a GCD if torch sees one, else CPU.

    On ROCm, torch still spells the device `cuda` -- that is a PyTorch API
    detail, not a CUDA build. `bootstrap/check_site.py` pins the device
    explicitly for each leg of the S5.8 gate rather than using `auto`,
    because "which device did this leg run on" is the entire question there.
    """
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _git_sha(repo_root: Optional[Path] = None) -> Optional[str]:
    """Read the git SHA without invoking git -- the container has no git and
    the compute plane must not depend on one. Returns None rather than
    guessing; a None here is honest and visible in the record, whereas a
    fabricated SHA would quietly make a run untraceable (S5.5)."""
    root = Path(repo_root or Path(__file__).resolve().parents[3])
    head = root / ".git" / "HEAD"
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        ref_path = root / ".git" / ref[5:]
        if ref_path.exists():
            return ref_path.read_text().strip()
        packed = root / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref[5:]):
                    return line.split()[0]
        return None
    return ref


def _slurm_context() -> dict[str, Any]:
    return {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        "gpus": os.environ.get("SLURM_GPUS_ON_NODE") or os.environ.get("SLURM_GPUS_PER_NODE"),
    }


def _torch_context(device: str) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch": None}
    ctx: dict[str, Any] = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "device": device,
    }
    if device != "cpu" and torch.cuda.is_available():
        ctx["device_name"] = torch.cuda.get_device_name(0)
    return ctx


def enforce_offline(allow_reachable_network: bool = False) -> dict[str, Any]:
    """S5.1's self-test, run inside the job rather than only in a smoke test:
    "We are enforcing our own rule, so we have to test that it is enforced."
    """
    report = check_offline_discipline()
    if not report["env_discipline_ok"]:
        raise OfflineDisciplineError(
            f"offline discipline violated: {report} -- PLAN.md S5.1 requires the "
            "job script to unset the proxy variables and set HF_HUB_OFFLINE=1 / "
            "TRANSFORMERS_OFFLINE=1. Fix the job script, not this check."
        )
    if report["network_reachable"] and not allow_reachable_network:
        raise OfflineDisciplineError(
            f"the compute plane reached {report['probe']} -- PLAN.md S5.1 treats "
            "an available network on a compute node 'the way you would treat an "
            "unlocked door in a clean room'. Pass --allow-reachable-network to "
            "record this as the site's true state instead of failing."
        )
    return report


def _load_structure(path: Path):
    from pymatgen.core import Structure

    return Structure.from_file(str(path))


def run_task(
    task: Task,
    results_root: Path,
    device: str = "auto",
    image_identifier: Optional[str] = None,
    allow_reachable_network: bool = False,
    verify_checksum: bool = True,
) -> Path:
    """Run one task into `results_root/<task_id>/`. Returns that directory.

    Idempotent: if the provenance marker is already there, nothing runs.
    """
    from litbench.compile.runner import run_workflow
    from litbench.execute.calculator import build_calculator

    out_dir = task.output_dir(results_root)
    marker = out_dir / PROVENANCE_FILENAME
    if marker.exists():
        # PLAN.md S5.4: "A task whose output exists and validates is skipped."
        print(f"task {task.task_id}: already complete at {out_dir}, skipping")
        return out_dir

    task.require_runnable()
    offline_report = enforce_offline(allow_reachable_network=allow_reachable_network)

    resolved_device = resolve_device(device)
    config = CalculatorConfig(
        potential_name=task.potential_name,
        potential_version=task.potential_version,
        weights_path=task.weights_path,  # type: ignore[arg-type]
        weights_sha256=task.weights_sha256,  # type: ignore[arg-type]
        device=resolved_device,
        default_dtype=str(task.protocol_params.get("default_dtype", "float64")),
    )

    structure = _load_structure(Path(task.structure_path))
    calculator = build_calculator(config, verify_checksum=verify_checksum)

    # PLAN.md S5.2: one array task = one GCD = a *batch* of sweep points. The
    # calculator is built once and reused across the batch, which is most of
    # why batching is worth it -- loading MACE costs more than evaluating a
    # 2-atom cell does.
    points = task.points()
    started = time.time()
    point_results = []
    for index, params in enumerate(points):
        point_started = time.time()
        result = run_workflow(
            structure,
            calculator,
            workflow=task.workflow,  # type: ignore[arg-type]
            params=params,
        )
        point_results.append(
            {
                "point_index": index,
                "protocol_params": params,
                "protocol_params_used": result.params_used,
                "observables": {
                    name: obs.model_dump() for name, obs in result.observables.items()
                },
                "diagnostics": result.diagnostics,
                "wall_seconds": time.time() - point_started,
            }
        )
        print(
            f"  point {index + 1}/{len(points)}: "
            f"{point_results[-1]['wall_seconds']:.1f}s",
            flush=True,
        )
    wall_seconds = time.time() - started

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RESULT_FILENAME).write_text(
        json.dumps(
            {
                "task_id": task.task_id,
                "spec_id": task.spec_id,
                "potential_name": task.potential_name,
                "workflow": task.workflow,
                "n_points": len(points),
                "points": point_results,
            },
            indent=2,
            default=str,
        )
    )

    # PLAN.md S5.5, in full. Written *last*, because execute/manifest.py's
    # `incomplete()` and this function's own skip check both treat the
    # presence of provenance.json as "this task is done" -- so it must not
    # exist until the result beside it does.
    provenance = {
        "code_git_sha": task.code_git_sha or _git_sha(),
        "spec_id": task.spec_id,
        "task_id": task.task_id,
        "content_hash_inputs": {
            "spec_id": task.spec_id,
            "protocol_params": task.protocol_params_grid or task.protocol_params,
            "potential_version": task.potential_version,
            "code_git_sha": task.code_git_sha,
        },
        "potential": {
            "name": task.potential_name,
            "version": task.potential_version,
            "weights_path": task.weights_path,
            "weights_sha256": task.weights_sha256,
            "cueq_enabled": config.cueq_enabled,
            "default_dtype": config.default_dtype,
        },
        "container_image_identifier": image_identifier
        or os.environ.get("LITBENCH_IMAGE_IDENTIFIER"),
        # Per point, because a batched task ran a different param set for each
        # one and S5.5 wants the params *actually* used -- a single dict here
        # would be a summary that is wrong for every point but the first.
        "protocol_params_used": [p["protocol_params_used"] for p in point_results],
        "structure_path": task.structure_path,
        "slurm": _slurm_context(),
        "runtime": {
            "wall_seconds": wall_seconds,
            "n_points": len(points),
            "wall_seconds_per_point": wall_seconds / len(points),
            "python": platform.python_version(),
            **_torch_context(resolved_device),
        },
        "offline_self_test": offline_report,
    }
    (out_dir / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2, default=str))
    print(
        f"task {task.task_id}: {task.workflow} x{len(points)} point(s) in "
        f"{wall_seconds:.1f}s ({wall_seconds / len(points):.1f}s/point) -> {out_dir}"
    )
    return out_dir


def copy_to_project(scratch_dir: Path, project_results_root: Path) -> Path:
    """PLAN.md S5.4: "Write outputs to scratch, then copy validated results to
    project storage. Never let scratch purging be the thing that loses a week
    of compute." Validated here means "has both a result and a provenance
    record" -- a half-written task is left on scratch where it belongs."""
    if not (scratch_dir / PROVENANCE_FILENAME).exists():
        raise FileNotFoundError(
            f"refusing to copy {scratch_dir} to project storage: no "
            f"{PROVENANCE_FILENAME} (PLAN.md S5.5 -- unprovenanced output is "
            "not a result)"
        )
    if not (scratch_dir / RESULT_FILENAME).exists():
        raise FileNotFoundError(f"refusing to copy {scratch_dir}: no {RESULT_FILENAME}")
    destination = Path(project_results_root) / scratch_dir.name
    destination.mkdir(parents=True, exist_ok=True)
    # provenance.json LAST, for the same reason run_task writes it last: both
    # `Manifest.incomplete` and run_task's own skip check treat its presence
    # as "this task is done". Copying in `iterdir()` order could put the
    # marker down first, and a kill between the two copies would leave a
    # directory that reads as complete but has no result in it -- which
    # `collect_results` would then turn into a row with no observables.
    files = [p for p in scratch_dir.iterdir() if p.is_file()]
    for item in sorted(files, key=lambda p: p.name == PROVENANCE_FILENAME):
        shutil.copy2(item, destination / item.name)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run one litbench array task")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--task-index",
        type=int,
        default=None,
        help="defaults to $SLURM_ARRAY_TASK_ID",
    )
    parser.add_argument(
        "--potential",
        default=None,
        help="select within this potential's tasks -- MUST match the --array range "
        "jobgen emitted, which is per-potential (see Manifest.tasks_for)",
    )
    parser.add_argument(
        "--scratch",
        required=True,
        type=Path,
        help="scratch root; results land in <scratch>/results/<task_id>/",
    )
    parser.add_argument(
        "--project-results",
        type=Path,
        default=None,
        help="if given, validated results are copied here after the run (PLAN.md S5.4)",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--allow-reachable-network",
        action="store_true",
        help="record, rather than fail on, a compute plane that can reach the network",
    )
    parser.add_argument(
        "--no-verify-checksum",
        action="store_true",
        help="skip the weights checksum check (debugging only -- a run made with "
        "this flag is not reportable, PLAN.md S5.5)",
    )
    args = parser.parse_args(argv)

    task_index = args.task_index
    if task_index is None:
        env_index = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env_index is None:
            parser.error("--task-index not given and $SLURM_ARRAY_TASK_ID is not set")
        task_index = int(env_index)

    manifest = Manifest.load(args.manifest)
    # Index into the SAME list jobgen sized the array from. Passing
    # --potential is what makes the index unambiguous when one manifest holds
    # several potentials; without it we would index the whole manifest while
    # the array range covered only one potential's slice of it.
    candidates = manifest.tasks_for(args.potential)
    if not 0 <= task_index < len(candidates):
        scope = f"potential '{args.potential}'" if args.potential else "the manifest"
        print(
            f"task index {task_index} out of range: {scope} has {len(candidates)} "
            f"task(s) in {args.manifest}. The --array range and the manifest have "
            "drifted apart -- regenerate the script rather than editing the range.",
            file=sys.stderr,
        )
        return 2
    task = candidates[task_index]

    out_dir = run_task(
        task,
        results_root=Path(args.scratch) / "results",
        device=args.device,
        image_identifier=manifest.image_identifier,
        allow_reachable_network=args.allow_reachable_network,
        verify_checksum=not args.no_verify_checksum,
    )
    if args.project_results is not None:
        copied = copy_to_project(out_dir, args.project_results)
        print(f"copied validated result to {copied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
