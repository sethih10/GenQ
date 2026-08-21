"""PLAN.md S5.3: the collect step run after 'sbatch --array ... ->
--dependency=afterok'. Reads each task's provenance.json + result JSON and
flattens them into a results table -- CSV + list-of-dicts, no pandas
dependency (the control plane stays light, PLAN.md S5.1)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from litbench.execute.manifest import Manifest


def collect_results(manifest: Manifest, results_root: Path | str) -> list[dict[str, Any]]:
    """One row per *sweep point*, not per task.

    A task is a batch of sweep points (PLAN.md S5.2), and the sweep spread
    across those points is the whole reason the batch exists -- it is S4.4's
    protocol bound, which S4.6 needs before any deviation can be called
    `informative`. Collapsing a batch to one row would throw exactly that
    away, so the batch is unpacked here and the task id carried on each row.
    """
    rows: list[dict[str, Any]] = []
    for task in manifest.tasks:
        out_dir = task.output_dir(results_root)
        provenance_path = out_dir / "provenance.json"
        if not provenance_path.exists():
            # PLAN.md S5.4: an incomplete task is simply absent here, not an
            # error -- state.py is where "incomplete" gets diagnosed.
            continue
        provenance = json.loads(provenance_path.read_text())
        result_files = sorted(p for p in out_dir.glob("*.json") if p.name != "provenance.json")
        result = json.loads(result_files[0].read_text()) if result_files else {}

        base = {
            "task_id": task.task_id,
            "spec_id": task.spec_id,
            "potential_name": task.potential_name,
            "workflow": result.get("workflow") or task.workflow,
        }
        points = result.get("points")
        if not points:
            # A task written before batching, or one with no result file at
            # all. Keep the row so the count stays honest rather than silently
            # dropping a task that has provenance.
            rows.append({**base, "provenance": provenance})
            continue
        for point in points:
            observables = {
                name: obs.get("value") for name, obs in (point.get("observables") or {}).items()
            }
            units = {
                f"{name}_unit": obs.get("unit")
                for name, obs in (point.get("observables") or {}).items()
            }
            rows.append(
                {
                    **base,
                    "point_index": point.get("point_index"),
                    **observables,
                    **units,
                    "protocol_params": point.get("protocol_params_used"),
                    "wall_seconds": point.get("wall_seconds"),
                    "provenance": provenance,
                }
            )
    return rows


def observable_spread(rows: list[dict[str, Any]], observable: str) -> dict[str, Any]:
    """PLAN.md S4.4's protocol-induced spread, measured over a task's batch.

    > "If the protocol-induced spread is larger than our deviation from the
    > paper, the comparison is **uninformative** and must be reported as such
    > -- not as a model score."

    Returns min/max/mean/range and the range as a percentage of the mean, per
    (spec_id, potential_name). No tolerance judgement here -- score/ owns
    that; this only measures.
    """
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        value = row.get(observable)
        if value is None:
            continue
        grouped.setdefault((row["spec_id"], row["potential_name"]), []).append(float(value))

    out: dict[str, Any] = {}
    for (spec_id, potential), values in grouped.items():
        lo, hi = min(values), max(values)
        mean = sum(values) / len(values)
        out[f"{spec_id}|{potential}"] = {
            "observable": observable,
            "n_points": len(values),
            "min": lo,
            "max": hi,
            "mean": mean,
            "range": hi - lo,
            "range_pct_of_mean": (hi - lo) / abs(mean) * 100.0 if mean else None,
        }
    return out


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, prefix=f"{key}."))
        else:
            flat[key] = v
    return flat


def write_results_csv(rows: list[dict[str, Any]], path: Path | str) -> None:
    if not rows:
        Path(path).write_text("")
        return
    flat_rows = [_flatten(r) for r in rows]
    fieldnames = sorted({k for r in flat_rows for k in r})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def main(argv: list[str] | None = None) -> int:
    """The `afterok` collect job's entry point (PLAN.md S5.3)."""
    import argparse

    parser = argparse.ArgumentParser(description="collect litbench array outputs")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path, help="results root")
    parser.add_argument("--out", type=Path, default=Path("results.csv"))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = Manifest.load(args.manifest)
    rows = collect_results(manifest, args.results)
    write_results_csv(rows, args.out)
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2, default=str))

    missing = [t.task_id for t in manifest.incomplete(args.results)]
    print(f"collected {len(rows)}/{len(manifest.tasks)} tasks -> {args.out}")
    if missing:
        # Not an error here: S5.4 makes state.py the place where "incomplete"
        # is diagnosed and resubmitted. Say so loudly, though -- a quietly
        # short results table is how a partial run gets reported as a full one.
        print(f"{len(missing)} task(s) incomplete: {missing[:10]}")
        print("classify and resubmit them with execute/state.py (PLAN.md S5.4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
