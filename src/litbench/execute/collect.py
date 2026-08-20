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
        rows.append(
            {
                "task_id": task.task_id,
                "spec_id": task.spec_id,
                "potential_name": task.potential_name,
                **result,
                "provenance": provenance,
            }
        )
    return rows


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
