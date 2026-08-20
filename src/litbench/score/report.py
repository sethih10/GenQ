"""PLAN.md S4.6 / S7 M5: emit CSV + JSON + markdown, all three attribution
parts always present -- never a bare total deviation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from litbench.score.attribute import Attribution


def write_report(attributions: list[Attribution], out_dir: Path | str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = [a.model_dump(mode="json") for a in attributions]
    (out / "report.json").write_text(json.dumps(rows, indent=2))

    if rows:
        fieldnames = list(rows[0].keys())
        with open(out / "report.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# litbench report",
        "",
        "| observable | deviation % | extraction bound % | protocol bound % | model residual % | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for a in attributions:
        lines.append(
            f"| {a.observable} | {a.deviation_pct:.2f} | {a.extraction_bound_pct:.2f} "
            f"| {a.protocol_bound_pct:.2f} | {a.model_residual_pct:.2f} | {a.verdict.value} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
