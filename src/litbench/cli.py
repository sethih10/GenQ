"""litbench CLI. PLAN.md S3: 'cli.py # extract / review / submit / collect /
score.' Commands that need LUMI or LLM API keys (extract, check-site --run,
submit --execute) are wired but refuse to run destructively from an
unconfigured environment -- see each command's docstring.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from litbench.execute.jobgen import PartitionGuardrailError, generate_sbatch
from litbench.execute.manifest import Manifest
from litbench.schema.spec import BenchmarkSpec
from litbench.site_config import SiteConfig
from litbench.validate.physics import Severity, run_physics_validators

app = typer.Typer(help="litbench: paper -> MLIP benchmark agent (see PLAN.md)")
console = Console()


@app.command()
def extract(
    paper: Path = typer.Argument(..., help="PDF to extract from"),
    target: Optional[str] = typer.Option(None, help='e.g. "Table 2, row Si" (PLAN.md S6.1)'),
    out: Path = typer.Option(..., help="where to write the proposed spec (YAML)"),
) -> None:
    """PLAN.md S4.7: needs the M0 LeMat-Synth fork/depend decision and an
    LLM API key. Not implemented in this pass -- see
    src/litbench/extract/domain_config.py."""
    raise NotImplementedError(
        "litbench extract needs M0's LeMat-Synth integration "
        "(NOTES/lemat-integration.md) and API keys not yet configured here."
    )


@app.command()
def review(spec_path: Path = typer.Argument(..., help="proposed BenchmarkSpec YAML")) -> None:
    """PLAN.md S6.2: show only the fields needing attention -- every
    `missing`/`inferred_*` field. A spec containing an unresolved <VERIFY>
    fails to even load (schema/spec.py rejects it at construction)."""
    data = yaml.safe_load(spec_path.read_text())
    spec = BenchmarkSpec.model_validate(data)

    table = Table(title=f"review: {spec.spec_id}")
    table.add_column("field")
    table.add_column("source")
    table.add_column("value")
    table.add_column("evidence")

    def _row(name: str, field) -> None:
        if field.source.value in ("stated",):
            return  # PLAN.md S6.2: review is "check the inferred/missing fields"
        table.add_row(name, field.source.value, str(field.value), field.evidence or "")

    _row("system.spacegroup", spec.system.spacegroup)
    _row("method.code", spec.method.code)
    _row("method.functional", spec.method.functional)
    _row("method.cutoff", spec.method.cutoff)
    _row("method.kpoints", spec.method.kpoints)
    _row("method.smearing", spec.method.smearing)

    console.print(table)

    issues = run_physics_validators(spec)
    if issues:
        console.print("\n[bold]physics validator issues:[/bold]")
        for issue in issues:
            style = "red" if issue.severity == Severity.ERROR else "yellow"
            console.print(f"  [{style}]{issue.severity.value}[/{style}] {issue.field}: {issue.message}")

    if spec.can_be_approved():
        console.print("\n[green]spec has no missing required fields; ready for approval[/green]")
    else:
        console.print("\n[red]spec has missing required fields; cannot be approved[/red] (PLAN.md S10)")


@app.command()
def jobgen(
    manifest_path: Path = typer.Argument(..., help="manifest.json"),
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    potential: str = typer.Option(...),
    workflow: str = typer.Option(...),
    out: Path = typer.Option(..., help="where to write the generated sbatch script"),
    allow_full_node: bool = typer.Option(False, help="override the small-g/standard-g guardrail (S5.2)"),
) -> None:
    """Writes an sbatch script; does NOT submit it. PLAN.md S5.2's
    partition guardrail runs here -- a script that would bill a whole node
    for a fraction of it is refused, not silently written."""
    manifest = Manifest.load(manifest_path)
    site = SiteConfig.load(site_path)
    try:
        script = generate_sbatch(
            manifest, site, potential_name=potential, workflow=workflow, allow_full_node=allow_full_node
        )
    except PartitionGuardrailError as exc:
        console.print(f"[red]refused:[/red] {exc}")
        raise typer.Exit(code=1)
    out.write_text(script)
    console.print(f"[green]wrote {out}[/green] (not submitted -- run `sbatch {out}` yourself on LUMI)")


@app.command()
def score(
    report_json: Path = typer.Argument(..., help="collected results, see execute/collect.py"),
    out_dir: Path = typer.Option(..., "--out"),
) -> None:
    """PLAN.md S4.6: emits CSV + JSON + markdown with the three-way
    attribution. Expects `report_json` to already contain per-observable
    deviation_pct / extraction_bound_pct / protocol_bound_pct -- computing
    those from raw collected results is score/metrics.py + sensitivity/,
    wired together once M5 has real numbers to run on."""
    from litbench.score.attribute import attribute
    from litbench.score.report import write_report

    rows = json.loads(report_json.read_text())
    attributions = [
        attribute(
            observable=r["observable"],
            deviation_pct=r["deviation_pct"],
            extraction_bound_pct=r["extraction_bound_pct"],
            protocol_bound_pct=r["protocol_bound_pct"],
        )
        for r in rows
    ]
    write_report(attributions, out_dir)
    console.print(f"[green]wrote report to {out_dir}[/green]")


if __name__ == "__main__":
    app()
