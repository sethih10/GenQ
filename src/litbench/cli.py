"""litbench CLI. PLAN.md S3: 'cli.py # extract / review / submit / collect /
score.' Commands that need LUMI or LLM API keys (extract, check-site --run,
submit --execute) are wired but refuse to run destructively from an
unconfigured environment -- see each command's docstring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from litbench.execute.jobgen import (
    PartitionGuardrailError,
    generate_collect_sbatch,
    generate_sbatch,
    generate_smoke_sbatch,
)
from litbench.execute.manifest import Manifest
from litbench.schema.spec import BenchmarkSpec, Outcome
from litbench.site_config import SiteConfig
from litbench.validate.physics import Severity, run_physics_validators

app = typer.Typer(help="litbench: paper -> MLIP benchmark agent (see PLAN.md)")
console = Console()


def _load_spec(path: Path) -> BenchmarkSpec:
    return BenchmarkSpec.model_validate(yaml.safe_load(path.read_text()))


@app.command()
def extract(
    paper: Path = typer.Argument(..., help="PDF to extract from"),
    out: Path = typer.Option(..., help="where to write the proposed spec (YAML)"),
    target: Optional[str] = typer.Option(None, help='e.g. "Table 2, row Si" (PLAN.md S6.1)'),
    model: str = typer.Option("qwen3.6-27b", help="registry key in agents/llm.py"),
    workflow: str = typer.Option("equation_of_state", help="which workflow this spec is for"),
    whole_paper: bool = typer.Option(
        False, help="send the whole text instead of the detected methods section"
    ),
    cache_dir: Path = typer.Option(Path(".cache/documents"), help="PDF text cache (S2)"),
) -> None:
    """PDF -> a proposed BenchmarkSpec, for a human to check (PLAN.md S4.7).

    AGENT 1 of 4: reads paper *text* and returns method fields, the system it
    identifies, and any observables stated in prose or tables. Figures are
    agent 2's job and are not read here.

    The output is a **proposal, not a result.** Run `litbench review` on it
    next: S6.2's gate exists because an extraction nobody checked is not
    evidence. Every `stated` field carries a verbatim evidence span that has
    been verified against the source text; fields whose span could not be
    found are downgraded to `missing` and reported as hallucinations.
    """
    from litbench.agents.llm import load_dotenv
    from litbench.agents.text_extractor.agent import TextExtractorAgent
    from litbench.extract.document import (
        DocumentError,
        load_pdf,
        method_window,
        observable_window,
    )

    # Control plane only, and the key never leaves it (S5.1).
    load_dotenv()

    try:
        document = load_pdf(paper, cache_dir=cache_dir)
    except DocumentError as exc:
        console.print(f"[red]cannot read {paper}:[/red] {exc}")
        raise typer.Exit(code=2)

    if whole_paper:
        text, scope, obs_text = document.text, "whole paper", document.text
    else:
        text, scope = method_window(document.text)
        obs_text = observable_window(document.text)

    console.print(
        f"[dim]{paper.name}: {document.n_pages} pages, {len(document.text)} chars "
        f"({document.loader}); two calls to {model} -- {len(text)} chars ({scope}) "
        f"for method fields, {len(obs_text)} chars (front matter) for observables[/dim]"
    )

    agent = TextExtractorAgent(model=model)
    with console.status(f"extracting with {model}..."):
        result = agent.extract_full(text, target=target, observable_text=obs_text)

    table = Table(title=f"extracted from {paper.name}")
    table.add_column("field")
    table.add_column("source")
    table.add_column("value")
    table.add_column("evidence", max_width=48)
    for report in result.reports:
        style = {"stated": "green", "missing": "dim", "not_applicable": "cyan"}.get(
            report.source, "yellow"
        )
        # The evidence span IS the review gate. Showing the internal note
        # instead of the quote left the operator nothing to check against.
        evidence = report.note if report.evidence_verified is False else (
            _spec_evidence(result, report.name) or ""
        )
        table.add_row(
            report.name,
            f"[{style}]{report.source}[/{style}]",
            "" if report.value is None else str(report.value),
            f"[red]{evidence}[/red]" if report.evidence_verified is False else evidence,
        )
    console.print(table)

    if result.hallucinated:
        console.print(
            f"\n[red]{len(result.hallucinated)} field(s) discarded:[/red] the model quoted "
            "evidence that is not in the paper. They were downgraded to `missing` rather "
            "than kept (PLAN.md S7 M4: a field without a usable evidence span is rejected)."
        )

    spec_dict = _proposed_spec(paper, document, result, workflow)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True))

    console.print(
        f"\n[green]wrote {out}[/green]  "
        f"({result.wall_seconds:.0f}s, {result.usage.get('total_tokens', '?')} tokens)"
    )
    console.print(
        f"\n[bold]Next:[/bold] litbench review {out}\n"
        "  This is a proposal. Nothing downstream may use it until a human has "
        "checked it (PLAN.md S6.2)."
    )


def _spec_evidence(result, name: str) -> Optional[str]:
    """The verbatim span behind one extracted field, for the review table."""
    field = getattr(result.method, name, None) or result.system.get(name)
    if field is not None and getattr(field, "evidence", None):
        return str(field.evidence)
    for observable in result.observables:
        if observable["name"] == name and observable.get("evidence"):
            return str(observable["evidence"])
    return None


def _proposed_spec(paper: Path, document, result, workflow: str) -> dict:
    """Assemble the extraction into a BenchmarkSpec-shaped dict.

    Not validated into a `BenchmarkSpec` here on purpose. A proposal that
    fails schema validation is exactly what the human gate needs to see; the
    schema refusing to construct it would leave the operator with a traceback
    and no file to edit.
    """

    def as_field(f) -> dict:
        if f is None:
            return {"source": "missing"}
        out: dict = {"source": f.source.value}
        if f.value is not None:
            out["value"] = f.value
        if f.evidence:
            out["evidence"] = f.evidence
        return out

    system = result.system
    formula = system.get("formula")
    spec: dict = {
        "spec_id": paper.stem,
        "paper": {
            "target": f"extracted by litbench agent 1 ({result.model})",
        },
        "system": {
            "formula": (formula.value if formula is not None else None) or "<VERIFY>",
            "spacegroup": as_field(system.get("spacegroup")),
            "structure_source": {
                # The extractor does not resolve structures -- that is M3, and
                # it needs the network. Naming the path the spec will take is
                # as far as agent 1 can honestly go.
                "kind": "composition_spacegroup_lattice",
                "resolver": "optimade",
            },
        },
        "method": {name: as_field(getattr(result.method, name)) for name in
                   type(result.method).model_fields},
        "protocol": {"workflow": workflow, "params": {}},
        "observables": [],
        "provenance": {
            "extracted_from": str(paper),
            "extracted_sha256": document.sha256,
            "extracted_by_model": result.model,
        },
    }

    for observable in result.observables:
        if observable["name"] == "eos_fit_form":
            spec["protocol"]["params"]["eos_fit_form"] = {
                "value": observable["value"],
                "source": observable["source"],
                "evidence": observable["evidence"],
            }
            continue
        spec["observables"].append(
            {
                "name": observable["name"],
                "value": observable["value"],
                "unit": observable["unit"],
                "source": observable["source"],
                "evidence": observable["evidence"],
            }
        )
    return spec


@app.command()
def review(
    spec_path: Path = typer.Argument(..., help="proposed BenchmarkSpec YAML"),
    approve: bool = typer.Option(
        False, "--approve", help="record the approval in the spec (PLAN.md S10 step 3)"
    ),
    reviewed_by: Optional[str] = typer.Option(
        None, "--reviewed-by", help="who approved it; defaults to $USER"
    ),
) -> None:
    """PLAN.md S6.2: show only the fields needing attention -- every
    `missing`/`inferred_*` field. A spec containing an unresolved <VERIFY>
    fails to even load (schema/spec.py rejects it at construction).

    With `--approve`, the approval is written back into the spec's
    `provenance` block. Without it, this command only reports -- and a review
    that leaves no trace is not part of the provenance chain, which is what
    S10 step 3 asks it to be."""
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

    blocking = [i for i in issues if i.severity == Severity.ERROR]

    from litbench.score.outcome import classify_outcome

    assessment = classify_outcome(spec)
    console.print(
        f"\n[bold]outcome:[/bold] {assessment.outcome.value} "
        f"(functional family: {assessment.paper_functional_family})"
    )
    console.print(f"  {assessment.reason}")

    if not spec.can_be_approved():
        console.print(
            "\n[red]spec has missing required fields; cannot be approved[/red] (PLAN.md S10)"
        )
        raise typer.Exit(code=1 if approve else 0)

    if not approve:
        console.print("\n[green]spec has no missing required fields; ready for approval[/green]")
        if spec.provenance.reviewed_by:
            console.print(
                f"  already approved by {spec.provenance.reviewed_by} "
                f"on {spec.provenance.reviewed_at}"
            )
        else:
            console.print("  [dim]not yet approved; re-run with --approve to record it[/dim]")
        return

    # --- the approval is an act, so it leaves a record ---------------------
    if blocking:
        # A human may well be right to overrule a validator, but they have to
        # do it by fixing the spec or the validator, not by stamping over it.
        # S8: an approved spec that a deterministic physics check rejects is
        # the "looks about right" state S0 rules out.
        console.print(
            f"\n[red]refusing to approve:[/red] {len(blocking)} physics validator "
            "error(s) above. Fix the spec, or the validator if it is wrong."
        )
        raise typer.Exit(code=1)

    import os
    from datetime import datetime, timezone

    from litbench.execute.task import _git_sha

    who = reviewed_by or os.environ.get("USER") or os.environ.get("LOGNAME")
    if not who:
        console.print(
            "\n[red]refusing to approve:[/red] cannot tell who is approving. "
            "Pass --reviewed-by. An unattributed approval is not an approval (S5.5)."
        )
        raise typer.Exit(code=2)

    spec.provenance.reviewed_by = who
    spec.provenance.reviewed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    spec.provenance.code_git_sha = _git_sha()

    # Write through the loaded YAML rather than dumping the model: the file
    # carries comments and citations that a model round-trip would silently
    # delete, and those comments are where the evidence for each field lives.
    data.setdefault("provenance", {})
    data["provenance"]["reviewed_by"] = spec.provenance.reviewed_by
    data["provenance"]["reviewed_at"] = spec.provenance.reviewed_at
    if spec.provenance.code_git_sha:
        data["provenance"]["code_git_sha"] = spec.provenance.code_git_sha
    spec_path.write_text(yaml.safe_dump(data, sort_keys=False))

    console.print(
        f"\n[green]approved[/green] by {spec.provenance.reviewed_by} "
        f"at {spec.provenance.reviewed_at}; recorded in {spec_path}"
    )


@app.command()
def jobgen(
    manifest_path: Path = typer.Argument(..., help="manifest.json"),
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    potential: str = typer.Option(...),
    workflow: str = typer.Option(...),
    out: Path = typer.Option(..., help="where to write the generated sbatch script"),
    partition: Optional[str] = typer.Option(
        None, "--partition", help="force a partition instead of letting S5.2's rule pick"
    ),
    allow_full_node: bool = typer.Option(False, help="override the small-g/standard-g guardrail (S5.2)"),
) -> None:
    """Writes an sbatch script; does NOT submit it. PLAN.md S5.2's
    partition guardrail runs here -- a script that would bill a whole node
    for a fraction of it is refused, not silently written."""
    manifest = Manifest.load(manifest_path)
    site = SiteConfig.load(site_path)
    try:
        script = generate_sbatch(
            manifest,
            site,
            potential_name=potential,
            workflow=workflow,
            partition_override=partition,
            allow_full_node=allow_full_node,
        )
    except PartitionGuardrailError as exc:
        console.print(f"[red]refused:[/red] {exc}")
        raise typer.Exit(code=1)
    out.write_text(script)
    console.print(f"[green]wrote {out}[/green] (not submitted -- run `sbatch {out}` yourself on LUMI)")


# Measured on LUMI, one MI250X GCD, mace-mp-0 float64 with cuEquivariance off,
# 8-atom Si diamond EOS point (M0-C step 4). Used only to price a selection
# *before* asking a human to approve it -- see NOTES/gcd-timing.md. It is a
# real measurement, not an estimate, and it is the only number here that is
# allowed to be one.
SECONDS_PER_POINT_MI250X = 14.2


@app.command()
def pick(
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    specs_dir: Path = typer.Option(Path("specs"), help="where to look for BenchmarkSpec YAMLs"),
    registry: Optional[Path] = typer.Option(None, help="defaults to <site.model_cache>/registry.json"),
    yes: bool = typer.Option(False, "--yes", help="skip the prompt (non-interactive reruns)"),
) -> None:
    """Choose what to benchmark, with a human in the loop (PLAN.md S6).

    Nothing else in the pipeline asks this question -- `compile` runs whatever
    spec path it is handed. But S6 puts a human at L0 and L1 both, and the
    decision that actually costs allocation is *which* (spec x potential)
    pairs to run. So this lists what is available, prices it from the measured
    14.2 s/point, and asks before anything becomes a job.

    Prints the cost before the question on purpose: an approval gate that
    hides the price is not a gate.
    """
    from litbench.compile.protocol import lock_protocol
    from litbench.potentials.registry import PotentialRegistry
    from litbench.sensitivity.sweep import build_sweep_grid

    site = SiteConfig.load(site_path)
    registry_path = registry or Path(site.model_cache) / "registry.json"
    potentials = PotentialRegistry.load(registry_path)
    runnable = potentials.runnable()

    if not runnable:
        console.print(
            f"[red]no potential in {registry_path} has passed the S5.8 gate.[/red]\n"
            "Run `make fetch-weights` then `make check-site` -- PLAN.md S5.8: "
            "'No potential runs on LUMI until it passes the gate.'"
        )
        raise typer.Exit(code=1)

    spec_paths = sorted(specs_dir.glob("*.yaml"))
    if not spec_paths:
        console.print(f"[red]no specs found in {specs_dir}[/red]")
        raise typer.Exit(code=1)

    table = Table(title="available to benchmark")
    table.add_column("spec")
    table.add_column("workflow")
    table.add_column("observables")
    table.add_column("sweep axes", overflow="fold")
    table.add_column("points", justify="right")

    total_points = 0
    rows: list[tuple[Path, int]] = []
    for path in spec_paths:
        try:
            spec = _load_spec(path)
            lock = lock_protocol(spec)
            grid = build_sweep_grid(lock)
        except Exception as exc:  # a spec that will not compile is worth showing as such
            table.add_row(path.name, "[red]does not load[/red]", str(exc)[:40], "", "-")
            continue
        observables = ", ".join(o.name for o in spec.observables) or "[dim]none[/dim]"
        axes = ", ".join(lock.sweep_axes()) or "[dim]fully specified[/dim]"
        table.add_row(path.name, lock.workflow, observables, axes, str(len(grid)))
        rows.append((path, len(grid)))
        total_points += len(grid)

    console.print(table)

    console.print("\n[bold]potentials that passed the S5.8 ROCm gate[/bold]")
    for p in runnable:
        console.print(f"  {p.name} {p.version}  (trained on {p.training_functional})")
    excluded = [p for p in potentials.potentials.values() if not p.is_runnable()]
    for p in excluded:
        console.print(f"  [dim]{p.name}: {p.rocm_status.value} -- excluded (S5.8)[/dim]")

    n_evals = total_points * len(runnable)
    gcd_seconds = n_evals * SECONDS_PER_POINT_MI250X
    console.print(
        f"\n[bold]cost:[/bold] {total_points} sweep point(s) x {len(runnable)} potential(s) "
        f"= {n_evals} evaluations\n"
        f"  ~{gcd_seconds / 60:.1f} GCD-minutes at the measured "
        f"{SECONDS_PER_POINT_MI250X:.1f} s/point (NOTES/gcd-timing.md)"
    )

    if not yes:
        # Never block on input that cannot arrive. In a pipeline, a cron job or
        # a `make` recipe there is no terminal, and a confirmation prompt there
        # is not a human gate -- it is a hang. Refuse and name the flag instead.
        if not sys.stdin.isatty():
            console.print(
                "\n[red]refusing to proceed:[/red] this is a human-in-the-loop gate "
                "(PLAN.md S6) and stdin is not a terminal, so nobody can answer. "
                "Re-run interactively, or pass --yes to record that the selection "
                "was approved out of band."
            )
            raise typer.Exit(code=2)
        if not typer.confirm("\nproceed with this selection?", default=True):
            console.print("[yellow]nothing selected[/yellow]")
            raise typer.Exit(code=1)
    console.print("[green]selection confirmed[/green]")


@app.command()
def doctor(
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
) -> None:
    """Check the things that actually break on a fresh LUMI account.

    Every failure prints the command that fixes it. This exists because the
    failures it catches are all ones that otherwise surface as a confusing
    error deep inside a job, minutes into a queue wait.
    """
    import shutil as _shutil

    site = SiteConfig.load(site_path)
    problems = 0

    def check(label: str, ok: bool, fix: str) -> None:
        nonlocal problems
        if ok:
            console.print(f"  [green]ok[/green]   {label}")
        else:
            problems += 1
            console.print(f"  [red]FAIL[/red] {label}\n         fix: {fix}")

    console.print("[bold]control plane[/bold]")
    try:
        import sqlite3  # noqa: F401

        sqlite_ok = True
    except ImportError:
        sqlite_ok = False
    check(
        "python has sqlite3 (pymatgen needs it)",
        sqlite_ok,
        "LUMI's system python3.11 lacks sqlite3 -- rebuild the venv on a uv-managed "
        "interpreter: uv sync --managed-python --python 3.12 --extra resolve --extra dev",
    )

    console.print("[bold]compute plane[/bold]")
    image = Path(site.container_path)
    check(f"container exists at {image}", image.exists(), "make site-lumi")
    check(
        "site YAML records an image_identifier",
        bool(site.image_identifier),
        "copy the identifier bootstrap/lumi.sh printed into site/lumi.yaml (PLAN.md S5.7)",
    )
    check(
        f"container runtime '{site.container_runtime}' on PATH",
        _shutil.which(site.container_runtime) is not None,
        f"module load {site.container_runtime}, or set container_runtime in the site YAML",
    )

    console.print("[bold]potentials[/bold]")
    registry_path = Path(site.model_cache) / "registry.json"
    check(f"registry at {registry_path}", registry_path.exists(), "make fetch-weights")
    if registry_path.exists():
        from litbench.potentials.fetch import sha256_file
        from litbench.potentials.registry import PotentialRegistry

        reg = PotentialRegistry.load(registry_path)
        for p in reg.potentials.values():
            weights = Path(p.weights_path) if p.weights_path else None
            check(
                f"{p.name} weights present",
                bool(weights and weights.exists()),
                "make fetch-weights",
            )
            if weights and weights.is_file():
                check(
                    f"{p.name} checksum matches the registry",
                    sha256_file(weights) == p.weights_sha256,
                    "make fetch-weights --force (the weights on disk changed under us)",
                )
            # S5.8: "MACE is the one *required* potential; everything else is
            # opportunistic." So an ungated MACE is a broken install and an
            # ungated anything-else is a fact about the ecosystem. Counting
            # the second as a problem makes `doctor` cry wolf permanently --
            # matgl cannot pass the gate on ROCm at all (it depends on NVIDIA
            # Warp), so this check would have reported one problem forever and
            # trained everyone to ignore the output.
            if p.name.lower().startswith("mace"):
                check(
                    f"{p.name} passed the S5.8 ROCm gate  [required]",
                    p.is_runnable(),
                    "make check-site  (PLAN.md S5.8: no potential runs until it passes)",
                )
            elif not p.is_runnable():
                console.print(
                    f"  [yellow]--[/yellow]   {p.name}: {p.rocm_status.value} -- "
                    "opportunistic (S5.8), not blocking"
                    + (f"\n         {p.notes}" if p.notes else "")
                )

    if problems:
        console.print(f"\n[red]{problems} problem(s)[/red]")
        raise typer.Exit(code=1)
    console.print("\n[green]all checks passed[/green]")


@app.command()
def resolve(
    spec_path: Path = typer.Argument(..., help="BenchmarkSpec YAML"),
    out: Path = typer.Option(..., help="where to write the resolved structure (CIF)"),
    allow_network: bool = typer.Option(
        False,
        "--allow-network",
        help="permit the OPTIMADE query path (control plane only, PLAN.md S5.1)",
    ),
) -> None:
    """PLAN.md S7 M3 / S10 step 4: spec -> a CIF on disk.

    `prototype_generated` and `cif_in_si` resolve offline. `database_id` and
    `composition_spacegroup_lattice` go out to OPTIMADE and need
    `--allow-network`; they refuse rather than guess when the databases
    disagree (S7 M3: wrong-answer rate under 5%, even at the cost of
    refusals).
    """
    from litbench.resolve.structure import (
        AmbiguousStructure,
        NetworkNotPermitted,
        StructureNotFound,
        structure_from_spec,
    )

    spec = _load_spec(spec_path)
    try:
        structure = structure_from_spec(spec, allow_network=allow_network)
    except AmbiguousStructure as exc:
        console.print(
            f"[red]refusing:[/red] {len(exc.candidates)} distinct structures match this spec"
        )
        from litbench.resolve.structure import conventional_lattice_a

        for reference, candidate in zip(exc.references, exc.candidates):
            # The *conventional* a, not the cell's own: a database entry is as
            # likely to be primitive, and a paper's "a = 5.43 A" is always
            # conventional. Printing the raw one asks the human to adjudicate
            # between numbers that are not comparable.
            console.print(
                f"  {reference}: {len(candidate)} atoms, "
                f"a={conventional_lattice_a(candidate):.4f} A (conventional), "
                f"V/atom={candidate.volume / len(candidate):.4f} A^3"
            )
        console.print(
            "\nPLAN.md S7 M3: a refusal is honest; a wrong structure silently poisons a "
            "benchmark. Narrow the spec -- a stated lattice parameter or V0 is usually "
            "enough to separate them."
        )
        raise typer.Exit(code=3)
    except StructureNotFound as exc:
        console.print(f"[red]not found:[/red] {exc}")
        raise typer.Exit(code=4)
    except NetworkNotPermitted as exc:
        console.print(f"[red]refusing:[/red] {exc}")
        console.print("Pass [bold]--allow-network[/bold] to this command.")
        raise typer.Exit(code=2)

    out.parent.mkdir(parents=True, exist_ok=True)
    structure.to(filename=str(out))
    console.print(
        f"[green]wrote {out}[/green]  {structure.composition.reduced_formula}, "
        f"{len(structure)} atoms, a={structure.lattice.a:.4f} A"
    )


@app.command(name="compile")
def compile_spec(
    spec_path: Path = typer.Argument(..., help="BenchmarkSpec YAML"),
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    potential: list[str] = typer.Option(..., "--potential", help="repeatable"),
    out: Path = typer.Option(..., help="run directory to create"),
    registry: Optional[Path] = typer.Option(
        None, help="potentials registry JSON; defaults to <site.model_cache>/registry.json"
    ),
    sweep: bool = typer.Option(
        True, help="expand litbench-chosen protocol params into a sweep grid (PLAN.md S4.4)"
    ),
    allow_functional_mismatch: bool = typer.Option(
        False,
        "--allow-functional-mismatch",
        help="run a functional_out_of_distribution pairing anyway (PLAN.md S4.3)",
    ),
    allow_network: bool = typer.Option(
        False,
        "--allow-network",
        help="permit the OPTIMADE structure path (control plane only, PLAN.md S5.1)",
    ),
) -> None:
    """Protocol lock + structure + manifest. PLAN.md S10 step 4-5.

    Emits `structure.cif`, `protocol.json` (every param tagged with
    `chosen_by: paper | litbench_default | sweep`), and `manifest.json`. One
    task per sweep grid point per potential; the task carries its own weights
    path and checksum so nothing on the compute plane has to look anything up
    (S5.1).
    """
    from litbench.compile.protocol import lock_protocol
    from litbench.execute.manifest import Task
    from litbench.execute.task import _git_sha
    from litbench.potentials.registry import PotentialRegistry
    from litbench.resolve.structure import structure_from_spec
    from litbench.sensitivity.sweep import build_sweep_grid

    spec = _load_spec(spec_path)
    if not spec.can_be_approved():
        console.print(
            "[red]refusing to compile:[/red] spec has missing required fields "
            "(PLAN.md S10: a spec that cannot be approved cannot become jobs)"
        )
        raise typer.Exit(code=1)
    if not spec.provenance.reviewed_by:
        # Not fatal -- compiling costs nothing, and S6's L0 flow legitimately
        # compiles before approving. But S10 step 3 puts the review gate ahead
        # of submission, and a run directory whose spec was never approved is
        # one nobody can later attest to.
        console.print(
            f"[yellow]note:[/yellow] {spec_path} carries no recorded approval. "
            "`litbench review --approve` records one (PLAN.md S10 step 3)."
        )

    site = SiteConfig.load(site_path)
    registry_path = registry or Path(site.model_cache) / "registry.json"
    potentials = PotentialRegistry.load(registry_path)

    from litbench.score.outcome import classify_outcome

    for name in potential:
        assessment = classify_outcome(spec, potentials.get(name).training_functional)
        if assessment.outcome == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION:
            if not allow_functional_mismatch:
                console.print(
                    f"[red]refusing to compile:[/red] {spec.spec_id} x {name} is "
                    f"[bold]functional_out_of_distribution[/bold].\n  {assessment.reason}"
                )
                console.print(
                    "\nThis is a reportable outcome, not an error -- S7 M5's headline "
                    "table has a column for it. Pass --allow-functional-mismatch to run "
                    "it anyway, and say so wherever the number appears."
                )
                raise typer.Exit(code=5)
            console.print(
                f"[yellow]warning:[/yellow] {spec.spec_id} x {name} is "
                f"functional_out_of_distribution and was run anyway. {assessment.reason}"
            )
        elif assessment.outcome != Outcome.RESOLVED:
            console.print(
                f"[yellow]note:[/yellow] {spec.spec_id} classifies as "
                f"{assessment.outcome.value}: {assessment.reason}"
            )

    lock = lock_protocol(spec)
    grid = build_sweep_grid(lock) if sweep else [{k: p.value for k, p in lock.params.items()}]

    out.mkdir(parents=True, exist_ok=True)
    structure = structure_from_spec(spec, allow_network=allow_network)
    structure_path = (out / "structure.cif").resolve()
    structure.to(filename=str(structure_path))
    (out / "protocol.json").write_text(lock.model_dump_json(indent=2))

    git_sha = _git_sha() or ""
    manifest = Manifest(image_identifier=site.image_identifier)
    for name in potential:
        entry = potentials.get(name)
        if not entry.is_runnable():
            console.print(
                f"[red]refusing potential '{name}':[/red] rocm_status="
                f"{entry.rocm_status.value}. PLAN.md S5.8: 'No potential runs on "
                "LUMI until it passes the gate.' Run `make check-site`."
            )
            raise typer.Exit(code=1)
        # PLAN.md S5.2: one array task = one GCD = a *batch* of sweep points.
        # The whole grid for one potential is one task, not len(grid) tasks --
        # the naive mapping is what S5.2 calls "bad scheduler citizenship",
        # and it also pays MACE's load cost once per point instead of once.
        manifest.add(
            Task.create_batch(
                spec_id=spec.spec_id,
                potential_name=entry.name,
                potential_version=entry.version,
                protocol_params_grid=grid,
                structure_path=str(structure_path),
                code_git_sha=git_sha,
                workflow=lock.workflow,
                weights_path=entry.weights_path,
                weights_sha256=entry.weights_sha256,
            )
        )
    manifest.save(out / "manifest.json")

    swept = lock.sweep_axes()
    console.print(f"[green]wrote {out}[/green]")
    console.print(f"  workflow    : {lock.workflow}")
    console.print(f"  sweep axes  : {swept or 'none -- the paper was fully specified (S10 step 5)'}")
    console.print(f"  grid points : {len(grid)}  x {len(potential)} potential(s)")
    console.print(f"  tasks       : {len(manifest.tasks)} (each a batch of {len(grid)} points, S5.2)")
    if not git_sha:
        console.print(
            "  [yellow]no git SHA found -- these results will not be reportable "
            "(PLAN.md S5.5)[/yellow]"
        )


@app.command()
def submit(
    run_dir: Path = typer.Argument(..., help="run directory from `litbench compile`"),
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    execute: bool = typer.Option(
        False, "--execute", help="actually sbatch; without this the scripts are only written"
    ),
    allow_full_node: bool = typer.Option(False, help="override the S5.2 partition guardrail"),
    allow_reachable_network: Optional[bool] = typer.Option(
        None,
        "--allow-reachable-network/--require-unreachable-network",
        help=(
            "override site.compute_plane_network_reachable for this run; "
            "by default the site YAML's measured value is used (S5.1/S5.6)"
        ),
    ),
) -> None:
    """PLAN.md S5.3: an array plus one `afterok` dependency, no workflow engine.

    Idempotent by construction (S5.4): tasks whose provenance marker already
    exists are not resubmitted, and a run whose tasks are all complete is a
    no-op -- which is M0.5's acceptance criterion "re-running `litbench
    submit` is a no-op".
    """
    import subprocess

    site = SiteConfig.load(site_path)
    manifest = Manifest.load(run_dir / "manifest.json")
    results_root = Path(site.scratch_root) / "results"

    incomplete = manifest.incomplete(results_root)
    if not incomplete:
        console.print(
            f"[green]nothing to submit[/green]: all {len(manifest.tasks)} tasks already "
            f"have results under {results_root} (PLAN.md S5.4)"
        )
        return
    if len(incomplete) < len(manifest.tasks):
        console.print(
            f"{len(manifest.tasks) - len(incomplete)} of {len(manifest.tasks)} tasks "
            "already complete; only the rest will be submitted"
        )

    if not site.image_identifier:
        console.print(
            "[red]refusing to submit:[/red] site YAML has no image_identifier. "
            "PLAN.md S5.7: 'A number produced by an image whose identifier is not "
            "in the registry is not reportable.'"
        )
        raise typer.Exit(code=1)

    potentials = sorted({t.potential_name for t in manifest.tasks})
    workflow = manifest.tasks[0].workflow or "equation_of_state"
    scripts: list[Path] = []
    for name in potentials:
        try:
            script = generate_sbatch(
                manifest,
                site,
                potential_name=name,
                workflow=workflow,
                job_name=f"litbench-{workflow}",
                allow_full_node=allow_full_node,
                manifest_path=str((run_dir / "manifest.json").resolve()),
                project_results=str(Path(site.project_root) / "results"),
                allow_reachable_network=allow_reachable_network,
            )
        except PartitionGuardrailError as exc:
            console.print(f"[red]refused:[/red] {exc}")
            raise typer.Exit(code=1)
        path = run_dir / f"array-{name}.sbatch"
        path.write_text(script)
        scripts.append(path)
        console.print(f"wrote {path}")

    if not execute:
        console.print(
            "\n[yellow]not submitted[/yellow] -- re-run with --execute, or `sbatch` "
            "the scripts above yourself. Generating a script is free; submitting "
            "spends the allocation."
        )
        return

    array_job_ids: list[str] = []
    for path in scripts:
        proc = subprocess.run(
            ["sbatch", "--parsable", str(path.resolve())],
            capture_output=True,
            text=True,
            cwd=run_dir,
            check=True,
        )
        job_id = proc.stdout.strip().split(";")[0]
        array_job_ids.append(job_id)
        console.print(f"submitted {path.name} as job {job_id}")

    collect_script = run_dir / "collect.sbatch"
    collect_script.write_text(
        generate_collect_sbatch(
            site,
            array_job_id=":".join(array_job_ids),
            manifest_path=str((run_dir / "manifest.json").resolve()),
            out_csv=str((run_dir / "results.csv").resolve()),
        )
    )
    proc = subprocess.run(
        ["sbatch", "--parsable", str(collect_script.resolve())],
        capture_output=True,
        text=True,
        cwd=run_dir,
        check=True,
    )
    console.print(f"submitted {collect_script.name} as job {proc.stdout.strip()} (afterok)")


@app.command()
def collect(
    run_dir: Path = typer.Argument(..., help="run directory from `litbench compile`"),
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    out: Optional[Path] = typer.Option(None, help="CSV path; defaults to <run_dir>/results.csv"),
) -> None:
    """Gather array outputs into a results table (PLAN.md S5.3)."""
    from litbench.execute.collect import collect_results, write_results_csv

    site = SiteConfig.load(site_path)
    manifest = Manifest.load(run_dir / "manifest.json")
    results_root = Path(site.scratch_root) / "results"
    rows = collect_results(manifest, results_root)
    csv_path = out or run_dir / "results.csv"
    write_results_csv(rows, csv_path)
    (run_dir / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    console.print(f"[green]collected {len(rows)}/{len(manifest.tasks)} tasks -> {csv_path}[/green]")
    missing = manifest.incomplete(results_root)
    if missing:
        console.print(
            f"[yellow]{len(missing)} task(s) incomplete[/yellow] -- see execute/state.py "
            "for classification and resubmission (PLAN.md S5.4)"
        )


@app.command()
def smoke(
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    out: Path = typer.Option(Path("."), help="where to write the generated scripts"),
    n_tasks: int = typer.Option(4, help="array size (PLAN.md S7 M0-C says 4)"),
    execute: bool = typer.Option(False, "--submit", help="actually sbatch the array + collect"),
    allow_reachable_network: Optional[bool] = typer.Option(
        None,
        "--allow-reachable-network/--require-unreachable-network",
        help="override the site YAML's measured value for this run (S5.1/S5.6)",
    ),
) -> None:
    """PLAN.md S7 M0-C steps 1-2: the offline self-test as a real 4-task
    `small-g` array with an `afterok` dependent job.

    Runs no MLIP on purpose -- this exercises the spine (container, binds,
    offline discipline, array, dependency) so that a later failure in a real
    job can be attributed to the science rather than the plumbing.
    """
    import subprocess

    site = SiteConfig.load(site_path)
    out.mkdir(parents=True, exist_ok=True)
    script = out / "smoke-offline.sbatch"
    script.write_text(
        generate_smoke_sbatch(
            site,
            n_tasks=n_tasks,
            allow_reachable_network=allow_reachable_network,
            gpu=gpu,
        )
    )
    console.print(f"wrote {script}")

    if not execute:
        console.print("[yellow]not submitted[/yellow] -- re-run with --submit")
        return

    proc = subprocess.run(
        ["sbatch", "--parsable", str(script)], capture_output=True, text=True, check=True
    )
    array_job_id = proc.stdout.strip().split(";")[0]
    console.print(f"submitted array job {array_job_id}")

    dependent = out / "smoke-collect.sbatch"
    dependent.write_text(
        f"""#!/bin/bash
#SBATCH --job-name=litbench-smoke-collect
#SBATCH --account={site.account}
#SBATCH --partition={site.partitions.cpu_small or site.partitions.small}
#SBATCH --dependency=afterok:{array_job_id}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out

set -euo pipefail
echo "afterok dependency satisfied: array {array_job_id} completed"
"""
    )
    proc = subprocess.run(
        ["sbatch", "--parsable", str(dependent)], capture_output=True, text=True, check=True
    )
    console.print(f"submitted collect job {proc.stdout.strip()} (afterok:{array_job_id})")


@app.command(name="bench-quick")
def bench_quick(
    site_path: Path = typer.Option(..., "--site", help="site/*.yaml"),
    spec_path: Path = typer.Option(Path("specs/example-si-diamond.yaml"), "--spec"),
    potential: str = typer.Option("mace-mp-0", "--potential"),
    out: Path = typer.Option(Path("runs/quick"), help="run directory"),
    report_dir: Path = typer.Option(Path("report"), help="where quick.md lands"),
    partition: Optional[str] = typer.Option(
        None, help="defaults to the site's debug partition (dev-g: short queue, <=30 min)"
    ),
    allocation_gpu_hours: Optional[float] = typer.Option(
        None, help="for the corpus-scale table; e.g. 5000"
    ),
    yes: bool = typer.Option(False, "--yes", help="skip the human confirmation"),
) -> None:
    """One command, a few minutes, real numbers (PLAN.md S7 M0-C + S4.4).

    compile -> submit one batched task -> wait -> collect -> report. Runs on
    the site's debug partition, because that is what `dev-g` is for: "smoke
    tests and the S5.8 compatibility gate, never production sweeps" (S5.2),
    and a pilot demo is a smoke test with real numbers attached.

    The whole sweep is ONE task, per S5.2's "one array task = one GPU = a
    batch of sweep points". That is what makes this minutes rather than one
    queue wait per grid point, and it is the same property that makes the
    corpus-scale estimate at the end believable.
    """
    import subprocess
    import time

    site = SiteConfig.load(site_path)

    if not yes:
        console.print(f"about to benchmark [bold]{spec_path}[/bold] with [bold]{potential}[/bold]")
        if not sys.stdin.isatty():
            console.print(
                "[red]refusing:[/red] no terminal to confirm on. Pass --yes if the "
                "spend was approved out of band."
            )
            raise typer.Exit(code=2)
        if not typer.confirm("proceed? (this spends allocation)", default=True):
            raise typer.Exit(code=1)

    compile_spec(
        spec_path=spec_path,
        site_path=site_path,
        potential=[potential],
        out=out,
        registry=None,
        sweep=True,
    )

    manifest = Manifest.load(out / "manifest.json")
    results_root = Path(site.scratch_root) / "results"
    if not manifest.incomplete(results_root):
        console.print("[green]already complete[/green] -- idempotent (PLAN.md S5.4)")
    else:
        script = out / "quick.sbatch"
        script.write_text(
            generate_sbatch(
                manifest,
                site,
                potential_name=potential,
                workflow=manifest.tasks[0].workflow or "equation_of_state",
                job_name="litbench-quick",
                partition_override=partition or site.partitions.debug,
                manifest_path=str((out / "manifest.json").resolve()),
                project_results=str(Path(site.project_root) / "results"),
                # LUMI compute nodes really can reach the network (measured --
                # NOTES/compute-plane-network.md). Recording that is honest;
                # failing every task over it is not.
                allow_reachable_network=True,
            )
        )
        proc = subprocess.run(
            ["sbatch", "--parsable", str(script.resolve())],
            capture_output=True,
            text=True,
            cwd=out,
            check=True,
        )
        job_id = proc.stdout.strip().split(";")[0]
        console.print(f"submitted job {job_id} on {partition or site.partitions.debug}")

        with console.status(f"waiting for job {job_id}..."):
            while True:
                q = subprocess.run(["squeue", "-h", "-j", job_id], capture_output=True, text=True)
                if not q.stdout.strip():
                    break
                time.sleep(10)
        console.print(f"job {job_id} finished")

    from litbench.execute.collect import collect_results, write_results_csv
    from litbench.score.quick import write_report

    from litbench.score.quick import references_from_spec

    spec = _load_spec(spec_path)
    references = references_from_spec(spec)
    rows = collect_results(manifest, results_root)
    write_results_csv(rows, out / "results.csv")
    path = write_report(
        rows,
        report_dir,
        allocation_gpu_hours=allocation_gpu_hours,
        references=references,
        reference_note=(
            f"Reference values are the `source: stated` observables of "
            f"`{spec_path}`, each carrying its own evidence span."
            if references
            else None
        ),
    )
    console.print(f"[green]{len(rows)} sweep point(s) -> {out / 'results.csv'}[/green]")
    console.print(f"[green]report: {path}[/green]")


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
