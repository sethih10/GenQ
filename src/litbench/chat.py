"""`litbench chat` -- the conversational front end.

A tool-calling loop over litbench's own functions, so that "is this paper
usable?" or "why did it refuse silicon?" can be asked in words instead of
looked up in a CLI reference.

**The model does not do the reasoning that matters.** Every tool below is
ordinary deterministic litbench code -- the protocol lock, the physics
validators, the S4.3 functional check, the OPTIMADE resolver. The LLM chooses
which to call and puts the answer in a sentence. That division is the whole
design: an LLM deciding whether a cutoff is physically reasonable is exactly
the "looks about right" state S0 rules out, and it is why `validate/physics.py`
is never delegated.

Two hard rules the loop enforces, not the prompt:

1. **Nothing that spends allocation runs without a human typing yes.** The
   model cannot submit a job. It can *propose* one; the confirmation happens in
   the terminal, outside the model's control. S8: "Ask before spending a real
   GPU allocation."
2. **Tool results are facts, not suggestions.** When a tool refuses -- an
   ambiguous structure, an out-of-distribution functional -- that refusal is
   returned verbatim and the model is instructed to report it, not to work
   around it. A chatbot that talks its way past a refusal is worse than no
   chatbot.

Throughput note: tool calls are *fast* (measured 2.4 s) because the output is a
function name and a few arguments. The slow path is long generated JSON -- see
NOTES/llm-inference.md. Chat is responsive; extraction is not.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

SYSTEM_PROMPT = """\
You are the assistant for litbench, a tool that re-runs published materials
science calculations with machine-learned interatomic potentials and scores
them against what the paper reported.

The single most important thing about this project: **papers that cannot be
benchmarked are not failures.** Measuring how underspecified the published
literature is IS the deliverable. When a paper is missing fields, or a
comparison is refused, say so plainly and treat it as a result.

Rules you must follow:

- Use the tools for anything factual. Never state a number, a field value, a
  cost or a verdict from your own knowledge. If a tool did not tell you, say
  you do not know and name the tool that would.
- When a tool refuses something, report the refusal and its reason. Do not
  suggest ways around it unless the tool itself named one.
- Never claim a deviation is "model error". litbench separates extraction,
  protocol and model error, and the extraction bound does not exist yet, so
  the split is `indeterminate`. `informative` means only that the deviation is
  larger than our own protocol uncertainty.
- Every number so far comes from one or two papers. Never generalise to "the
  literature" or "MLIPs".
- You cannot submit jobs. If the user wants to run something, explain what it
  would cost and tell them the command; a human confirms outside this chat.

Be concise. Answer the question asked, then stop.
"""


# --------------------------------------------------------------------------
# Tools. Each returns a JSON-serialisable dict; each is deterministic.
# --------------------------------------------------------------------------


def _spec_paths() -> list[Path]:
    return sorted(Path("specs").glob("*.yaml"))


def _load(spec_id: str):
    import yaml

    from litbench.schema.spec import BenchmarkSpec

    for path in _spec_paths():
        if path.stem == spec_id or path.name == spec_id:
            return BenchmarkSpec.model_validate(yaml.safe_load(path.read_text())), path
    raise FileNotFoundError(
        f"no spec '{spec_id}'; available: {[p.stem for p in _spec_paths()]}"
    )


def list_specs() -> dict[str, Any]:
    """Every benchmark spec in the repo, with what it is about."""
    import yaml

    out = []
    for path in _spec_paths():
        try:
            raw = yaml.safe_load(path.read_text())
            out.append({
                "spec_id": raw.get("spec_id", path.stem),
                "formula": (raw.get("system") or {}).get("formula"),
                "workflow": (raw.get("protocol") or {}).get("workflow"),
                "paper": (raw.get("paper") or {}).get("doi")
                or (raw.get("paper") or {}).get("arxiv"),
                "reviewed_by": (raw.get("provenance") or {}).get("reviewed_by"),
                "n_observables": len(raw.get("observables") or []),
            })
        except Exception as exc:
            out.append({"spec_id": path.stem, "error": str(exc)[:200]})
    return {"specs": out}


def _registry(site_path: str = "site/lumi.yaml"):
    from litbench.potentials.registry import PotentialRegistry
    from litbench.site_config import SiteConfig

    site = SiteConfig.load(site_path)
    path = Path(site.model_cache) / "registry.json"
    return (PotentialRegistry.load(path) if path.exists() else None), site


def list_potentials() -> dict[str, Any]:
    """The MLIPs available, and whether each has passed the ROCm gate."""
    registry, _ = _registry()
    if registry is None:
        return {"error": "no registry; run `make fetch-weights`"}
    return {
        "potentials": [
            {
                "name": p.name,
                "version": p.version,
                "trained_on": p.training_functional,
                "gate_status": p.rocm_status.value,
                "usable": p.is_runnable(),
                "note": p.notes,
            }
            for p in registry.potentials.values()
        ]
    }


def assess_spec(spec_id: str) -> dict[str, Any]:
    """Can this paper be benchmarked, and if not, why not? The full check."""
    from litbench.assist import assess

    spec, path = _load(spec_id)
    registry, site = _registry()
    a = assess(spec, site=site, registry=registry)
    known, total = a.completeness()
    return {
        "spec_id": a.spec_id,
        "spec_path": str(path),
        "formula": spec.system.formula,
        "workflow": spec.protocol.workflow,
        "runnable": a.runnable,
        "method_fields_stated": f"{known}/{total}",
        "missing_fields": [k for k, v in a.fields.items() if v == "missing"],
        "observables_reported": a.observables,
        "reference_values": a.references,
        "protocol_params_litbench_must_choose": a.sweep_axes,
        "sweep_points": a.grid_points,
        "estimated_gcd_seconds": round(a.gcd_seconds(), 1),
        "reviewed_by": spec.provenance.reviewed_by,
        "findings": [
            {"level": f.level, "title": f.title, "detail": f.detail, "fix": f.fix}
            for f in a.findings
        ],
    }


def check_functional_match(spec_id: str, potential_name: str) -> dict[str, Any]:
    """Is this paper's functional comparable to what the potential was trained
    on? PLAN.md S4.3 -- comparing across families measures the functional, not
    the model."""
    from litbench.score.outcome import classify_outcome

    spec, _ = _load(spec_id)
    registry, _ = _registry()
    if registry is None:
        return {"error": "no registry"}
    potential = registry.get(potential_name)
    outcome = classify_outcome(spec, potential.training_functional)
    return {
        "spec_id": spec_id,
        "potential": potential_name,
        "outcome": outcome.outcome.value,
        "paper_functional": outcome.paper_functional_family,
        "potential_trained_on": outcome.potential_functional_family,
        "reason": outcome.reason,
        "scorable": outcome.is_scorable,
    }


def resolve_structure(
    formula: str, spacegroup: Optional[int] = None, lattice_a: Optional[float] = None
) -> dict[str, Any]:
    """Look a crystal structure up in OPTIMADE (Materials Project, Alexandria).
    Refuses when the databases disagree -- that refusal is the point."""
    from litbench.resolve.structure import (
        AmbiguousStructure,
        StructureNotFound,
        conventional_lattice_a,
        resolve_from_database,
    )

    try:
        candidate = resolve_from_database(
            formula, spacegroup=spacegroup, lattice_a_angstrom=lattice_a
        )
        return {
            "resolved": True,
            "entry": candidate.reference,
            "spacegroup": candidate.spacegroup_number,
            "n_atoms": len(candidate.structure),
            "conventional_a_angstrom": round(conventional_lattice_a(candidate.structure), 4),
            "all_providers_responded": candidate.complete,
        }
    except AmbiguousStructure as exc:
        return {
            "resolved": False,
            "refused": "ambiguous",
            "reason": str(exc),
            "candidates": [
                {
                    "entry": ref,
                    "n_atoms": len(structure),
                    "conventional_a_angstrom": round(conventional_lattice_a(structure), 4),
                }
                for ref, structure in zip(exc.references, exc.candidates)
            ],
            "note": (
                "PLAN.md S7 M3 targets wrong-answer rate under 5% even at the cost of "
                "refusals. A stated lattice parameter usually separates these."
            ),
        }
    except StructureNotFound as exc:
        return {"resolved": False, "refused": "not_found", "reason": str(exc)}


def read_results(spec_id: str) -> dict[str, Any]:
    """Scored results for a spec, if it has been run."""
    from litbench.execute.collect import collect_results
    from litbench.execute.manifest import Manifest
    from litbench.score.quick import compare_to_reference, references_from_spec

    spec, _ = _load(spec_id)
    _, site = _registry()
    # Newest first. A spec is often re-run after a fix -- M0.5's Si result was
    # re-measured once the EOS scan was corrected -- and reporting whichever
    # run directory sorted first alphabetically would quietly serve the
    # superseded numbers. Provenance is per-run, so the answer must say which.
    candidates = sorted(
        Path("runs").glob("*"), key=lambda d: d.stat().st_mtime, reverse=True
    )
    for run_dir in candidates:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = Manifest.load(manifest_path)
        if manifest.tasks and manifest.tasks[0].spec_id != spec.spec_id:
            continue
        rows = collect_results(manifest, Path(site.project_root) / "results")
        if not rows:
            continue
        references = references_from_spec(spec)
        comparisons = compare_to_reference(rows, references, tuple(references))
        return {
            "spec_id": spec_id,
            "run_dir": str(run_dir),
            "is_most_recent_run": True,
            "other_runs_for_this_spec": [
                str(d) for d in candidates
                if d != run_dir and (d / "manifest.json").exists()
            ][:5],
            "sweep_points_collected": len(rows),
            "comparisons": [
                {
                    "observable": c["observable"],
                    "paper_reported": c["reference"],
                    "litbench_computed": round(c["computed_mean"], 4),
                    "deviation_pct": round(c["deviation_pct"], 2),
                    "protocol_bound_pct": round(c["protocol_bound_pct"], 2),
                    "verdict": c["verdict"],
                }
                for c in comparisons
            ],
            "attribution_note": (
                "`informative` means the deviation exceeds litbench's own protocol "
                "uncertainty. It does NOT mean model error: the extraction bound needs "
                "M4's gold set, so the model/extraction split is `indeterminate`."
            ),
        }
    return {"spec_id": spec_id, "results": None, "note": "this spec has not been run"}


def estimate_cost(spec_id: str, n_potentials: int = 1) -> dict[str, Any]:
    """What running this spec would cost on an MI250X GCD."""
    from litbench.assist import FIRST_POINT_SECONDS, MARGINAL_POINT_SECONDS, assess

    spec, _ = _load(spec_id)
    registry, site = _registry()
    a = assess(spec, site=site, registry=registry)
    seconds = a.gcd_seconds(n_potentials)
    return {
        "spec_id": spec_id,
        "sweep_points": a.grid_points,
        "n_potentials": n_potentials,
        "gcd_seconds": round(seconds, 1),
        "gcd_minutes": round(seconds / 60, 2),
        "basis": (
            f"measured: {FIRST_POINT_SECONDS}s for the first point in a batch "
            f"(model load), {MARGINAL_POINT_SECONDS}s each after"
        ),
    }


TOOLS: dict[str, Callable[..., dict]] = {
    "list_specs": list_specs,
    "list_potentials": list_potentials,
    "assess_spec": assess_spec,
    "check_functional_match": check_functional_match,
    "resolve_structure": resolve_structure,
    "read_results": read_results,
    "estimate_cost": estimate_cost,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_specs",
            "description": "List every benchmark spec available, with its material, workflow and paper.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_potentials",
            "description": (
                "List the machine-learned potentials available and whether each has "
                "passed the ROCm correctness gate. Use before discussing which model to run."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assess_spec",
            "description": (
                "The full check on one paper: whether it can be benchmarked, which "
                "fields it states, which protocol parameters litbench must choose, what "
                "it would cost, and every blocker with its fix. Use this for any "
                "'can we run X' or 'what is wrong with X' question."
            ),
            "parameters": {
                "type": "object",
                "properties": {"spec_id": {"type": "string"}},
                "required": ["spec_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_functional_match",
            "description": (
                "Whether a paper's DFT functional is comparable to what a potential was "
                "trained on. Comparing across functional families measures the functional, "
                "not the model."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spec_id": {"type": "string"},
                    "potential_name": {"type": "string"},
                },
                "required": ["spec_id", "potential_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_structure",
            "description": (
                "Look a crystal structure up in the OPTIMADE databases by formula, and "
                "optionally space group and lattice constant. Refuses when the databases "
                "hold several distinct structures matching the query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "formula": {"type": "string", "description": "e.g. Si, NaCl, SrTiO3"},
                    "spacegroup": {"type": "integer", "description": "1-230"},
                    "lattice_a": {"type": "number", "description": "conventional cell a, in angstrom"},
                },
                "required": ["formula"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_results",
            "description": (
                "Scored results for a spec that has been run: what the paper reported, "
                "what litbench computed, the deviation, and the verdict."
            ),
            "parameters": {
                "type": "object",
                "properties": {"spec_id": {"type": "string"}},
                "required": ["spec_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_cost",
            "description": "What running a spec would cost in GPU-seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "spec_id": {"type": "string"},
                    "n_potentials": {"type": "integer"},
                },
                "required": ["spec_id"],
            },
        },
    },
]


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run one tool. Errors come back as data so the model can report them
    rather than the loop dying on a bad argument."""
    function = TOOLS.get(name)
    if function is None:
        return {"error": f"no such tool '{name}'; available: {sorted(TOOLS)}"}
    try:
        return function(**arguments)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _post_with_retry(
    body: bytes, key: str, base_url: str, attempts: int = 4, timeout: float = 300.0
) -> dict[str, Any]:
    """POST one completion, retrying the errors that are the service warming up
    rather than the request being wrong.

    Measured: a mid-conversation **502 Bad Gateway** ended a working session
    after two good turns. Aitta runs models on LUMI nodes that sleep and wake,
    and 429/500/502/503/504 all mean "ask again", not "you asked wrong". A chat
    that dies on the third turn is not usable no matter how good the answers
    are, so the retry lives here and not only in `agents/llm.py`.
    """
    import time
    import urllib.error
    import urllib.request

    from litbench.agents.llm import LLMError

    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts:
                raise LLMError(f"HTTP {exc.code} from Aitta: {exc.read()[:200]}") from exc
        except TimeoutError as exc:
            last = exc
            if attempt == attempts:
                raise LLMError("Aitta timed out") from exc
        time.sleep(min(30.0, 5.0 * attempt))
    raise LLMError(f"Aitta unreachable after {attempts} attempts: {last}")


def chat_once(
    messages: list[dict[str, Any]],
    model: str,
    on_tool: Optional[Callable[[str, dict], None]] = None,
    max_rounds: int = 6,
) -> tuple[str, list[dict[str, Any]]]:
    """One user turn: let the model call tools until it has an answer.

    `max_rounds` bounds the loop rather than trusting the model to stop. A
    model that keeps calling tools forever is a hung terminal, and the failure
    should be visible rather than silent.
    """
    import os
    import time
    import urllib.error
    import urllib.request

    from litbench.agents.llm import AITTA_BASE_URL, LLMError, resolve

    config = resolve(model)
    key = os.environ.get(config.api_key_env)
    if not key:
        raise LLMError(f"{config.api_key_env} is not set (control plane only, S5.1)")

    for _ in range(max_rounds):
        body = json.dumps({
            "model": config.model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "max_tokens": 1200,
            "temperature": 0.0,
            "chat_template_kwargs": config.chat_template_kwargs,
        }).encode()
        payload = _post_with_retry(body, key, AITTA_BASE_URL)

        message = payload["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        messages.append({
            "role": "assistant",
            "content": message.get("content") or "",
            **({"tool_calls": calls} if calls else {}),
        })

        if not calls:
            return (message.get("content") or "").strip(), messages

        for call in calls:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if on_tool:
                on_tool(name, arguments)
            result = call_tool(name, arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, default=str)[:12000],
            })

    return (
        "I kept calling tools without reaching an answer — stopping rather than "
        "looping. Try asking something narrower.",
        messages,
    )
