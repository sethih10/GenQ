"""Prompts for AGENT 1. Kept beside the agent, not in `extract/`, per
NOTES/agent-layout.md: iterating on a prompt must not touch pipeline code.

The prompt's whole job is to make `missing` an attractive answer. Every
instinct a helpful model has -- infer, complete, give the usual value -- is
the failure PLAN.md S8 calls "the single most dangerous thing this codebase
can do", because S7 M6's deliverable is a *count of missing fields*. A model
that helpfully fills in 400 eV because papers usually say 400 eV does not
produce a slightly-wrong benchmark; it produces a fabricated measurement of
literature completeness.
"""

SYSTEM = (
    "You extract computational method parameters from materials science papers. "
    "You are precise, literal, and you never guess. If a paper does not state "
    "something, saying so is the correct and valued answer."
)

# The four SourceTag values a field can carry, described in the paper's own
# terms rather than the schema's, because the model is reading a paper.
_SOURCE_RULES = """
For every field, choose exactly one `source`:

- "stated"      : the paper gives this value explicitly. Quote it in `evidence`.
- "inferred_from_ref" : the paper defers to another work ("computational
                  details follow Ref. 17"). Put the deferring sentence in
                  `evidence` and leave `value` null.
- "not_applicable" : the field cannot apply to this kind of calculation. An
                  all-electron or Gaussian-basis calculation has no plane-wave
                  cutoff; a calculation with no Hubbard U has no U value.
- "missing"     : the paper simply does not say. Leave `value` null.

"missing" is a correct, useful answer. Do NOT fill in a typical or reasonable
value. Do NOT infer a value from what similar papers usually do. If you are
not certain the paper states it, the answer is "missing".
"""

_EVIDENCE_RULES = """
`evidence` must be a VERBATIM span copied from the text I gave you -- the exact
characters, not a paraphrase, not a summary, not reconstructed from memory.
It is checked against the source and the field is rejected if it does not
match. For "missing", set evidence to null.
"""

METHOD_FIELDS = """
Fields to extract:

- "code"        : the software used (VASP, Quantum ESPRESSO, WIEN2k, CASTEP...).
                  The *program*, not the method or the basis set.
- "functional"  : the exchange-correlation functional, AS NAMED BY THE PAPER.
                  Copy their words. If they write only "GGA" or "LDA" without
                  saying which parameterisation, the value is exactly "GGA" or
                  "LDA" -- do not expand it to PBE. If they cite authors
                  ("the functional of Perdew and Wang"), copy that.
- "cutoff"      : plane-wave kinetic-energy cutoff, in eV. If the paper gives
                  Ry or Ha, convert and say so in evidence. Not applicable for
                  all-electron / LCAO / Gaussian-basis calculations.
- "kpoints"     : k-point sampling exactly as stated (e.g. "8x8x8
                  Monkhorst-Pack", "56 special k points in the IBZ"). Copy the
                  paper's own form; do not convert it to a density.
- "smearing"    : smearing width in eV, if stated.
- "hubbard_u"   : the Hubbard U in eV, if a +U calculation. If the paper says
                  no U was used, that is "not_applicable".
- "all_electron": true/false, if the paper says which.
"""

SYSTEM_FIELDS = """
Also extract, about the material studied:

- "formula"     : the chemical formula of the system whose properties are
                  reported (e.g. "SrTiO3", "Si").
- "spacegroup"  : the space group NUMBER (1-230) if stated or if the paper
                  names the symbol (Pm-3m = 221, Fd-3m = 227, Fm-3m = 225).
                  If the paper only says "cubic" without a space group, that
                  is "missing" -- "cubic" names a crystal system, not a group.
"""

OBSERVABLE_FIELDS = """
Also extract any of these RESULTS the paper reports for that system, from the
text or tables. These are the paper's own computed values:

- "lattice_a"   : equilibrium lattice constant, in angstrom.
- "V0"          : equilibrium volume. Say in evidence whether it is per atom,
                  per formula unit, or per cell -- do not convert.
- "B0"          : bulk modulus, in GPa.
- "B1"          : pressure derivative of the bulk modulus (dimensionless).
- "eos_fit_form": which equation of state was fitted, if any ("Birch-Murnaghan",
                  "Murnaghan", "Vinet"). These are different fits; copy theirs.

Report only values the paper presents as ITS OWN result. A number quoted from
experiment or from another paper for comparison is NOT the paper's result --
omit it. If the paper reports a value at more than one condition, take the
equilibrium / ground-state one and say so in evidence.
"""


_SHAPE = """
Reply with ONLY a JSON object, no prose before or after. Include every field
named above -- omit nothing, and use "missing" where the paper is silent.
"""


_ENVELOPE = """Reply with ONLY a JSON object, no prose before or after. Every
field named above must appear; use "missing" where the paper is silent."""


def method_prompt(text: str) -> str:
    """Call 1: method fields + the system, from the methods section."""
    return f"""Read this excerpt from a materials science paper and extract the
computational method parameters and the material studied.

{_SOURCE_RULES}
{_EVIDENCE_RULES}
{METHOD_FIELDS}
{SYSTEM_FIELDS}

{_ENVELOPE} Shape:

{{
  "method": {{
    "code":       {{"value": "VASP", "source": "stated", "evidence": "calculations were performed using VASP"}},
    "functional": {{"value": null, "source": "missing", "evidence": null}}
  }},
  "system": {{
    "formula":    {{"value": "SrTiO3", "source": "stated", "evidence": "..."}},
    "spacegroup": {{"value": 221, "source": "stated", "evidence": "..."}}
  }}
}}

--- PAPER TEXT BEGINS ---
{text}
--- PAPER TEXT ENDS ---
"""


def observable_prompt(text: str) -> str:
    """Call 2: reported values, from the abstract and results.

    A separate call, not a longer one. Two reasons, and the first is not a
    design preference:

    1. **Aitta's gateway caps request duration.** A single 24k-character
       prompt with a 12k-token budget returned HTTP 504 from the proxy on
       every retry -- the model was still working, the gateway gave up. Two
       smaller calls each finish comfortably inside it.
    2. Method fields and reported values live in *different* parts of a
       paper -- results are previewed in the abstract, methods are in section
       II -- so sending one where the other belongs is how a stated value gets
       reported `missing`.
    """
    return f"""Read this excerpt from a materials science paper and extract the
numerical RESULTS it reports.

{_SOURCE_RULES}
{_EVIDENCE_RULES}
{OBSERVABLE_FIELDS}

{_ENVELOPE} Shape:

{{
  "observables": {{
    "B0":           {{"value": 183.0, "unit": "GPa", "source": "stated", "evidence": "..."}},
    "lattice_a":    {{"value": null, "unit": "angstrom", "source": "missing", "evidence": null}},
    "eos_fit_form": {{"value": "Murnaghan", "source": "stated", "evidence": "..."}}
  }}
}}

--- PAPER TEXT BEGINS ---
{text}
--- PAPER TEXT ENDS ---
"""
