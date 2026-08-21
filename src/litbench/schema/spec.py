"""BenchmarkSpec: the schema PLAN.md S0 calls the critical design decision.

There is no bare-float field type here (PLAN.md S8, S2 M2). Every numeric or
categorical fact extracted from a paper is a `Field[T]`: a value, its unit, a
`SourceTag` saying how sure we are of it, and an evidence span. `Optional`
means "this field is genuinely missing", which is a real state that must
propagate to the report -- never a `None` silently defaulted away.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

T = TypeVar("T")

_VERIFY_SENTINEL = "<VERIFY>"


class SourceTag(str, Enum):
    """How a Field's value came to be known. Never a plain bool 'confident'."""

    STATED = "stated"
    INFERRED_FROM_REF = "inferred_from_ref"
    INFERRED_FROM_CONVENTION = "inferred_from_convention"
    NOT_APPLICABLE = "not_applicable"
    MISSING = "missing"


class Outcome(str, Enum):
    """PLAN.md S4.3 / S7 M5: the four-way top-level classification of a spec."""

    RESOLVED = "resolved"
    UNDERSPECIFIED = "underspecified"
    OUT_OF_SCOPE = "out_of_scope"
    FUNCTIONAL_OUT_OF_DISTRIBUTION = "functional_out_of_distribution"


class Field(BaseModel, Generic[T]):
    """The one and only way a value enters a BenchmarkSpec.

    `source=missing` forces `value=None`: a plausible default is, per
    PLAN.md S8, "the single most dangerous thing this codebase can do".
    `source=not_applicable` also allows `value=None` (e.g. a plane-wave
    cutoff on an all-electron calculation -- see the S10 worked example).
    Every other source requires a value to actually be present.
    """

    model_config = ConfigDict(frozen=False)

    value: Optional[T] = None
    unit: Optional[str] = None
    source: SourceTag = SourceTag.MISSING
    evidence: Optional[str] = None
    note: Optional[str] = None
    confidence: float = 0.0

    @model_validator(mode="after")
    def _value_matches_source(self) -> "Field[T]":
        if self.source in (SourceTag.MISSING,) and self.value is not None:
            raise ValueError(
                "source=missing but value is set -- this is a silent default, "
                "forbidden by PLAN.md S8 ('never default silently')"
            )
        if (
            self.source not in (SourceTag.MISSING, SourceTag.NOT_APPLICABLE)
            and self.value is None
        ):
            raise ValueError(f"source={self.source.value} requires a value")
        if isinstance(self.value, str) and _VERIFY_SENTINEL in self.value:
            raise ValueError(
                f"a literal '{_VERIFY_SENTINEL}' reached a Field -- PLAN.md S10: "
                "'if a <VERIFY> silently becomes a number somewhere in this "
                "pipeline, that is the exact failure mode this whole project "
                "exists to prevent'"
            )
        return self

    def is_missing(self) -> bool:
        return self.source is SourceTag.MISSING

    @classmethod
    def missing(cls) -> "Field[T]":
        return cls(source=SourceTag.MISSING)

    @classmethod
    def stated(cls, value: T, unit: Optional[str] = None, evidence: str = "") -> "Field[T]":
        return cls(value=value, unit=unit, source=SourceTag.STATED, evidence=evidence)


class StructureSource(BaseModel):
    """PLAN.md S7 M1/M3: how the structure was, or can be, resolved."""

    kind: Literal[
        "cif_in_si",
        "database_id",
        "composition_spacegroup_lattice",
        "prototype_generated",
        "unresolvable",
    ]
    resolver: Optional[str] = None
    database_id: Optional[str] = None
    cif_path: Optional[str] = None
    n_atoms: Optional[int] = None


class LatticeInput(BaseModel):
    """The cell the paper says its calculation *used*, as opposed to the cell
    it *reports as a result*.

    This distinction is the schema decision that PLAN.md S7 M2's last
    validator ("stated spacegroup consistent with stated lattice
    parameters") was waiting on, and it is a real one rather than
    bookkeeping. A paper can state an input cell it took from an earlier
    experiment, relax it, and report a different one; checking a spacegroup
    against the *reported* cell would then flag a relaxation as an
    inconsistency. Reported cells stay where they belong -- in
    `observables`, as `lattice_a` and friends, scored against what we
    compute. Nothing here is ever scored.

    Every field is a `Field[float]`, so "the paper gave a and c but not the
    angles" is representable, which for a hexagonal cell is the common case.
    """

    a: Field[float] = Field.missing()
    b: Field[float] = Field.missing()
    c: Field[float] = Field.missing()
    alpha: Field[float] = Field.missing()
    beta: Field[float] = Field.missing()
    gamma: Field[float] = Field.missing()


class System(BaseModel):
    formula: str
    prototype: Optional[str] = None
    spacegroup: Field[int] = Field.missing()
    structure_source: StructureSource
    lattice: LatticeInput = LatticeInput()


class MethodBlock(BaseModel):
    """PLAN.md S10 worked example, `method:` block."""

    code: Field[str] = Field.missing()
    functional: Field[str] = Field.missing()
    all_electron: Field[bool] = Field.missing()
    cutoff: Field[float] = Field.missing()
    kpoints: Field[float] = Field.missing()  # canonical unit: 1/angstrom (density)
    smearing: Field[float] = Field.missing()
    hubbard_u: Field[float] = Field.missing()

    @model_validator(mode="after")
    def _hubbard_u_requires_plus_u_functional(self) -> "MethodBlock":
        # Deterministic physics check (PLAN.md S7 M2): U present but functional
        # recorded as plain PBE is a contradiction, not something to guess past.
        #
        # The trigger is a U *value*, not a non-missing tag. `not_applicable`
        # means "this paper used no +U", which is an assertion the annotator is
        # entitled to make and which carries `value=None` -- treating it as a
        # contradiction made the honest annotation impossible to write and
        # pushed the annotator toward `missing`, i.e. toward recording less
        # than the paper actually said. Found writing gold/papers/
        # ekuma2012-srtio3.md, which states plainly that no +U was used.
        if self.hubbard_u.value is not None and self.functional.value is not None:
            functional = str(self.functional.value).upper()
            if "+U" not in functional and "HUBBARD" not in functional:
                raise ValueError(
                    f"hubbard_u is set (source={self.hubbard_u.source.value}) but "
                    f"functional='{self.functional.value}' does not indicate +U -- "
                    "contradiction (PLAN.md S7 M2)"
                )
        return self


class ProtocolBlock(BaseModel):
    """Workflow selection plus its parameters.

    Kept deliberately open (`params`) because each workflow (EOS, elastic,
    phonon, ...) has a different parameter set -- see PLAN.md S4.1's table.
    `compile/protocol.py` is what turns this into a fully-resolved
    `ProtocolLock` with `chosen_by` tags; that is a distinct, later step from
    extraction and deliberately not folded into this schema.
    """

    workflow: Literal["equation_of_state", "elastic", "phonon", "out_of_scope"]
    params: dict[str, Field[Any]] = {}


class PaperMeta(BaseModel):
    doi: Optional[str] = None
    arxiv: Optional[str] = None
    license: Optional[str] = None
    target: Optional[str] = None


class Provenance(BaseModel):
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None  # ISO 8601 date
    code_git_sha: Optional[str] = None


class BenchmarkSpec(BaseModel):
    """PLAN.md S0: must deserialise into an ASE Atoms + calculator config +
    a list of (observable, value, uncertainty, unit) tuples, or the
    extraction failed. There is no 'looks about right' state."""

    spec_id: str
    paper: PaperMeta
    system: System
    method: MethodBlock
    protocol: ProtocolBlock
    observables: list["ObservableRecord"] = []  # noqa: F821  (forward ref, see below)
    confidence: float = 0.0
    outcome: Optional[Outcome] = None
    provenance: Provenance = Provenance()

    def can_be_approved(self) -> bool:
        """PLAN.md S10: 'a spec containing <VERIFY> cannot be approved.'

        Field already refuses literal <VERIFY> values at construction time,
        so by the time an instance exists this is really 'no field is
        missing that the workflow actually requires'. Review gate logic
        (litbench review) is the caller of this; see cli.py.
        """
        return not self._has_missing_required_fields()

    def _has_missing_required_fields(self) -> bool:
        if self.system.spacegroup.is_missing():
            return True
        if self.method.functional.is_missing():
            return True
        return False


from litbench.schema.observables import ObservableRecord  # noqa: E402

BenchmarkSpec.model_rebuild()
