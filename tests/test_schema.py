import pytest
from pydantic import ValidationError

from litbench.schema.spec import (
    BenchmarkSpec,
    Field,
    MethodBlock,
    PaperMeta,
    ProtocolBlock,
    SourceTag,
    StructureSource,
    System,
)


def _minimal_spec(**overrides) -> BenchmarkSpec:
    defaults = dict(
        spec_id="test-spec",
        paper=PaperMeta(doi="10.1000/test"),
        system=System(
            formula="Si",
            spacegroup=Field.stated(227, evidence="main text"),
            structure_source=StructureSource(kind="prototype_generated", n_atoms=2),
        ),
        method=MethodBlock(functional=Field.stated("PBE", evidence="abstract")),
        protocol=ProtocolBlock(workflow="equation_of_state"),
    )
    defaults.update(overrides)
    return BenchmarkSpec(**defaults)


def test_missing_field_forbids_a_value():
    with pytest.raises(ValidationError):
        Field(value=227, source=SourceTag.MISSING)


def test_stated_field_requires_a_value():
    with pytest.raises(ValidationError):
        Field(source=SourceTag.STATED)  # no value


def test_not_applicable_allows_no_value():
    f = Field(source=SourceTag.NOT_APPLICABLE, note="all-electron; no cutoff")
    assert f.value is None


def test_verify_sentinel_is_rejected():
    with pytest.raises(ValidationError):
        Field(value="<VERIFY>", source=SourceTag.STATED)


def test_minimal_spec_constructs_and_can_be_approved():
    spec = _minimal_spec()
    assert spec.can_be_approved()


def test_missing_spacegroup_blocks_approval():
    spec = _minimal_spec(
        system=System(
            formula="Si",
            structure_source=StructureSource(kind="prototype_generated", n_atoms=2),
        )
    )
    assert not spec.can_be_approved()


def test_hubbard_u_without_plus_u_functional_is_a_contradiction():
    with pytest.raises(ValidationError):
        MethodBlock(
            functional=Field.stated("PBE"),
            hubbard_u=Field.stated(4.0, unit="eV"),
        )


def test_hubbard_u_with_plus_u_functional_is_fine():
    mb = MethodBlock(
        functional=Field.stated("PBE+U"),
        hubbard_u=Field.stated(4.0, unit="eV"),
    )
    assert mb.hubbard_u.value == 4.0
