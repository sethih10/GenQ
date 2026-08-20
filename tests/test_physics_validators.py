from litbench.schema.observables import ObservableRecord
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
from litbench.validate.physics import Severity, run_physics_validators


def _spec(method=None, observables=None, spacegroup=227) -> BenchmarkSpec:
    return BenchmarkSpec(
        spec_id="test-spec",
        paper=PaperMeta(),
        system=System(
            formula="Si",
            spacegroup=Field.stated(spacegroup),
            structure_source=StructureSource(kind="prototype_generated", n_atoms=2),
        ),
        method=method or MethodBlock(functional=Field.stated("PBE")),
        protocol=ProtocolBlock(workflow="equation_of_state"),
        observables=observables or [],
    )


def test_clean_spec_has_no_issues():
    spec = _spec(
        method=MethodBlock(
            functional=Field.stated("PBE"),
            cutoff=Field.stated(500.0, unit="eV"),
            kpoints=Field.stated(0.3, unit="1/angstrom"),
        )
    )
    issues = run_physics_validators(spec)
    assert issues == []


def test_low_kpoint_density_flagged():
    spec = _spec(method=MethodBlock(functional=Field.stated("PBE"), kpoints=Field.stated(0.05, unit="1/angstrom")))
    issues = run_physics_validators(spec)
    assert any("kpoints" in i.field for i in issues)


def test_low_cutoff_flagged():
    spec = _spec(method=MethodBlock(functional=Field.stated("PBE"), cutoff=Field.stated(100.0, unit="eV")))
    issues = run_physics_validators(spec)
    assert any("cutoff" in i.field for i in issues)


def test_invalid_spacegroup_is_an_error():
    spec = _spec(spacegroup=999)
    issues = run_physics_validators(spec)
    errors = [i for i in issues if i.severity == Severity.ERROR]
    assert any("spacegroup" in i.field for i in errors)


def test_bad_unit_on_observable_is_an_error():
    spec = _spec(
        observables=[
            ObservableRecord(name="B0", value=100.0, unit="not-a-real-unit", source=SourceTag.STATED)
        ]
    )
    issues = run_physics_validators(spec)
    errors = [i for i in issues if i.severity == Severity.ERROR]
    assert any("observables.B0" in i.field for i in errors)


def test_implausible_formation_energy_flagged():
    spec = _spec(
        observables=[
            ObservableRecord(
                name="formation_energy_per_atom", value=42.0, unit="eV", source=SourceTag.STATED
            )
        ]
    )
    issues = run_physics_validators(spec)
    assert any("formation_energy" in i.field for i in issues)
