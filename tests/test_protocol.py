from litbench.compile.protocol import ChosenBy, lock_protocol
from litbench.schema.spec import BenchmarkSpec, Field, MethodBlock, PaperMeta, ProtocolBlock, StructureSource, System


def _spec(protocol_params=None) -> BenchmarkSpec:
    return BenchmarkSpec(
        spec_id="test",
        paper=PaperMeta(),
        system=System(
            formula="Si",
            spacegroup=Field.stated(227),
            structure_source=StructureSource(kind="prototype_generated", n_atoms=2),
        ),
        method=MethodBlock(functional=Field.stated("PBE")),
        protocol=ProtocolBlock(workflow="equation_of_state", params=protocol_params or {}),
    )


def test_fully_unstated_protocol_uses_all_defaults():
    lock = lock_protocol(_spec())
    assert lock.params["n_volume_points"].value == 7
    assert lock.params["n_volume_points"].chosen_by == ChosenBy.LITBENCH_DEFAULT
    assert set(lock.sweep_axes()) == {"n_volume_points", "volume_range_pct", "eos_fit_form"}


def test_paper_stated_param_overrides_default():
    lock = lock_protocol(_spec(protocol_params={"n_volume_points": Field.stated(11)}))
    assert lock.params["n_volume_points"].value == 11
    assert lock.params["n_volume_points"].chosen_by == ChosenBy.PAPER
    assert "n_volume_points" not in lock.sweep_axes()


def test_fully_stated_protocol_has_no_sweep_axes():
    lock = lock_protocol(
        _spec(
            protocol_params={
                "n_volume_points": Field.stated(7),
                "volume_range_pct": Field.stated(6),
                "eos_fit_form": Field.stated("birch_murnaghan"),
            }
        )
    )
    assert lock.sweep_axes() == []
