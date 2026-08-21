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


# PLAN.md S4.1's table for the EOS row: the settings that must be matched are
# the volume range and the fit form, plus the relaxation settings that decide
# whether the cell keeps its symmetry. All of them are litbench's choice when
# the paper is silent, so all of them are sweep axes -- see S4.4: "For every
# field that is missing or inferred, run the calculation across the plausible
# range of that field and record the spread."
_EOS_AXES = {
    "n_volume_points",
    "volume_range_pct",
    # Whether "+/-6%" is a volume window or a linear-strain one. Papers state
    # the first, matcalc/ASE implement the second, and the two differ by
    # +6.00%/-6.00% against +6.00%/-5.77%. litbench chooses when the paper is
    # silent, so it is an axis like any other.
    "eos_scan_symmetry",
    "eos_fit_form",
    "fmax",
    "relax_structure",
    "allow_shape_change",
}


def test_fully_unstated_protocol_uses_all_defaults():
    lock = lock_protocol(_spec())
    assert lock.params["n_volume_points"].value == 7
    assert lock.params["n_volume_points"].chosen_by == ChosenBy.LITBENCH_DEFAULT
    assert set(lock.sweep_axes()) == _EOS_AXES


def test_every_sweep_axis_has_a_registered_range():
    """A param litbench chose but cannot sweep is a silent default with extra
    steps: `sweep_axes()` would name it and `build_sweep_grid` would raise.
    Guards every workflow, so adding a default without a range fails here
    rather than at submission time."""
    from litbench.compile.protocol import _DEFAULTS_BY_WORKFLOW, SWEEP_RANGES

    for workflow, defaults in _DEFAULTS_BY_WORKFLOW.items():
        ranges = SWEEP_RANGES.get(workflow, {})
        missing = sorted(set(defaults) - set(ranges))
        assert not missing, f"{workflow} defaults {missing} have no SWEEP_RANGES entry"


def test_paper_stated_param_overrides_default():
    lock = lock_protocol(_spec(protocol_params={"n_volume_points": Field.stated(11)}))
    assert lock.params["n_volume_points"].value == 11
    assert lock.params["n_volume_points"].chosen_by == ChosenBy.PAPER
    assert "n_volume_points" not in lock.sweep_axes()


def test_fully_stated_protocol_has_no_sweep_axes():
    """PLAN.md S10 step 5: when the paper specifies everything, "the grid
    collapses to a single point and that is a *good outcome*"."""
    lock = lock_protocol(
        _spec(
            protocol_params={
                "n_volume_points": Field.stated(7),
                "volume_range_pct": Field.stated(6),
                "eos_fit_form": Field.stated("birch_murnaghan"),
                "eos_scan_symmetry": Field.stated("volume"),
                "fmax": Field.stated(0.01),
                "relax_structure": Field.stated(True),
                "allow_shape_change": Field.stated(False),
            }
        )
    )
    assert lock.sweep_axes() == []


def test_elastic_and_phonon_protocols_are_lockable():
    """PLAN.md S4.1 names strain magnitude and supercell size as settings that
    move the answer by ~the model error. Before these were lockable, an
    elastic or phonon spec reported itself fully specified while litbench had
    chosen both -- understating S4.6's protocol bound."""
    for workflow, expected in (
        ("elastic", {"norm_strain_magnitude", "shear_strain_magnitude", "fmax", "relax_structure"}),
        ("phonon", {"supercell_size", "atom_disp", "fmax", "relax_structure"}),
    ):
        spec = _spec()
        spec.protocol.workflow = workflow
        lock = lock_protocol(spec)
        assert set(lock.sweep_axes()) == expected, workflow
