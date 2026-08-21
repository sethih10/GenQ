"""compile/runner.py against a real, cheap calculator.

These run on the control plane with ASE's built-in EMT, which needs no torch,
no weights and no GPU. That matters more than it sounds: the 160x elastic-unit
bug and the fabricated phonon displacement both survived a LUMI container
build, a passing ROCm gate and a real GPU run, and both fall out of a
two-second EMT test. Anything in this module that can be checked without an
MLIP should be checked here rather than on an allocation.

EMT is a toy potential -- its numbers are not physics we report. What is being
tested is that the numbers come out in the units we claim, in the shape we
claim, with the knobs we say we used.
"""

from __future__ import annotations

import pytest

pytest.importorskip("matcalc")
pytest.importorskip("ase")

from ase.calculators.emt import EMT  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402

from litbench.compile.runner import (  # noqa: E402
    WorkflowError,
    achieved_volume_ratios,
    checked_kwargs,
    energy_volume_curve,
    volume_ratios,
    run_elastic,
    run_equation_of_state,
    run_workflow,
    volume_range_pct_to_linear_strain,
)


def _cu_fcc() -> Structure:
    """Conventional 4-atom fcc Cu at its EMT equilibrium-ish lattice constant."""
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])


# --- units, the thing that actually went wrong -----------------------------


def test_elastic_constants_come_out_in_GPa_not_eV_per_angstrom_cubed():
    """The regression for the critical bug.

    matcalc's ElasticityCalc defaults to units_GPa=False, so without the
    explicit flag C11 comes back around 1.0 (eV/A^3) while labelled "GPa" --
    a factor of ~160.2. Copper's C11 is ~170 GPa; EMT reproduces that order.
    A magnitude assertion catches the unit error where an exact-value
    assertion would just be brittle.
    """
    result = run_elastic(_cu_fcc(), EMT(), params={"relax_structure": False})
    c11 = result.observables["C11"].value
    assert result.observables["C11"].unit == "GPa"
    assert 50.0 < c11 < 500.0, f"C11={c11} is not a plausible GPa value for Cu"
    # And the diagnostics must not disagree with the observables about units.
    assert 10.0 < result.diagnostics["bulk_modulus_vrh_GPa"] < 500.0


def test_run_elastic_refuses_to_emit_GPa_labels_without_units_GPa():
    with pytest.raises(WorkflowError, match="units_GPa"):
        run_elastic(_cu_fcc(), EMT(), params={"units_GPa": False})


def test_eos_reports_V0_per_atom_not_per_cell():
    """PLAN.md S8's eV/atom-vs-eV/f.u. trap, in volume form. A 4-atom
    conventional cell of Cu has V0 ~46 A^3; per atom that is ~11.6."""
    result = run_equation_of_state(
        _cu_fcc(), EMT(), params={"n_volume_points": 5, "relax_structure": False}
    )
    v0 = result.observables["V0"]
    assert v0.unit == "angstrom ** 3 / atom"
    assert 8.0 < v0.value < 20.0, f"V0={v0.value} looks per-cell, not per-atom"
    assert result.diagnostics["n_atoms"] == 4


def test_our_scan_reproduces_matcalcs_eos_curve_in_linear_strain_mode():
    """litbench drives the E(V) scan itself so it can hit a *stated* volume
    window (S4.1). That reimplementation is only trustworthy if, asked for
    matcalc's own window, it reproduces matcalc's own curve -- so this is the
    load-bearing test for the whole EOS path.

    `relax_structure=False` on both sides: with relaxation on, matcalc
    warm-starts the expansion half from the previous point and we do not (see
    `energy_volume_curve`), so the curves are allowed to differ there.
    """
    from matcalc import EOSCalc

    structure = _cu_fcc()
    n_points = 5

    theirs = EOSCalc(
        EMT(),
        n_points=n_points,
        max_abs_strain=volume_range_pct_to_linear_strain(6.0),
        relax_structure=False,
        allow_shape_change=False,
        r2_min=-1.0,
    ).calc(structure)
    their_volumes = sorted(theirs["eos"]["volumes"])

    our_volumes, our_energies, _ = energy_volume_curve(
        structure,
        EMT(),
        volume_ratios(6.0, n_points, "linear_strain"),
        relax_structure=False,
        allow_shape_change=False,
    )
    their_energies = [
        e for _, e in sorted(zip(theirs["eos"]["volumes"], theirs["eos"]["energies"]))
    ]
    for ours, theirs_v in zip(sorted(our_volumes), their_volumes):
        assert abs(ours - theirs_v) / theirs_v < 1e-9
    for ours, theirs_e in zip(
        [e for _, e in sorted(zip(our_volumes, our_energies))], their_energies
    ):
        assert abs(ours - theirs_e) < 1e-9


def test_volume_symmetric_scan_hits_the_stated_window_exactly():
    """The defect this fixes: a paper says "+/-6% in volume" and matcalc gives
    +6.00%/-5.77%, so the stated setting was never actually matched (S4.1)."""
    result = run_equation_of_state(
        _cu_fcc(),
        EMT(),
        params={"n_volume_points": 5, "relax_structure": False, "eos_scan_symmetry": "volume"},
    )
    achieved = result.diagnostics["achieved_volume_ratios"]
    assert abs(max(achieved) - 1.06) < 1e-9
    assert abs(min(achieved) - 0.94) < 1e-9
    assert result.params_used["eos_scan_symmetry"] == "volume"


def test_scan_symmetry_is_recorded_and_the_two_modes_differ():
    """Both windows are legitimate -- one matches a stated volume range, the
    other matches what a matcalc/ASE-based paper actually did. What is not
    legitimate is running one and recording the other."""
    volume = run_equation_of_state(
        _cu_fcc(),
        EMT(),
        params={"n_volume_points": 5, "relax_structure": False, "eos_scan_symmetry": "volume"},
    )
    strain = run_equation_of_state(
        _cu_fcc(),
        EMT(),
        params={
            "n_volume_points": 5,
            "relax_structure": False,
            "eos_scan_symmetry": "linear_strain",
        },
    )
    assert min(volume.diagnostics["achieved_volume_ratios"]) < min(
        strain.diagnostics["achieved_volume_ratios"]
    )
    assert strain.diagnostics["eos_scan_symmetry"] == "linear_strain"


def test_unknown_scan_symmetry_is_refused():
    with pytest.raises(WorkflowError, match="eos_scan_symmetry"):
        volume_ratios(6.0, 7, "symmetric_in_vibes")


def test_eos_scan_is_path_independent():
    """S5.4 wants a re-run to be a no-op and S4.4 measures protocol spread by
    re-running with one knob moved; a curve that depends on the order the
    volumes were visited puts noise into both."""
    first = run_equation_of_state(
        _cu_fcc(), EMT(), params={"n_volume_points": 5, "relax_structure": False}
    )
    second = run_equation_of_state(
        _cu_fcc(), EMT(), params={"n_volume_points": 5, "relax_structure": False}
    )
    assert first.diagnostics["eos_energies_eV"] == second.diagnostics["eos_energies_eV"]


def test_eos_reports_its_fit_quality():
    """Replaces the old cross-check against matcalc's own Birch-Murnaghan,
    which the self-driven scan no longer gets for free. A bad R^2 is how a
    scan that wandered out of the harmonic region announces itself."""
    result = run_equation_of_state(
        _cu_fcc(), EMT(), params={"n_volume_points": 7, "relax_structure": False}
    )
    assert result.diagnostics["eos_fit_r2"] > 0.99


# --- knobs we claim to have used -------------------------------------------


def test_every_recorded_param_is_a_real_matcalc_parameter():
    """`params_used` goes straight into provenance (S5.5, "protocol params
    actually used"). A knob we record but cannot pass is a fabricated record.
    This is exactly how `displacement_distance` sat in the phonon defaults
    while matcalc's parameter was `atom_disp`."""
    from matcalc import ElasticityCalc, PhononCalc

    from litbench.compile.runner import (
        _ELASTIC_RUN_DEFAULTS,
        _EOS_RUN_DEFAULTS,
        _PHONON_RUN_DEFAULTS,
    )

    # litbench-level names that are deliberately translated before reaching
    # matcalc, each with the parameter it becomes.
    translated = {
        "n_volume_points",  # -> the length of our own volume_ratios list
        "volume_range_pct",  # -> the width of it
        "eos_scan_symmetry",  # -> how it is spaced
        "eos_fit_form",  # -> our own pymatgen refit
        "allow_shape_change",  # -> RelaxCalc(relax_cell=, cell_filter_kwargs=)
        # On EOSCalc this was a parameter; on our own driver it selects
        # whether the pre-relax step runs at all. Still applied, still
        # recorded, no longer a keyword.
        "relax_structure",
        "norm_strain_magnitude",  # -> norm_strains
        "shear_strain_magnitude",  # -> shear_strains
        "supercell_size",  # -> supercell_matrix
        "units_GPa",  # passed through, but also asserted in run_elastic
    }
    import inspect

    # EOS is checked against RelaxCalc, not EOSCalc: litbench drives that scan
    # itself now (so a stated volume window can actually be matched), and
    # RelaxCalc is what each point is handed to.
    from matcalc import RelaxCalc

    for cls, defaults in (
        (RelaxCalc, _EOS_RUN_DEFAULTS),
        (ElasticityCalc, _ELASTIC_RUN_DEFAULTS),
        (PhononCalc, _PHONON_RUN_DEFAULTS),
    ):
        valid = set(inspect.signature(cls.__init__).parameters)
        for key in defaults:
            assert key in valid or key in translated, (
                f"{cls.__name__} has no parameter '{key}' and it is not a "
                "documented translation -- it would be recorded in provenance "
                "but never applied"
            )


def test_checked_kwargs_rejects_an_unknown_parameter():
    from matcalc import PhononCalc

    with pytest.raises(WorkflowError, match="displacement_distance"):
        checked_kwargs(PhononCalc, {"displacement_distance": 0.01})


# --- the volume-range conversion -------------------------------------------


def test_volume_range_converts_to_linear_strain():
    # (1 + e)^3 = 1.06  =>  the + edge is exactly +6% in volume.
    e = volume_range_pct_to_linear_strain(6.0)
    assert abs((1 + e) ** 3 - 1.06) < 1e-12


def test_volume_window_is_asymmetric_and_says_so():
    """matcalc scans symmetrically in *linear* strain, so a nominal +/-6%
    volume window is really +6.00% / -5.77%. Recorded rather than papered
    over -- S4.1 makes the volume range a protocol setting that must match."""
    ratios = achieved_volume_ratios(6.0, 7)
    assert abs(max(ratios) - 1.06) < 1e-12
    assert abs(min(ratios) - 0.9423) < 1e-3
    assert min(ratios) > 0.94 - 1e-6  # short of -6%, not beyond it


def test_negative_volume_range_is_refused():
    with pytest.raises(WorkflowError):
        volume_range_pct_to_linear_strain(-1.0)


# --- dispatch ---------------------------------------------------------------


def test_unknown_workflow_names_the_known_ones():
    with pytest.raises(WorkflowError, match="molecular_dynamics"):
        run_workflow(_cu_fcc(), EMT(), workflow="molecular_dynamics")
