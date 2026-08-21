import pytest

from litbench.compile.protocol import ChosenBy, ProtocolLock, ProtocolParam
from litbench.sensitivity.sweep import build_sweep_grid


def test_no_sweep_axes_gives_single_point_grid():
    lock = ProtocolLock(
        workflow="equation_of_state",
        params={
            "n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.PAPER),
            "volume_range_pct": ProtocolParam(value=6, chosen_by=ChosenBy.PAPER),
            "eos_fit_form": ProtocolParam(value="birch_murnaghan", chosen_by=ChosenBy.PAPER),
        },
    )
    grid = build_sweep_grid(lock)
    assert len(grid) == 1
    assert grid[0]["n_volume_points"] == 7


def _all_default_lock() -> ProtocolLock:
    return ProtocolLock(
        workflow="equation_of_state",
        params={
            "n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "volume_range_pct": ProtocolParam(value=6, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "eos_fit_form": ProtocolParam(value="birch_murnaghan", chosen_by=ChosenBy.LITBENCH_DEFAULT),
        },
    )


def test_exhaustive_grid_has_expected_size():
    # 3 * 3 * 2 = 18, matching PLAN.md S10 step 5's worked example.
    assert len(build_sweep_grid(_all_default_lock(), design="grid")) == 18


def test_ofat_is_the_default_and_is_linear_in_the_axes():
    """PLAN.md S4.4 says "vary *each* missing/uncertain field ... and record
    the spread" -- one factor at a time around a baseline. S9 left the choice
    of design to the M0-C timing; 14.2 s/point made the exhaustive grid the
    expensive way to answer a question S4.6 does not ask."""
    grid = build_sweep_grid(_all_default_lock())
    # baseline + (3-1) + (3-1) + (2-1) = 6, versus 18 exhaustive.
    assert len(grid) == 6
    assert grid[0] == {
        "n_volume_points": 7,
        "volume_range_pct": 6,
        "eos_fit_form": "birch_murnaghan",
    }
    # Each non-baseline point differs from the baseline in exactly one axis.
    for point in grid[1:]:
        differing = [k for k, v in point.items() if grid[0][k] != v]
        assert len(differing) == 1, point


def test_ofat_does_not_repeat_the_baseline():
    grid = build_sweep_grid(_all_default_lock())
    assert len({tuple(sorted(p.items(), key=str)) for p in grid}) == len(grid)


def test_unknown_design_is_refused():
    with pytest.raises(ValueError, match="unknown sweep design"):
        build_sweep_grid(_all_default_lock(), design="latin-hypercube")


def test_partial_default_grid_holds_paper_params_fixed():
    lock = ProtocolLock(
        workflow="equation_of_state",
        params={
            "n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.PAPER),
            "volume_range_pct": ProtocolParam(value=6, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "eos_fit_form": ProtocolParam(value="birch_murnaghan", chosen_by=ChosenBy.PAPER),
        },
    )
    grid = build_sweep_grid(lock, design="grid")
    assert len(grid) == 3  # only volume_range_pct varies
    assert all(point["n_volume_points"] == 7 for point in grid)
    assert all(point["eos_fit_form"] == "birch_murnaghan" for point in grid)


def test_sweep_axis_missing_from_ranges_table_raises():
    lock = ProtocolLock(
        workflow="phonon",
        # `supercell` is not the registered axis name (`supercell_size` is), so
        # it has no range -- the case this check exists for.
        params={"supercell": ProtocolParam(value=[2, 2, 2], chosen_by=ChosenBy.LITBENCH_DEFAULT)},
    )
    with pytest.raises(ValueError):
        build_sweep_grid(lock)
