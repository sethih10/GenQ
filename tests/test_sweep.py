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


def test_full_default_grid_has_expected_size():
    lock = ProtocolLock(
        workflow="equation_of_state",
        params={
            "n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "volume_range_pct": ProtocolParam(value=6, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "eos_fit_form": ProtocolParam(value="birch_murnaghan", chosen_by=ChosenBy.LITBENCH_DEFAULT),
        },
    )
    grid = build_sweep_grid(lock)
    # 3 * 3 * 2 = 18, matching PLAN.md S10 step 5's worked example.
    assert len(grid) == 18


def test_partial_default_grid_holds_paper_params_fixed():
    lock = ProtocolLock(
        workflow="equation_of_state",
        params={
            "n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.PAPER),
            "volume_range_pct": ProtocolParam(value=6, chosen_by=ChosenBy.LITBENCH_DEFAULT),
            "eos_fit_form": ProtocolParam(value="birch_murnaghan", chosen_by=ChosenBy.PAPER),
        },
    )
    grid = build_sweep_grid(lock)
    assert len(grid) == 3  # only volume_range_pct varies
    assert all(point["n_volume_points"] == 7 for point in grid)
    assert all(point["eos_fit_form"] == "birch_murnaghan" for point in grid)


def test_sweep_axis_missing_from_ranges_table_raises():
    lock = ProtocolLock(
        workflow="phonon",  # not in SWEEP_RANGES
        params={"supercell": ProtocolParam(value=[2, 2, 2], chosen_by=ChosenBy.LITBENCH_DEFAULT)},
    )
    with pytest.raises(ValueError):
        build_sweep_grid(lock)
