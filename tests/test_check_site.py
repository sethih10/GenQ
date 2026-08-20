import numpy as np

from bootstrap.check_site import ENERGY_TOL_EV_PER_ATOM, FORCE_TOL_EV_PER_ANGSTROM, compare, run_gate


def test_identical_energies_and_forces_pass():
    forces = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
    result = compare("Si-diamond", 2, -5.4, -5.4, forces, forces)
    assert result.passed


def test_energy_diff_above_tolerance_fails():
    forces = np.zeros((2, 3))
    result = compare("Si-diamond", 2, -5.4, -5.4 + 10 * ENERGY_TOL_EV_PER_ATOM, forces, forces)
    assert not result.passed


def test_force_diff_above_tolerance_fails():
    forces_cpu = np.zeros((2, 3))
    forces_gpu = np.zeros((2, 3))
    forces_gpu[0, 0] = 10 * FORCE_TOL_EV_PER_ANGSTROM
    result = compare("Si-diamond", 2, -5.4, -5.4, forces_cpu, forces_gpu)
    assert not result.passed


def test_run_gate_evaluates_each_structure():
    structures = [("Si-diamond", 2), ("Cu-fcc", 4)]

    def evaluate_cpu(label):
        return -5.0, np.zeros((2, 3))

    def evaluate_gpu(label):
        return -5.0, np.zeros((2, 3))

    results = run_gate(structures, evaluate_cpu, evaluate_gpu)
    assert len(results) == 2
    assert all(r.passed for r in results)
