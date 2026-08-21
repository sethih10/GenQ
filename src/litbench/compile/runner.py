"""Thin wrapper over matcalc. PLAN.md S3 lists this module; S2 says
"`matcalc` -- the closest thing to a drop-in for the run half ... **Start
here before writing any property-calculation code.**"

Deliberately thin. Everything this module does beyond calling matcalc is
there because the plan requires it:

- **It records what it actually used.** `WorkflowResult.params_used` is the
  full knob set, including the ones litbench chose rather than the paper, so
  provenance (S5.5) and the `chosen_by` bookkeeping (S4.1) have something
  real to record instead of "matcalc defaults".
- **It fits the EOS in the requested form.** `matcalc.EOSCalc` always fits
  Birch-Murnaghan, but `eos_fit_form` is one of S10 step 5's sweep axes and
  S4.1 says "fit form alone moves B0 at the percent level". So we take the
  energy-volume curve matcalc produces and fit it ourselves with pymatgen's
  `EOS`, which supports Vinet as well.
- **It emits canonical-unit observables**, named exactly as
  `schema/observables.py` names them, so `score/` never has to guess whether
  a number is per-cell or per-atom (S8: "eV/atom vs eV/f.u. vs kJ/mol will
  otherwise cost a week at the worst possible moment").

matcalc, torch and the MLIP packages are imported lazily inside the workflow
functions: this module is imported on the control plane too (jobgen, the
CLI), where none of them exist by design (S5.7).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase.calculators.calculator import Calculator
    from pymatgen.core import Structure


class WorkflowError(RuntimeError):
    """A workflow that could not produce a result. Never swallowed into a
    plausible-looking number (PLAN.md S8)."""


class Observable(BaseModel):
    value: float
    unit: str


class WorkflowResult(BaseModel):
    workflow: str
    # Canonical names from schema/observables.py -- V0, B0, B1, C11, ...
    observables: dict[str, Observable] = {}
    # Every knob the workflow actually ran with, litbench-chosen ones
    # included. PLAN.md S5.5 requires "protocol params actually used".
    params_used: dict[str, Any] = {}
    # Workflow-specific extras worth keeping but not scored directly (the
    # raw E-V curve, the fit quality, the relaxed lattice parameters).
    diagnostics: dict[str, Any] = {}


# PLAN.md S4.1: settings litbench has to choose when the paper is silent.
# These are recorded in `params_used` on every run rather than living
# implicitly inside matcalc's defaults, so that a number can always be
# traced back to the knobs that produced it.
_EOS_RUN_DEFAULTS: dict[str, Any] = {
    "n_volume_points": 7,
    "volume_range_pct": 6.0,
    "eos_fit_form": "birch_murnaghan",
    # "volume" | "linear_strain". Papers state a *volume* range ("+/-6% in
    # volume"), so matching a stated protocol (S4.1) means scanning
    # symmetrically in volume. matcalc's EOSCalc cannot: it scans
    # symmetrically in linear strain, which puts the -6% edge at -5.77%.
    # Both are available and both are recorded, because reproducing a
    # matcalc-based paper means reproducing its asymmetry too.
    "eos_scan_symmetry": "volume",
    "fmax": 0.01,  # eV/A, relaxation force tolerance
    "relax_structure": True,
    "allow_shape_change": False,  # cubic prototypes: keep the symmetry (S4.1)
}

_ELASTIC_RUN_DEFAULTS: dict[str, Any] = {
    # Magnitudes, not strain lists: the magnitude is the thing S4.1 says must
    # be matched and the thing a paper states, so it is what compile/protocol.py
    # locks and sweeps. The four-point symmetric list is derived from it below.
    "norm_strain_magnitude": 0.01,
    "shear_strain_magnitude": 0.06,
    "fmax": 0.01,
    "relax_structure": True,
    # matcalc's ElasticityCalc defaults to units_GPa=False, i.e. eV/A^3.
    # Passing this explicitly is not belt-and-braces: without it the elastic
    # tensor comes back a factor of ~160.2 (1/GPa_to_eV_A3) too small while we
    # label it GPa, and a paper comparison then reports a ~99.4% deviation and
    # hands it to S4.6 as *model error*. Explicit, and asserted below.
    "units_GPa": True,
}

_PHONON_RUN_DEFAULTS: dict[str, Any] = {
    # An integer n, expanded to diag(n, n, n) below. S4.1 talks about
    # "supercell size" and papers say "3x3x3"; a full 3x3 matrix is not a
    # sweepable axis, an integer is.
    "supercell_size": 2,
    # matcalc's PhononCalc spells the displacement amplitude `atom_disp`, and
    # its default is 0.015 A. Naming it anything else here would put a knob in
    # `params_used` -- and so into provenance (S5.5) -- that the calculation
    # never actually saw. S4.1 lists displacement amplitude as a setting that
    # must be matched, so a wrong record here is worse than no record.
    "atom_disp": 0.015,  # angstrom
    "fmax": 0.01,
    "relax_structure": True,
}

# pymatgen's EOS factory names, keyed by the vocabulary our specs use.
_EOS_FIT_FORMS: dict[str, str] = {
    "birch_murnaghan": "birch_murnaghan",
    "vinet": "vinet",
    "murnaghan": "murnaghan",
    "birch": "birch",
}


def _merged(defaults: dict[str, Any], params: Optional[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(defaults)
    merged.update({k: v for k, v in (params or {}).items() if v is not None})
    return merged


def checked_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Refuse to call a matcalc class with a keyword it does not have.

    Without this, a misspelled knob is silently dropped by `**kwargs`-tolerant
    code -- or worse, never passed at all -- while our `params_used` record
    still claims we set it. That record goes straight into provenance, and
    PLAN.md S5.5 asks for "protocol params **actually** used". A parameter we
    recorded but did not apply is a fabricated number in the sense S8 means,
    even though nobody typed a number.

    This is exactly how `displacement_distance` sat in the phonon defaults
    while matcalc's knob was `atom_disp`.
    """
    import inspect

    valid = set(inspect.signature(cls.__init__).parameters)
    unknown = sorted(set(kwargs) - valid)
    if unknown:
        raise WorkflowError(
            f"{cls.__name__} has no parameter(s) {unknown}; known: "
            f"{sorted(valid - {'self'})}. Recording a knob we cannot pass would "
            "put a parameter into provenance that the calculation never saw "
            "(PLAN.md S5.5)."
        )
    return kwargs


def _diagonal_supercell(size: Any) -> list[list[int]]:
    """`3` -> [[3,0,0],[0,3,0],[0,0,3]]. An explicit 3x3 matrix passes through
    unchanged, for the anisotropic cases a spec may legitimately state."""
    if isinstance(size, (list, tuple)):
        return [[int(x) for x in row] for row in size]
    n = int(size)
    if n < 1:
        raise WorkflowError(f"supercell_size must be >= 1, got {n}")
    return [[n if i == j else 0 for j in range(3)] for i in range(3)]


def volume_range_pct_to_linear_strain(volume_range_pct: float) -> float:
    """Papers state an EOS scan as a *volume* range; `matcalc.EOSCalc` takes a
    *linear* strain and scales volume by `(1 + strain)**3`.

    Converting in one named place, rather than inline, because getting it
    wrong silently rescales every EOS in the corpus by ~3x in range -- exactly
    the class of protocol error PLAN.md S4.1 exists to prevent. This is a
    live trap, not a hypothetical one: matcalc's own `max_abs_strain`
    docstring calls it "volumetric strain" while the code applies it as a
    linear one, and the `mat-equation-of-state` skill in
    learningmatter-mit/AtomisticSkills repeats the same conflation
    ("--max_abs_strain 0.1 ... +/-10% volumetric strain"). See
    NOTES/prior-art-atomisticskills.md.

    **The resulting window is asymmetric in volume**, and callers should know
    it: matcalc scans symmetrically in linear strain, so the +x% edge is exact
    while the -x% edge falls short. For `volume_range_pct=6` the achieved
    volume ratios are +6.00% / -5.77%. `achieved_volume_ratios` records the
    real ones on every run rather than letting the nominal number stand in.
    """
    if volume_range_pct < 0:
        raise WorkflowError(f"volume_range_pct must be non-negative, got {volume_range_pct}")
    return (1.0 + volume_range_pct / 100.0) ** (1.0 / 3.0) - 1.0


def volume_ratios(
    volume_range_pct: float, n_points: int, scan_symmetry: str = "volume"
) -> list[float]:
    """The volume ratios the scan will actually visit.

    `scan_symmetry="volume"` -- the default, and what a paper means by
    "+/-6%" -- is a linspace in V/V0, so the window is exactly the stated one.

    `scan_symmetry="linear_strain"` reproduces `matcalc.EOSCalc` exactly:
    linspace in linear strain e, volume ratio (1+e)**3. That is symmetric in
    e and therefore *asymmetric in volume* -- for 6% the real window is
    +6.00% / -5.77%. It is kept because reproducing a matcalc-based or
    ASE-based paper means reproducing that asymmetry, and because silently
    "fixing" someone else's protocol is the same class of error as failing to
    match it (S4.1).
    """
    if volume_range_pct < 0:
        raise WorkflowError(f"volume_range_pct must be non-negative, got {volume_range_pct}")
    if n_points < 1:
        raise WorkflowError(f"n_volume_points must be >= 1, got {n_points}")

    def _linspace(low: float, high: float) -> list[float]:
        if n_points == 1:
            return [(low + high) / 2.0]
        step = (high - low) / (n_points - 1)
        return [low + i * step for i in range(n_points)]

    fraction = volume_range_pct / 100.0
    if scan_symmetry == "volume":
        return _linspace(1.0 - fraction, 1.0 + fraction)
    if scan_symmetry == "linear_strain":
        max_strain = volume_range_pct_to_linear_strain(volume_range_pct)
        return [(1.0 + e) ** 3 for e in _linspace(-max_strain, max_strain)]
    raise WorkflowError(
        f"unknown eos_scan_symmetry '{scan_symmetry}'; known: 'volume', 'linear_strain'"
    )


def achieved_volume_ratios(volume_range_pct: float, n_points: int) -> list[float]:
    """Back-compat alias for the linear-strain planner, which is what
    `matcalc.EOSCalc` does."""
    return volume_ratios(volume_range_pct, n_points, scan_symmetry="linear_strain")


def energy_volume_curve(
    structure: "Structure",
    calculator: "Calculator",
    ratios: list[float],
    fmax: float = 0.01,
    relax_structure: bool = True,
    allow_shape_change: bool = False,
    optimizer: str = "FIRE",
    max_steps: int = 500,
) -> tuple[list[float], list[float], float]:
    """Drive the E(V) scan ourselves, at volumes we choose.

    `matcalc.EOSCalc` computes its own strain linspace, so hitting a *stated*
    volume window means not going through it. This mirrors what EOSCalc does
    at each point -- pre-relax the cell, then relax at fixed volume -- with
    two deliberate differences:

    - **Volumes come from the caller**, which is the whole point. The
      pre-relaxed reference volume comes back with the curve, because
      "did we hit the stated window?" is a question about ratios, not volumes.
    - **Every point restarts from the pre-relaxed cell.** EOSCalc warm-starts
      the expansion half from the previous point's relaxed structure, which
      makes the curve depend on the order the points were visited. That is
      fine for a bulk modulus and bad for us: S5.4 wants a re-run to produce
      the same content hash, and S4.4 measures protocol spread by re-running
      with one knob moved. A path-dependent E(V) curve puts noise into both.
    """
    from matcalc import RelaxCalc

    structure_in = structure
    if relax_structure:
        pre = RelaxCalc(
            calculator,
            **checked_kwargs(
                RelaxCalc,
                {
                    "optimizer": optimizer,
                    "fmax": float(fmax),
                    "max_steps": int(max_steps),
                    "relax_cell": True,
                },
            ),
        )
        relaxed = pre.calc(structure)
        if not relaxed.get("is_converged", True):
            raise WorkflowError(
                f"pre-relaxation did not converge: max|F| = {relaxed.get('max_force')} eV/A "
                f"> fmax = {fmax}. An EOS scan around a non-equilibrium cell is not an "
                "equation of state (PLAN.md S8: no plausible-looking numbers)."
            )
        structure_in = relaxed["final_structure"]

    relaxer = RelaxCalc(
        calculator,
        **checked_kwargs(
            RelaxCalc,
            {
                "optimizer": optimizer,
                "fmax": float(fmax),
                "max_steps": int(max_steps),
                # Never relax the volume -- that is the independent variable.
                "relax_cell": bool(allow_shape_change),
                "cell_filter_kwargs": {"constant_volume": True} if allow_shape_change else {},
            },
        ),
    )

    reference_volume = structure_in.volume
    volumes: list[float] = []
    energies: list[float] = []
    for ratio in ratios:
        strained = structure_in.copy()
        strained.apply_strain((ratio * reference_volume / strained.volume) ** (1.0 / 3.0) - 1.0)
        point = relaxer.calc(strained)
        volumes.append(float(point["final_structure"].volume))
        energies.append(float(point["energy"]))
    return volumes, energies, float(reference_volume)


def run_equation_of_state(
    structure: "Structure", calculator: "Calculator", params: Optional[dict[str, Any]] = None
) -> WorkflowResult:
    """EOS scan -> V0 (A^3/atom), B0 (GPa), B1 (dimensionless).

    PLAN.md S10's M0.5 target observables, in the canonical units of
    `schema/observables.py`. V0 is reported *per atom* so that a 2-atom
    primitive cell and an 8-atom conventional cell of the same material give
    the same number.

    The scan is driven here rather than by `matcalc.EOSCalc` so that
    `eos_scan_symmetry="volume"` can hit a paper's stated volume window
    exactly. `eos_scan_symmetry="linear_strain"` reproduces EOSCalc's own
    asymmetric window for papers whose protocol was that.
    """
    from pymatgen.analysis.eos import EOS

    used = _merged(_EOS_RUN_DEFAULTS, params)
    fit_form = str(used["eos_fit_form"])
    if fit_form not in _EOS_FIT_FORMS:
        raise WorkflowError(
            f"unknown eos_fit_form '{fit_form}'; known: {sorted(_EOS_FIT_FORMS)}. "
            "PLAN.md S4.1: 'fit form alone moves B0 at the percent level' -- "
            "guessing one is not acceptable."
        )

    n_points = int(used["n_volume_points"])
    if n_points < 5:
        raise WorkflowError(f"n_volume_points={n_points} is too few to fit a 3-parameter EOS")

    scan_symmetry = str(used["eos_scan_symmetry"])
    ratios = volume_ratios(float(used["volume_range_pct"]), n_points, scan_symmetry)

    volumes, energies, reference_volume = energy_volume_curve(
        structure,
        calculator,
        ratios,
        fmax=float(used["fmax"]),
        relax_structure=bool(used["relax_structure"]),
        allow_shape_change=bool(used["allow_shape_change"]),
    )

    n_atoms = len(structure)
    fit = EOS(eos_name=_EOS_FIT_FORMS[fit_form]).fit(volumes, energies)
    achieved = [v / reference_volume for v in volumes]

    # Fit quality, in place of the cross-check against matcalc's own
    # Birch-Murnaghan that the old EOSCalc path gave us for free. A bad R^2 is
    # how a scan that wandered out of the harmonic region announces itself,
    # and B0 from such a fit is a number that looks fine and is not.
    residuals = [e - float(fit.func(v)) for v, e in zip(volumes, energies)]
    mean_energy = sum(energies) / len(energies)
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((e - mean_energy) ** 2 for e in energies)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return WorkflowResult(
        workflow="equation_of_state",
        observables={
            "V0": Observable(value=float(fit.v0) / n_atoms, unit="angstrom ** 3 / atom"),
            "B0": Observable(value=float(fit.b0_GPa), unit="GPa"),
            "B1": Observable(value=float(fit.b1), unit="dimensionless"),
        },
        params_used=used,
        diagnostics={
            "n_atoms": n_atoms,
            "eos_volumes_angstrom3": volumes,
            "eos_energies_eV": energies,
            "eos_fit_form": fit_form,
            "eos_scan_symmetry": scan_symmetry,
            # The window we asked for, and the window we got. They differ when
            # `allow_shape_change` lets a cell relax at fixed volume, and they
            # differ systematically under "linear_strain" -- recording both is
            # how S4.1's "was the stated range matched?" gets an answer rather
            # than an assumption.
            "requested_volume_ratios": ratios,
            "achieved_volume_ratios": achieved,
            "reference_volume_angstrom3": reference_volume,
            "eos_fit_r2": r_squared,
        },
    )


def run_elastic(
    structure: "Structure", calculator: "Calculator", params: Optional[dict[str, Any]] = None
) -> WorkflowResult:
    """Elastic constants -> C11, C12, C44 (GPa), per PLAN.md S1's in-scope list.

    `units_GPa=True` is passed explicitly and then checked. matcalc's default
    is False -- eV/A^3 -- and stamping "GPa" on that is a factor-1/160.2
    error that looks entirely plausible: a ~99.4% deviation that S4.6 would
    attribute to model error and that no downstream check would catch.
    """
    from matcalc import ElasticityCalc

    used = _merged(_ELASTIC_RUN_DEFAULTS, params)
    if not used.get("units_GPa", False):
        raise WorkflowError(
            "run_elastic requires units_GPa=True: the observables it emits are "
            "labelled GPa, and matcalc returns eV/A^3 otherwise -- a silent "
            "factor of ~160.2 (PLAN.md S8)."
        )
    norm = abs(float(used["norm_strain_magnitude"]))
    shear = abs(float(used["shear_strain_magnitude"]))
    calc = ElasticityCalc(
        calculator,
        **checked_kwargs(
            ElasticityCalc,
            {
                "norm_strains": [-norm, -norm / 2, norm / 2, norm],
                "shear_strains": [-shear, -shear / 2, shear / 2, shear],
                "fmax": float(used["fmax"]),
                "relax_structure": bool(used["relax_structure"]),
                "units_GPa": True,
                "use_equilibrium": True,
            },
        ),
    )
    raw = calc.calc(structure)
    voigt = raw["elastic_tensor"].voigt  # 6x6, GPa -- see units_GPa above

    return WorkflowResult(
        workflow="elastic",
        observables={
            "C11": Observable(value=float(voigt[0][0]), unit="GPa"),
            "C12": Observable(value=float(voigt[0][1]), unit="GPa"),
            "C44": Observable(value=float(voigt[3][3]), unit="GPa"),
        },
        params_used=used,
        diagnostics={
            "elastic_tensor_voigt_GPa": [[float(x) for x in row] for row in voigt],
            "bulk_modulus_vrh_GPa": float(raw["bulk_modulus_vrh"]),
            "shear_modulus_vrh_GPa": float(raw["shear_modulus_vrh"]),
            "residuals_sum_GPa": float(raw["residuals_sum"]),
        },
    )


def run_phonon(
    structure: "Structure", calculator: "Calculator", params: Optional[dict[str, Any]] = None
) -> WorkflowResult:
    """Phonons via matcalc -> phonopy.

    PLAN.md S1 scopes this to "phonon frequencies at high-symmetry points",
    which needs a q-point the *spec* names -- there is no canonical default
    and inventing one would be a silent default (S8). So this returns the
    band structure as a diagnostic and emits a `phonon_frequency` observable
    only when the caller names `q_point` and `band_index`.
    """
    from matcalc import PhononCalc

    used = _merged(_PHONON_RUN_DEFAULTS, params)
    calc = PhononCalc(
        calculator,
        **checked_kwargs(
            PhononCalc,
            {
                "supercell_matrix": _diagonal_supercell(used["supercell_size"]),
                "atom_disp": float(used["atom_disp"]),
                "fmax": float(used["fmax"]),
                "relax_structure": bool(used["relax_structure"]),
                "write_phonon": False,
            },
        ),
    )
    raw = calc.calc(structure)

    result = WorkflowResult(
        workflow="phonon",
        params_used=used,
        diagnostics={
            "thermal_properties": raw.get("thermal_properties"),
            "supercell_matrix": _diagonal_supercell(used["supercell_size"]),
        },
    )

    q_point = used.get("q_point")
    band_index = used.get("band_index")
    if q_point is None or band_index is None:
        return result

    phonon = raw["phonon"]
    frequencies_thz = phonon.get_frequencies(q_point)
    result.observables["phonon_frequency"] = Observable(
        value=float(frequencies_thz[int(band_index)]), unit="THz"
    )
    result.diagnostics["q_point"] = list(q_point)
    result.diagnostics["frequencies_at_q_THz"] = [float(f) for f in frequencies_thz]
    return result


WORKFLOWS = {
    "equation_of_state": run_equation_of_state,
    "elastic": run_elastic,
    "phonon": run_phonon,
}


def run_workflow(
    structure: "Structure",
    calculator: "Calculator",
    workflow: str,
    params: Optional[dict[str, Any]] = None,
) -> WorkflowResult:
    try:
        fn = WORKFLOWS[workflow]
    except KeyError:
        raise WorkflowError(
            f"unknown workflow '{workflow}'; known: {sorted(WORKFLOWS)}. "
            "PLAN.md S1 scopes v0 to static/ground-state observables; an "
            "MD-derived observable is `out_of_scope`, not a missing workflow."
        ) from None
    return fn(structure, calculator, params)
