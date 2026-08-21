"""pint normalisation. PLAN.md S8: 'Units are pint.Quantity everywhere.'

One shared UnitRegistry for the whole package -- pint Quantities from two
different registries don't compare equal even with identical dimensions, so
importing `ureg` from here rather than instantiating a fresh registry per
module is not a style preference, it's required for correctness.
"""

from __future__ import annotations

from typing import Optional

import pint

ureg = pint.UnitRegistry()
ureg.define("dimensionless = []")

# Materials-science shorthands pint doesn't know by default. `atom` and `f_u`
# are dimensionless counts, but naming them keeps "20.4 A^3/atom" and
# "40.8 A^3/f.u." from being silently interchangeable -- which is the
# eV/atom-vs-eV/f.u. confusion PLAN.md S8 says will otherwise "cost a week at
# the worst possible moment".
ureg.define("f_u = 1 = formula_unit")
ureg.define("atom = 1 = atoms")


class UnitError(ValueError):
    pass


def parse_quantity(value: float, unit: str) -> pint.Quantity:
    """Parse a bare (value, unit) pair. Raises UnitError, not pint's own
    exception type, so callers only need to catch one thing."""
    try:
        return ureg.Quantity(value, unit)
    except Exception as exc:  # pint raises several distinct exception types
        raise UnitError(f"cannot parse unit '{unit}': {exc}") from exc


def normalize(value: float, unit: str, canonical: str) -> float:
    """Convert (value, unit) into the magnitude under `canonical`.

    Raises UnitError on a dimensionality mismatch (e.g. asking to convert an
    energy into a length) rather than letting pint's DimensionalityError
    surface directly -- callers in validate/physics.py want one exception
    type to catch.
    """
    q = parse_quantity(value, unit)
    try:
        return q.to(canonical).magnitude
    except pint.DimensionalityError as exc:
        raise UnitError(
            f"'{unit}' is not convertible to canonical unit '{canonical}': {exc}"
        ) from exc


def try_parse(value: Optional[float], unit: Optional[str]) -> Optional[str]:
    """Return an error message if (value, unit) doesn't parse, else None.

    Convenience used by validate/physics.py's "every unit parses under pint"
    check, where we want an issue list rather than an exception.
    """
    if value is None or unit is None:
        return None
    try:
        parse_quantity(value, unit)
    except UnitError as exc:
        return str(exc)
    return None
