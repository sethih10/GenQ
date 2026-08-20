"""Potential registry. PLAN.md S9 (resolved): training-data functional and
ROCm status are first-class fields here, not looked up elsewhere -- S4.3 and
S5.8 both depend on that.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class RocmStatus(str, Enum):
    """PLAN.md S5.8: a potential that fails the CPU-vs-GCD gate is marked
    `unsupported_on_rocm` and excluded from runs -- never quietly run with a
    caveat in a footnote."""

    UNTESTED = "untested"
    PASSED = "passed"
    FAILED = "failed"
    UNSUPPORTED_ON_ROCM = "unsupported_on_rocm"


class Potential(BaseModel):
    name: str
    version: str
    # PLAN.md S4.3: "Record the training-data functional of every potential
    # we run. Split every reported number by functional family."
    training_functional: str
    weights_path: Optional[str] = None
    weights_sha256: Optional[str] = None
    rocm_status: RocmStatus = RocmStatus.UNTESTED
    # PLAN.md S5.8: cuEquivariance is CUDA-only; MACE on ROCm always runs
    # with this False. Recorded so a throughput comparison never silently
    # mixes an accelerated and unaccelerated run.
    cueq_enabled: bool = False
    notes: Optional[str] = None

    def is_runnable(self) -> bool:
        return self.rocm_status == RocmStatus.PASSED


class PotentialRegistry(BaseModel):
    """JSON-backed. PLAN.md S5.5: weights checksum is part of provenance --
    this is where it's recorded, at fetch time, which is "the only moment we
    can get it honestly" (S5.7)."""

    potentials: dict[str, Potential] = {}

    def register(self, potential: Potential) -> None:
        self.potentials[potential.name] = potential

    def get(self, name: str) -> Potential:
        try:
            return self.potentials[name]
        except KeyError:
            raise KeyError(f"potential '{name}' is not in the registry") from None

    def runnable(self) -> list[Potential]:
        """PLAN.md S5.8: only potentials that passed the ROCm gate."""
        return [p for p in self.potentials.values() if p.is_runnable()]

    def save(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "PotentialRegistry":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.model_validate(json.loads(p.read_text()))
