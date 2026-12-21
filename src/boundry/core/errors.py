"""Structured domain exceptions with deterministic error codes, hints, and exit codes."""

from __future__ import annotations

from typing import Any


class BoundryError(Exception):
    """Base exception for boundry domain and runtime errors."""

    error_code: str = "BOUNDRY_ERROR"
    exit_code: int = 1

    def __init__(
        self,
        message: str,
        *,
        hint: str = "",
        error_code: str | None = None,
    ) -> None:
        self.message: str = message
        self.hint: str = hint
        self.error_code: str = type(self).error_code if error_code is None else error_code
        self.exit_code: int = type(self).exit_code
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable structured error payload."""
        return {
            "error_code": self.error_code,
            "message": self.message,
            "hint": self.hint,
            "exit_code": self.exit_code,
        }


class ValidationError(BoundryError):
    """Input structure, chain specification, or mutation syntax validation failure."""

    error_code: str = "VALIDATION_ERROR"
    exit_code: int = 3


class ResidueNotFoundError(ValidationError):
    """Target residue identifier does not exist in the prepared complex."""

    error_code: str = "RESIDUE_NOT_FOUND"


class WildTypeMismatchError(ValidationError):
    """Specified wild-type chemical block disagrees with the input structure."""

    error_code: str = "WILD_TYPE_MISMATCH"


class InterfaceHetatmError(ValidationError):
    """Non-water HETATM lies within the interface under strict policy."""

    error_code: str = "INTERFACE_HETATM"


class InterfaceChainBreakError(ValidationError):
    """Polymer chain break lies within the active shell of a target mutation."""

    error_code: str = "INTERFACE_CHAIN_BREAK"


class RuntimeEnvironmentError(BoundryError):
    """Missing GPU/CUDA, tmol, or OpenMM runtime capability."""

    error_code: str = "RUNTIME_ENVIRONMENT_ERROR"
    exit_code: int = 4
