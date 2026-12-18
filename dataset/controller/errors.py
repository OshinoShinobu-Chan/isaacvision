"""Controller error type with stable machine-readable error codes."""

from __future__ import annotations

from typing import Any, Dict, Optional


class ControllerError(RuntimeError):
    """A controller failure with a stable code and retry hint."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "error_code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.details is not None:
            data["details"] = self.details
        return data
