"""Unified controller interface: Lua bridge backend, command log, cross-validation."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..observer.transport import resolve_log_path
from .capabilities import load_capabilities, operation_names, validate_operation_args
from .errors import ControllerError
from .paths import CONTROLLER_MOD_NAME, default_command_log_path
from .transport import BridgeTransport
from .validation import snapshot_ref, validate_operation

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Controller:
    """Host-side controller for one running Isaac instance (Lua bridge backend)."""

    def __init__(
        self,
        instance: Optional[str] = None,
        *,
        log_path: Optional[Path] = None,
        bridge_dir: Optional[Path] = None,
        mods_dir: Optional[Path] = None,
        command_log_path: Optional[Path] = None,
        response_timeout: Optional[float] = None,
        observer_timeout: Optional[float] = None,
        ready_timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_backoff: Optional[float] = None,
    ) -> None:
        self.manifest = load_capabilities()
        defaults = self.manifest.get("defaults", {})
        self.instance = instance
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        from .paths import ROOT

        game_dir: Optional[Path] = None
        mods_root: Optional[Path] = None
        if mods_dir is not None:
            mods_root = Path(mods_dir)
            game_dir = mods_root.parent
        elif instance:
            game_dir = ROOT / "runs" / "instances" / instance / "game"
            mods_root = game_dir / "mods"
        if bridge_dir is not None:
            self.bridge_dir = Path(bridge_dir)
        elif game_dir is not None:
            # Lua require() always searches resources/scripts first, regardless
            # of mod load order, so requests live in the instance game tree.
            self.bridge_dir = game_dir / "resources" / "scripts" / "bridge"
        else:
            raise ControllerError(
                "E_INVALID_ARGS", "instance or bridge_dir/mods_dir is required"
            )
        self.mod_main = (
            mods_root / CONTROLLER_MOD_NAME / "main.lua" if mods_root is not None else None
        )
        if command_log_path is not None:
            self.command_log_path: Optional[Path] = Path(command_log_path)
        elif instance:
            self.command_log_path = default_command_log_path(instance)
        else:
            self.command_log_path = None
        self.response_timeout = float(response_timeout or defaults.get("response_timeout_s", 8.0))
        self.observer_timeout = float(observer_timeout or defaults.get("observer_timeout_s", 5.0))
        self.ready_timeout = float(ready_timeout or defaults.get("ready_timeout_s", 10.0))
        self.max_retries = int(defaults.get("max_retries", 1) if max_retries is None else max_retries)
        self.retry_backoff = float(
            defaults.get("retry_backoff_s", 0.3) if retry_backoff is None else retry_backoff
        )
        self.transport: Optional[BridgeTransport] = None
        self.ready: Optional[Dict[str, Any]] = None
        self.mod_session: Optional[int] = None
        self._connected = False
        self._request_counter = 0
        self._log_doc: Dict[str, Any] = {}
        self.entries: List[Dict[str, Any]] = []

    # -- logging -----------------------------------------------------------

    def _init_log_doc(self) -> None:
        self._log_doc = {
            "log_version": 1,
            "protocol": self.manifest["protocol_version"],
            "schema_target": self.manifest["schema_target"],
            "instance": self.instance,
            "mod_version": self.ready.get("mod_version") if self.ready else None,
            "mod_session": self.mod_session,
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "entries": self.entries,
        }

    def _write_log(self) -> Optional[Path]:
        if self.command_log_path is None:
            return None
        try:
            self._log_doc["updated_at"] = _now_iso()
            self.command_log_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.command_log_path.with_name(self.command_log_path.name + ".tmp")
            tmp.write_text(
                json.dumps(self._log_doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self.command_log_path)
        except OSError as exc:
            raise ControllerError("E_LOG", f"failed to write command log: {exc}") from exc
        return self.command_log_path

    def _append_entry(self, entry: Dict[str, Any]) -> None:
        self.entries.append(entry)
        self._log_doc["entries"] = self.entries
        self._write_log()

    # -- connection --------------------------------------------------------

    def _resolve_log_path(self) -> Path:
        if self.log_path is not None:
            return self.log_path
        if not self.instance:
            raise ControllerError("E_LOG", "log_path or instance is required")
        try:
            return resolve_log_path(self.instance, None)
        except (FileNotFoundError, ValueError, OSError) as exc:
            raise ControllerError("E_LOG", str(exc)) from exc

    def connect(self) -> Dict[str, Any]:
        if self._connected and self.ready is not None:
            return self.ready
        if self.mod_main is not None and not self.mod_main.exists():
            raise ControllerError(
                "E_MOD_NOT_INSTALLED",
                f"controller mod not found at {self.mod_main.parent}",
            )
        log_path = self._resolve_log_path()
        transport = BridgeTransport(log_path, self.bridge_dir)
        ready = transport.wait_ready(self.ready_timeout)
        expected_ops = set(operation_names())
        live_ops_raw = ready.get("operations")
        live_ops = set(live_ops_raw) if isinstance(live_ops_raw, list) else set()
        if live_ops != expected_ops:
            raise ControllerError(
                "E_CAPABILITY_MISMATCH",
                "controller mod operations do not match capabilities.json",
                details={
                    "missing": sorted(expected_ops - live_ops),
                    "unexpected": sorted(live_ops - expected_ops),
                    "live_operations": sorted(live_ops),
                },
            )
        if ready.get("mod_version") != self.manifest.get("mod_version"):
            raise ControllerError(
                "E_CAPABILITY_MISMATCH",
                "controller mod version does not match capabilities.json",
                details={
                    "expected": self.manifest.get("mod_version"),
                    "actual": ready.get("mod_version"),
                },
            )
        if ready.get("schema_target") != self.manifest.get("schema_target"):
            raise ControllerError(
                "E_CAPABILITY_MISMATCH",
                "controller mod schema_target does not match capabilities.json",
                details={
                    "expected": self.manifest.get("schema_target"),
                    "actual": ready.get("schema_target"),
                },
            )
        self.transport = transport
        self.ready = ready
        self.mod_session = int(ready["session"])
        self._connected = True
        self._init_log_doc()
        return ready

    # -- execution ---------------------------------------------------------

    def _new_request_id(self) -> str:
        self._request_counter += 1
        return (
            f"req_{self.mod_session}_{self._request_counter:04d}_"
            f"{uuid.uuid4().hex[:8]}"
        )

    def execute(
        self,
        op: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute one whitelisted operation and cross-validate against observer snapshots."""
        clean_args = validate_operation_args(op, args)
        self.connect()
        assert self.transport is not None
        assert self.ready is not None

        if request_id is not None:
            if not isinstance(request_id, str) or not REQUEST_ID_RE.match(request_id):
                raise ControllerError("E_INVALID_ARGS", "invalid request_id")
        else:
            request_id = self._new_request_id()

        try:
            pre_snapshot = self.transport.wait_latest_snapshot(self.observer_timeout)
        except ControllerError:
            raise

        started_mono = time.monotonic()
        started_at = _now_iso()
        attempts = 0
        response: Optional[Dict[str, Any]] = None
        observer_arrival = 0
        last_seq: Optional[int] = None
        timeout_error: Optional[ControllerError] = None

        while attempts <= self.max_retries:
            attempts += 1
            try:
                last_seq = self.transport.send_request(op, clean_args, request_id)
                received = self.transport.wait_response(request_id, self.response_timeout)
                response = received.data
                observer_arrival = received.observer_arrival
                timeout_error = None
                break
            except ControllerError as exc:
                if exc.code == "E_TIMEOUT" and attempts <= self.max_retries:
                    timeout_error = exc
                    time.sleep(self.retry_backoff)
                    continue
                entry = {
                    "request_id": request_id,
                    "transport_seq": last_seq,
                    "op": op,
                    "args": clean_args,
                    "attempts": attempts,
                    "started_at": started_at,
                    "finished_at": _now_iso(),
                    "duration_ms": round((time.monotonic() - started_mono) * 1000.0, 2),
                    "pre_snapshot": snapshot_ref(pre_snapshot),
                    "post_snapshot": None,
                    "response": None,
                    "validation": {
                        "passed": False,
                        "checks": [],
                        "skipped_reason": "no_response",
                    },
                    "status": "timeout",
                    "error": exc.to_dict(),
                }
                self._append_entry(entry)
                raise
            except OSError as exc:
                raise ControllerError("E_LOG", f"failed to write bridge request: {exc}") from exc

        if response is None:
            error = timeout_error or ControllerError("E_TIMEOUT", "no response received")
            raise error

        if response.get("session") != self.mod_session:
            raise ControllerError(
                "E_INTERNAL",
                "response session does not match controller mod session",
                details={"expected": self.mod_session, "actual": response.get("session")},
            )

        if response.get("ok") is not True:
            code = str(response.get("error_code") or "E_OPERATION_FAILED")
            message = str(response.get("message") or "")
            info = self.manifest.get("error_codes", {}).get(code, {})
            retryable = bool(info.get("retryable", False))
            error = ControllerError(
                code,
                message,
                retryable=retryable,
                details={"response": response, "request_id": request_id},
            )
            entry = {
                "request_id": request_id,
                "transport_seq": response.get("seq", last_seq),
                "op": op,
                "args": clean_args,
                "attempts": attempts,
                "started_at": started_at,
                "finished_at": _now_iso(),
                "duration_ms": round((time.monotonic() - started_mono) * 1000.0, 2),
                "pre_snapshot": snapshot_ref(pre_snapshot),
                "post_snapshot": None,
                "response": response,
                "validation": {
                    "passed": False,
                    "checks": [],
                    "skipped_reason": "mod_error",
                },
                "status": "mod_error",
                "error": error.to_dict(),
            }
            self._append_entry(entry)
            raise error

        try:
            post_snapshot = self.transport.wait_snapshot_after(
                observer_arrival, self.observer_timeout
            )
        except ControllerError as exc:
            entry = {
                "request_id": request_id,
                "transport_seq": response.get("seq", last_seq),
                "op": op,
                "args": clean_args,
                "attempts": attempts,
                "started_at": started_at,
                "finished_at": _now_iso(),
                "duration_ms": round((time.monotonic() - started_mono) * 1000.0, 2),
                "pre_snapshot": snapshot_ref(pre_snapshot),
                "post_snapshot": None,
                "response": response,
                "validation": {
                    "passed": False,
                    "checks": [],
                    "skipped_reason": "observer_timeout",
                },
                "status": "observer_timeout",
                "error": exc.to_dict(),
            }
            self._append_entry(entry)
            raise

        passed, checks = validate_operation(
            op, clean_args, response, pre_snapshot, post_snapshot
        )
        entry = {
            "request_id": request_id,
            "transport_seq": response.get("seq", last_seq),
            "op": op,
            "args": clean_args,
            "attempts": attempts,
            "started_at": started_at,
            "finished_at": _now_iso(),
            "duration_ms": round((time.monotonic() - started_mono) * 1000.0, 2),
            "pre_snapshot": snapshot_ref(pre_snapshot),
            "post_snapshot": snapshot_ref(post_snapshot),
            "response": response,
            "validation": {"passed": passed, "checks": checks},
            "status": "ok" if passed else "observer_mismatch",
        }
        if not passed:
            error = ControllerError(
                "E_OBSERVER_MISMATCH",
                f"observer validation failed for {op}",
                retryable=False,
                details={
                    "request_id": request_id,
                    "checks": checks,
                },
            )
            entry["error"] = error.to_dict()
        self._append_entry(entry)
        if not passed:
            raise error
        return entry

    def execute_plan(self, plan: Any) -> List[Dict[str, Any]]:
        """Execute a list of operations sequentially; stop on first error."""
        items = plan.get("ops") if isinstance(plan, dict) else plan
        if not isinstance(items, list):
            raise ControllerError("E_INVALID_ARGS", "plan must be a list or {\"ops\": [...]}")
        results: List[Dict[str, Any]] = []
        for i, item in enumerate(items):
            if not isinstance(item, dict) or not isinstance(item.get("op"), str):
                raise ControllerError("E_INVALID_ARGS", f"plan item {i} missing op")
            args = item.get("args")
            if args is not None and not isinstance(args, dict):
                raise ControllerError("E_INVALID_ARGS", f"plan item {i} args must be object")
            request_id = item.get("request_id")
            if request_id is not None and not isinstance(request_id, str):
                raise ControllerError("E_INVALID_ARGS", f"plan item {i} request_id invalid")
            results.append(self.execute(item["op"], args or {}, request_id=request_id))
        return results


def live_capability_check(controller: Controller) -> Dict[str, Any]:
    ready = controller.connect()
    expected = operation_names()
    live = sorted(ready.get("operations") or [])
    return {
        "passed": live == expected,
        "expected": expected,
        "live": live,
        "mod_version": ready.get("mod_version"),
        "schema_target": ready.get("schema_target"),
        "mod_session": ready.get("session"),
    }
