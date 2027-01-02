"""Isolate live game clients behind bounded, message-only process channels."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable, Container, Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from multiprocessing.connection import Connection, wait
from time import monotonic
from traceback import format_exc
from typing import TYPE_CHECKING, Any, TypeVarTuple, Unpack, cast

from isaacvision.gym.env.launch import open_scenario

from ..scenario.recipe import load_recipe

if TYPE_CHECKING:
    from isaacvision.config.project import Config
    from isaacvision.gym.env.core import IsaacEnv

    from ..scenario.recipe import Recipe

_Args = TypeVarTuple("_Args")
_Handler = Callable[["Config", "Recipe", int, "IsaacEnv", Connection, Unpack[_Args]], None]


def _run(
    config: Config,
    index: int,
    endpoint: Connection,
    handler: _Handler[Unpack[_Args]] | None,
    parameters: tuple[Unpack[_Args]],
    ready_by: float,
    recipe_digest: str,
) -> None:
    try:
        recipe = load_recipe(config.pretrain.recipe, game_dir=config.paths.game_dir)
        if recipe.digest != recipe_digest:
            raise ValueError("recipe changed after preflight")
        with open_scenario(config=config) as env:
            # No handler, model or idle job timer starts during a peer's cold boot.
            identity = dict(index=index, instance=env.instance, **env.isolation)
            try:
                endpoint.send(("ready", identity))
                if not endpoint.poll(max(0.0, ready_by - monotonic())):
                    raise TimeoutError("worker group did not activate")
                activation = endpoint.recv()
                if monotonic() >= ready_by:
                    raise TimeoutError("late worker activation")
                if (
                    type(activation) is not tuple
                    or len(activation) != 2
                    or type(activation[0]) is not str
                    or type(activation[1]) is not int
                    or activation != ("activate", index)
                ):
                    raise ValueError("invalid worker activation")
                endpoint.send(("activated", index))
            except (BrokenPipeError, ConnectionResetError, EOFError):
                # The parent cancelled an incomplete team. Leave the context
                # without a second send to the closed control channel.
                return
            if handler is not None:
                handler(config, recipe, index, env, endpoint, *parameters)
            elif not endpoint.poll(config.pretrain.queue_timeout) or endpoint.recv() is not None:
                raise RuntimeError("expected idle worker shutdown")
        endpoint.send(("closed", index))
    except BaseException:
        try:
            endpoint.send(("error", format_exc(limit=12)))
        except (EOFError, OSError):
            pass
        raise
    finally:
        endpoint.close()


def receive(
    endpoint: Connection,
    expected: str,
    deadline: float,
    *,
    on_receive: Callable[[], None] | None = None,
) -> Any:
    """Read a tagged message by an absolute deadline; the receiver checks its payload."""
    if not endpoint.poll(max(0.0, deadline - monotonic())):
        raise TimeoutError(f"timed out waiting for worker {expected}")
    try:
        message = endpoint.recv()
    except EOFError as exc:
        raise RuntimeError("worker channel closed without confirmation") from exc
    if type(message) is not tuple or len(message) != 2 or type(message[0]) is not str:
        raise RuntimeError("malformed worker message envelope")
    tag, msg = message
    if tag == "error":
        if type(msg) is not str:
            raise RuntimeError("malformed worker error payload")
        raise RuntimeError(f"game worker failed: {msg}")
    if tag != expected:
        raise RuntimeError(f"expected worker {expected}, received {tag}")
    # A delivered result still binds recovery if the deadline has just passed.
    if on_receive is not None:
        on_receive()
    if monotonic() >= deadline:
        raise TimeoutError(f"late worker {expected} message")
    return msg


def collect(
    channels: Sequence[Connection],
    expected: str,
    deadline: float,
    *,
    on_receive: Callable[[int], None] | None = None,
) -> list[Any]:
    """Notice each reply as it arrives, even if a peer fails before the group completes."""
    results: list[Any] = [None] * len(channels)
    pending = {channel: i for i, channel in enumerate(channels)}
    while pending:
        # wait() returns a subset of the connection handles it was given.
        ready = cast(list[Connection], wait(pending, timeout=max(0.0, deadline - monotonic())))
        if not ready:
            raise TimeoutError(f"worker group did not send {expected}")
        for channel in ready:
            index = pending.pop(channel)
            notice = partial(on_receive, index) if on_receive is not None else None
            results[index] = receive(channel, expected, deadline, on_receive=notice)
    return results


def check_isolation(workers: Sequence[Mapping[str, object]]) -> None:
    """Require unique clients, displays, save copies, prefixes and local ports."""
    for key in ("instance", "display", "save_id", "prefix", "port"):
        if len({r[key] for r in workers}) != len(workers):
            raise ValueError(f"shared game worker {key}")


def _ready_identity(payload: object, index: int) -> dict[str, object]:
    if type(payload) is not dict:
        raise ValueError("malformed game worker identity")
    worker_index = payload.get("index")
    if type(worker_index) is not int or worker_index != index:
        raise ValueError("unexpected game worker index")
    identity: dict[str, object] = {"index": worker_index}
    for key in ("instance", "display", "save_id", "prefix"):
        value = payload.get(key)
        if type(value) is not str or not value:
            raise ValueError(f"invalid game worker {key}")
        identity[key] = value
    port = payload.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid game worker port")
    identity["port"] = port
    return identity


def check_roster(workers: object, count: int) -> None:
    """Apply the startup identity and isolation rules once to a saved team."""
    if type(workers) is not list or len(workers) != count:
        raise ValueError("unexpected worker roster")
    check_isolation([_ready_identity(row, i) for i, row in enumerate(workers)])


def _check_waiting(
    ports: Sequence[Connection], readable: Container[object], deadline: float
) -> None:
    # A previously admitted client must stay silent until activation. Preserve
    # its original error if it died while another client was starting.
    for port in ports:
        if port in readable:
            receive(port, "ready", deadline)
            raise RuntimeError("duplicate worker readiness")
    if monotonic() >= deadline:
        raise TimeoutError("game worker group startup deadline")


@contextmanager
def game_workers(
    config: Config,
    count: int,
    handler: _Handler[Unpack[_Args]] | None,
    *parameters: Unpack[_Args],
    recipe_digest: str,
    deadline: float,
    startup_deadline: float | None = None,
) -> Generator[tuple[list[Connection], list[dict[str, object]]]]:
    """Start independent workers, then allow only bounded graceful shutdown.

    Cold boots are serialized under one deadline. A caller starting multiple
    groups can shorten that deadline without shortening the session lifetime.
    After isolation checks the clients run concurrently. Handlers return on a
    ``None`` command or abort promptly if their endpoint closes. Spawn avoids
    inherited locks and CUDA state.
    """
    if count > config.pretrain.producers + 1:
        raise ValueError("live worker group exceeds the configured process limit")
    ctx = mp.get_context("spawn")
    processes = []
    ports = []
    ready = []
    ready_by = min(deadline, monotonic() + config.timeouts.startup)
    if startup_deadline is not None:
        ready_by = min(ready_by, startup_deadline)
    try:
        for i in range(count):
            _check_waiting(ports, wait(ports, timeout=0), ready_by)
            parent, child = ctx.Pipe()
            ports.append(parent)
            try:
                proc = ctx.Process(
                    target=_run,
                    args=(config, i, child, handler, parameters, ready_by, recipe_digest),
                    name=f"iv-game-{i}",
                )
                proc.start()
                processes.append(proc)
            finally:
                child.close()
            readable = wait(ports, timeout=max(0.0, ready_by - monotonic()))
            _check_waiting(ports[:-1], readable, ready_by)
            if parent not in readable:
                raise TimeoutError(f"game worker {i} did not send ready")
            ready.append(_ready_identity(receive(parent, "ready", ready_by), i))
            check_isolation(ready)
        _check_waiting(ports, wait(ports, timeout=0), ready_by)
        for i, port in enumerate(ports):
            port.send(("activate", i))
        active = collect(ports, "activated", ready_by)
        if any(type(value) is not int or value != i for i, value in enumerate(active)):
            raise ValueError("worker activation identity mismatch")
        yield ports, ready
        for port in ports:
            port.send(None)
        closed = collect(
            ports, "closed", min(deadline, monotonic() + config.pretrain.queue_timeout)
        )
        if any(type(value) is not int or value != i for i, value in enumerate(closed)):
            raise ValueError("worker shutdown identity mismatch")
        for proc in processes:
            proc.join(max(0.0, min(config.timeouts.stop, deadline - monotonic())))
            if proc.exitcode != 0:
                raise RuntimeError(f"game worker did not exit cleanly: {proc.exitcode}")
    finally:
        for port in ports:
            port.close()
        close_by = (
            monotonic() + config.timeouts.stop + config.timeouts.wineserver + config.timeouts.step
        )
        for proc in processes:
            proc.join(max(0.0, close_by - monotonic()))
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(config.timeouts.stop)
            if proc.is_alive():
                proc.kill()
                proc.join(config.timeouts.stop)
            if not proc.is_alive():
                proc.close()
