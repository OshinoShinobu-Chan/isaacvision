"""Allocate isolated X servers for games, Mesa and renderer preflight."""

import os
import re
import secrets
import select
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def mesa_environment():
    """Return a clean client environment without a desktop display or authority."""
    base = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ}
    return dict(base, LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="2", MESA_SHADER_CACHE_DISABLE="true")


def stop(process):
    """Reap a private child even when it does not respond to normal shutdown."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def _authorize(path, name, cookie, env):
    path.touch(mode=0o600, exist_ok=False)
    subprocess.run(["xauth", "-q", "-f", str(path)], env=env, check=True, timeout=5,
                   input=f"add {name} . {cookie}\n".encode("ascii"), stdout=subprocess.DEVNULL)


@contextmanager
def server(env):
    """Yield the live server and a private client environment, never a guessed display.

    Xvfb binds its sockets before writing the display number. Concurrent restores
    therefore have no check-then-start race on the X11 lock files. The server
    reads the cookie from its own authority file regardless of display number;
    only the client needs a record for the actual allocated address.
    """
    with (tempfile.TemporaryDirectory(dir=env.get("TMPDIR")) as tmp,
          tempfile.TemporaryFile(dir=tmp) as log):
        root = Path(tmp).resolve()
        auth, client = root / "server.auth", root / "client.auth"
        cookie = secrets.token_hex(16)
        _authorize(auth, ":0", cookie, env)
        process = subprocess.Popen(
            ["Xvfb", "-displayfd", "1", "-screen", "0", "854x480x24",
             "-nolisten", "tcp", "-noreset", "-auth", str(auth)],
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
            start_new_session=True,
        )
        try:
            # Xvfb writes the digits and newline separately. A readable
            # pipe can contain just the digits, even for a live server.
            deadline = time.monotonic() + 10
            line = b""
            while len(line) < 6 and b"\n" not in line:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([process.stdout], [], [], left)[0]:
                    raise TimeoutError("Xvfb display allocation")
                part = os.read(process.stdout.fileno(), 32)
                if not part:
                    break
                line += part
            if not re.fullmatch(rb"(?:0|[1-9][0-9]{0,4})\n", line) or process.poll() is not None:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 512))
                raise RuntimeError(f"Xvfb did not allocate a display ({line!r}): " +
                                   log.read(512).decode(errors="replace"))
            name = ":" + line[:-1].decode("ascii")
            _authorize(client, name, cookie, env)
            yield process, dict(env, DISPLAY=name, XAUTHORITY=str(client))
        finally:
            process.stdout.close()
            stop(process)
