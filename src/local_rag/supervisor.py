"""Process supervisor for a local (portable) installation, without systemd.

Commands::

    local-rag up [--with-mcp] [--background] [--host H] [--port P] [--mcp-port P]
    local-rag down [--timeout S]
    local-rag ps [--json]
    local-rag token admin|api|mcp

``up`` runs ``serve`` (HTTP API, web chat, admin UI) and ``watch`` (inotify reindexing),
plus ``mcp --transport streamable-http`` with ``--with-mcp``, as child processes. Their
output lines are prefixed with the child name; a child that exits is restarted with an
exponential backoff (1 s to 60 s, reset after 60 s of uptime). Ctrl+C or SIGTERM stops
every child (SIGTERM, then SIGKILL after 10 s).

``--background`` detaches the supervisor: pidfile ``<data>/run/local-rag-up.pid`` (locked
with ``flock`` while it runs), logs in ``<data>/logs/local-rag.log`` with size-based
rotation (10 MiB, 3 backups). ``<data>`` is the directory of ``paths.db``.

The supervisor is meant for a workstation or a portable install (``install.sh --portable``);
a server uses the systemd units in ``deploy/systemd/``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from .config import ConfigError, load_config, secret

PIDFILE = "local-rag-up.pid"
STATEFILE = "local-rag-up.json"
LOGFILE = "local-rag.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 3
STOP_TIMEOUT_S = 10.0
BACKOFF_MAX_S = 60.0
STABLE_AFTER_S = 60.0


def data_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["db"]).expanduser().parent


def run_dir(cfg: dict[str, Any]) -> Path:
    return data_dir(cfg) / "run"


def log_dir(cfg: dict[str, Any]) -> Path:
    return data_dir(cfg) / "logs"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RotatingWriter:
    """Line writer with size-based rotation: ``f``, ``f.1`` … ``f.<backups>``."""

    def __init__(self, path: Path, max_bytes: int = LOG_MAX_BYTES, backups: int = LOG_BACKUPS) -> None:
        self.path, self.max_bytes, self.backups = path, max_bytes, backups
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh: IO[str] = open(path, "a", encoding="utf-8")

    def _rotate(self) -> None:
        self.fh.close()
        for i in range(self.backups - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            if src.exists():
                os.replace(src, self.path.with_name(f"{self.path.name}.{i + 1}"))
        os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        self.fh = open(self.path, "a", encoding="utf-8")

    def write(self, line: str) -> None:
        if self.fh.tell() + len(line) > self.max_bytes:
            self._rotate()
        self.fh.write(line)
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


@dataclass
class Child:
    name: str
    argv: list[str]
    proc: subprocess.Popen | None = None
    started: float = 0.0
    restarts: int = 0
    failures: int = 0
    next_start: float = 0.0
    reader: threading.Thread | None = None
    last_exit: int | None = None
    history: list[float] = field(default_factory=list)


class Supervisor:
    def __init__(self, cfg: dict[str, Any], children: list[Child], out: Any = None) -> None:
        self.cfg = cfg
        self.children = children
        self.out = out or sys.stdout
        self.out_lock = threading.Lock()
        self.stopping = threading.Event()

    def say(self, name: str, line: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self.out_lock:
            self.out.write(f"{stamp} {name:<5} | {line.rstrip()}\n")
            with contextlib.suppress(AttributeError, ValueError):
                self.out.flush()

    def _pump(self, child: Child, stream: IO[bytes]) -> None:
        for raw in iter(stream.readline, b""):
            self.say(child.name, raw.decode("utf-8", "replace"))
        stream.close()

    def start(self, child: Child) -> None:
        child.proc = subprocess.Popen(child.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, start_new_session=True,
                                      env={**os.environ, "PYTHONUNBUFFERED": "1"})
        child.started = time.monotonic()
        child.reader = threading.Thread(target=self._pump, args=(child, child.proc.stdout), daemon=True)
        child.reader.start()
        self.say("up", f"started {child.name} (pid {child.proc.pid})")
        self.write_state()

    def write_state(self) -> None:
        state = {"pid": os.getpid(), "started_at": time.time(),
                 "children": {c.name: {"pid": c.proc.pid if c.proc else None, "argv": c.argv[2:],
                                       "restarts": c.restarts} for c in self.children}}
        path = run_dir(self.cfg) / STATEFILE
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1))
            os.replace(tmp, path)

    def run(self) -> int:
        for c in self.children:
            self.start(c)
        while not self.stopping.wait(0.5):
            now = time.monotonic()
            for c in self.children:
                if c.proc is not None and c.proc.poll() is not None:
                    c.last_exit = c.proc.returncode
                    uptime = now - c.started
                    c.failures = 0 if uptime >= STABLE_AFTER_S else c.failures + 1
                    delay = min(BACKOFF_MAX_S, 2.0 ** max(0, c.failures - 1))
                    self.say("up", f"{c.name} exited with code {c.last_exit} after {uptime:.0f} s; "
                                   f"restart in {delay:.0f} s")
                    c.proc, c.next_start = None, now + delay
                elif c.proc is None and now >= c.next_start:
                    c.restarts += 1
                    self.start(c)
        self.shutdown()
        return 0

    def shutdown(self) -> None:
        self.say("up", "stopping")
        for c in self.children:
            if c.proc is not None and c.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    c.proc.terminate()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        for c in self.children:
            if c.proc is None:
                continue
            try:
                c.proc.wait(max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                self.say("up", f"{c.name} did not stop in {STOP_TIMEOUT_S:.0f} s: SIGKILL")
                c.proc.kill()
                c.proc.wait()
            if c.reader is not None:
                c.reader.join(2)
            self.say("up", f"{c.name} stopped (code {c.proc.returncode})")
        with contextlib.suppress(OSError):
            (run_dir(self.cfg) / STATEFILE).unlink()


# ----------------------------------------------------------------------------- helpers


def llm_check(cfg: dict[str, Any], timeout: float = 2.0) -> tuple[bool, str]:
    """Is the LLM server reachable? (``GET <base_url>/models``; never fatal)."""
    url = cfg["llm"]["base_url"].rstrip("/") + "/models"
    req = urllib.request.Request(url)
    key = secret(cfg["llm"])
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read() or b"{}")
        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
        model = cfg["llm"]["model"]
        if models and model not in models:
            return False, f"reachable at {url}, but model {model!r} is not installed ({len(models)} model(s))"
        return True, f"reachable at {url} (model {model})"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return False, f"unreachable at {url} ({reason})"


def _children(cfg: dict[str, Any], args: argparse.Namespace) -> list[Child]:
    py = [sys.executable, "-m", "local_rag"]
    serve = py + ["serve"]
    if args.host:
        serve += ["--host", args.host]
    if args.port:
        serve += ["--port", str(args.port)]
    kids = [Child("serve", serve), Child("watch", py + ["watch"])]
    if args.with_mcp:
        kids.append(Child("mcp", py + ["mcp", "--transport", "streamable-http",
                                       "--host", cfg["mcp"]["host"], "--port",
                                       str(args.mcp_port or cfg["mcp"]["port"])]))
    return kids


def _banner(cfg: dict[str, Any], args: argparse.Namespace) -> list[str]:
    host = args.host or cfg["api"]["host"]
    port = args.port or cfg["api"]["port"]
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    base = f"http://{shown}:{port}"
    lines = [f"web chat : {base}/", f"admin    : {base}/admin  (token: local-rag token admin)"]
    if args.with_mcp:
        lines.append(f"MCP      : http://{cfg['mcp']['host']}:{args.mcp_port or cfg['mcp']['port']}/mcp")
    ok, msg = llm_check(cfg)
    lines.append(("LLM      : " if ok else "WARNING  : LLM server ") + msg
                 + ("" if ok else " — search works; answers need the LLM server"))
    return lines


def _lock_pidfile(path: Path) -> IO[str] | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+", encoding="ascii")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


def read_pid(cfg: dict[str, Any]) -> int | None:
    path = run_dir(cfg) / PIDFILE
    try:
        pid = int(path.read_text().strip() or 0)
    except (OSError, ValueError):
        return None
    if not pid or not pid_alive(pid):
        return None
    # The pidfile is locked while the supervisor runs: an unlocked file is stale.
    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return pid
        fcntl.flock(fh, fcntl.LOCK_UN)
    return None


# ----------------------------------------------------------------------------- commands


def cmd_up(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    pidfile = run_dir(cfg) / PIDFILE
    running = read_pid(cfg)
    if running:
        print(f"local-rag is already running (pid {running}); stop it with: local-rag down", file=sys.stderr)
        return 1
    if args.background:
        log_dir(cfg).mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-m", "local_rag", "up", "--detached-child"]
        for flag, val in (("--host", args.host), ("--port", args.port), ("--mcp-port", args.mcp_port)):
            if val:
                argv += [flag, str(val)]
        if args.with_mcp:
            argv.append("--with-mcp")
        err = open(log_dir(cfg) / "supervisor.err", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                start_new_session=True, close_fds=True)
        err.close()
        for _ in range(50):                   # wait for the pidfile lock (5 s)
            time.sleep(0.1)
            if proc.poll() is not None:
                print(f"error: the supervisor exited (code {proc.returncode}); see "
                      f"{log_dir(cfg) / 'supervisor.err'}", file=sys.stderr)
                return 1
            if read_pid(cfg) == proc.pid:
                break
        for line in _banner(cfg, args):
            print(line)
        print(f"started in the background (pid {proc.pid}); logs: {log_dir(cfg) / LOGFILE}")
        print("stop with: local-rag down")
        return 0
    lock = _lock_pidfile(pidfile)
    if lock is None:
        print("local-rag is already running; stop it with: local-rag down", file=sys.stderr)
        return 1
    writer = RotatingWriter(log_dir(cfg) / LOGFILE) if args.detached_child else None
    sup = Supervisor(cfg, _children(cfg, args), out=writer)

    def on_signal(signum: int, _frame: Any) -> None:
        sup.stopping.set()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, on_signal if not args.detached_child else signal.SIG_IGN)
    try:
        for line in _banner(cfg, args):
            sup.say("up", line)
        if not args.detached_child:
            sup.say("up", "press Ctrl+C to stop")
        return sup.run()
    finally:
        if writer is not None:
            writer.close()
        with contextlib.suppress(OSError):
            pidfile.unlink()
        lock.close()


def cmd_down(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    pid = read_pid(cfg)
    if pid is None:
        print("local-rag is not running")
        with contextlib.suppress(OSError):
            (run_dir(cfg) / PIDFILE).unlink()
        return 0
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            print(f"local-rag stopped (pid {pid})")
            return 0
        time.sleep(0.2)
    print(f"error: pid {pid} still running after {args.timeout:.0f} s", file=sys.stderr)
    return 1


def cmd_ps(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    pid = read_pid(cfg)
    state: dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError):
        state = json.loads((run_dir(cfg) / STATEFILE).read_text())
    children = {name: {**c, "alive": bool(c.get("pid")) and pid_alive(int(c["pid"]))}
                for name, c in (state.get("children") or {}).items()} if pid else {}
    if args.json:
        print(json.dumps({"running": pid is not None, "pid": pid, "children": children}, indent=2))
    elif pid is None:
        print("local-rag is not running")
    else:
        print(f"supervisor  pid {pid}")
        for name, c in sorted(children.items()):
            print(f"{name:<11} pid {c.get('pid')}  {'running' if c['alive'] else 'restarting'}"
                  f"  restarts={c.get('restarts', 0)}")
    return 0 if pid is not None else 3


TOKENS = {"admin": ("api", "admin_token_env"), "api": ("api", "token_env"), "mcp": ("mcp", "token_env")}


def cmd_token(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    section, key = TOKENS[args.kind]
    var = cfg[section].get(key) or ""
    value = os.environ.get(var) if var else None
    if not value:
        print(f"error: {var or section + '.' + key} is not set (secrets.env not loaded?)", file=sys.stderr)
        return 1
    print(f"warning: printing the secret {var}; do not paste it in logs or tickets", file=sys.stderr)
    print(value)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-rag", description="Local process supervisor (no systemd).")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("up", help="run serve + watch (+ mcp) and supervise them")
    s.add_argument("--with-mcp", action="store_true", help="also run the MCP server (streamable HTTP)")
    s.add_argument("--background", action="store_true", help="detach; pidfile and logs in the data directory")
    s.add_argument("--host", help="API listen address (default: api.host)")
    s.add_argument("--port", type=int, help="API port (default: api.port)")
    s.add_argument("--mcp-port", type=int, help="MCP port (default: mcp.port)")
    s.add_argument("--detached-child", action="store_true", help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_up)
    s = sub.add_parser("down", help="stop the background supervisor")
    s.add_argument("--timeout", type=float, default=30.0)
    s.set_defaults(fn=cmd_down)
    s = sub.add_parser("ps", help="show the supervisor and its children (exit 3 when not running)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_ps)
    s = sub.add_parser("token", help="print an API token from the environment (secret!)")
    s.add_argument("kind", choices=sorted(TOKENS))
    s.set_defaults(fn=cmd_token)
    return p


COMMANDS = ("up", "down", "ps", "token")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"configuration: {exc}", file=sys.stderr)
        return 2
    return args.fn(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
