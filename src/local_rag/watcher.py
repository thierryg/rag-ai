"""Dynamic reindexing: Linux inotify watcher (``local-rag watch``, ``local-rag-watch.service``).

When files are created, modified, moved or deleted under the directory of a collection,
only the affected paths are reindexed, through ``RagService.index_paths``. Contract:
docs/architecture/CONTRACTS.md §2.1. Design notes: docs/chapters/17-reference-implementation.md.

* **inotify through ctypes** (``inotify_init1``, ``inotify_add_watch``, ``inotify_rm_watch``);
  ``struct inotify_event`` records are parsed with ``struct``. No third-party dependency.
* **Recursive**: one watch per directory; a directory created (possibly already populated,
  e.g. ``mv`` or ``cp -r``) is watched and walked. Excluded directories (``.git``,
  ``node_modules``…, ``index.DEFAULT_EXCLUDED_DIRS``) are never watched.
* **Atomic saves**: only ``IN_CLOSE_WRITE`` and ``IN_MOVED_TO`` trigger a (re)index of a file;
  editor temporary files (``*.swp``, ``*~``, ``.#*``, ``4913``, ``*.tmp``…) are ignored.
* **Debounce**: a collection is processed after ``watch.debounce_s`` without events, in
  batches of at most ``watch.max_batch`` paths.
* **Queue overflow** (``IN_Q_OVERFLOW``): incremental rescan of every inotify collection.
* **Polling fallback**: network and FUSE filesystems (inotify does not see remote changes)
  and an exhausted ``fs.inotify.max_user_watches`` switch the collection to an incremental
  rescan every ``watch.poll_fallback_s``.
* **Registry**: the managed sources file and the configuration files are watched (their
  directories, since they are replaced by rename); collections are added, re-watched or
  dropped without restart. Dropping a collection never deletes its index content.
* **systemd**: ``sd_notify`` (``READY=1``, ``WATCHDOG=1``, ``STATUS=``, ``STOPPING=1``) over
  ``$NOTIFY_SOCKET`` with a plain AF_UNIX datagram socket.
* **Status file**: ``watch.status_file``, rewritten atomically every ``watch.heartbeat_s``.

Logs are logfmt lines on stderr (journald). File contents are never logged.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import json
import logging
import os
import select
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from .config import DEFAULTS
from .index import DEFAULT_EXCLUDED_DIRS

log = logging.getLogger("local_rag.watcher")

# ----------------------------------------------------------------------------- inotify ABI
# <sys/inotify.h>; values are part of the Linux user-space ABI.
IN_MODIFY = 0x00000002
IN_ATTRIB = 0x00000004
IN_CLOSE_WRITE = 0x00000008
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_UNMOUNT = 0x00002000
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ONLYDIR = 0x01000000
IN_DONT_FOLLOW = 0x02000000
IN_EXCL_UNLINK = 0x04000000
IN_ISDIR = 0x40000000
IN_NONBLOCK = os.O_NONBLOCK
IN_CLOEXEC = os.O_CLOEXEC

#: Mask of a source directory: file writes closed, moves, creations, deletions, and the
#: directory's own removal or move.
DIR_MASK = (IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_DELETE | IN_CREATE
            | IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR | IN_DONT_FOLLOW | IN_EXCL_UNLINK)
#: Mask of a directory holding a registry file (config.toml, sources.toml).
REGISTRY_MASK = IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_CREATE | IN_DELETE | IN_ONLYDIR

_EVENT = struct.Struct("iIII")          # int wd; uint32 mask, cookie, len; char name[len]

#: Temporary files of editors and tools: their final name arrives with IN_MOVED_TO or
#: IN_CLOSE_WRITE. vim: .x.swp, x~, 4913; emacs: .#x, #x#; JetBrains, gedit/GIO, LibreOffice,
#: browsers, rsync (.x.AbCdEf is not matched: rsync renames it, which is caught).
EDITOR_PATTERNS = ("*.swp", "*.swo", "*.swx", "*.swpx", "*~", ".#*", "#*#", "4913", "*.tmp", "*.temp",
                   "*.part", "*.crdownload", "*.kate-swp", "*___jb_tmp___", "*___jb_old___",
                   ".goutputstream-*", ".~lock.*#", "sed??????")

#: Filesystems whose changes may come from another host: inotify does not report them.
NETWORK_FS = frozenset({"nfs", "nfs4", "cifs", "smb3", "smbfs", "ncpfs", "9p", "ceph", "glusterfs",
                        "afs", "coda", "davfs", "lustre", "gpfs", "beegfs", "fuse", "sshfs",
                        "virtiofs", "vboxsf", "orangefs"})

MAX_PENDING = 200_000           # beyond that, a rescan is cheaper than a path list
MAX_ERRORS = 20
SHUTDOWN_FLUSH_S = 5.0
REGISTRY_SETTLE_S = 0.3
REGISTRY_CHECK_S = 2.0


def is_editor_temp(name: str) -> bool:
    return any(fnmatch(name, pat) for pat in EDITOR_PATTERNS)


def is_network_fs(fstype: str) -> bool:
    return fstype in NETWORK_FS or fstype.startswith("fuse.")


class Inotify:
    """Minimal inotify binding (Linux) through ctypes."""

    def __init__(self) -> None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.inotify_init1
        except (OSError, AttributeError):
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self._init1 = libc.inotify_init1
        self._init1.argtypes, self._init1.restype = [ctypes.c_int], ctypes.c_int
        self._add = libc.inotify_add_watch
        self._add.argtypes, self._add.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int
        self._rm = libc.inotify_rm_watch
        self._rm.argtypes, self._rm.restype = [ctypes.c_int, ctypes.c_int], ctypes.c_int
        fd = self._init1(IN_NONBLOCK | IN_CLOEXEC)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"inotify_init1: {os.strerror(err)}")
        self.fd = fd

    def fileno(self) -> int:
        return self.fd

    def add_watch(self, path: Path | str, mask: int) -> int:
        wd = self._add(self.fd, os.fsencode(str(path)), mask)
        if wd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(path))
        return wd

    def rm_watch(self, wd: int) -> None:
        self._rm(self.fd, wd)           # EINVAL when already gone (IN_IGNORED): harmless

    def read(self) -> list[tuple[int, int, int, str]]:
        """Every queued event as ``(wd, mask, cookie, name)``; ``[]`` when none."""
        chunks = []
        while True:
            try:
                data = os.read(self.fd, 65536)
            except BlockingIOError:
                break
            if not data:
                break
            chunks.append(data)
        return parse_events(b"".join(chunks))

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def parse_events(buf: bytes) -> list[tuple[int, int, int, str]]:
    """Decode a buffer of ``struct inotify_event`` records (name NUL-padded)."""
    out, off = [], 0
    while off + _EVENT.size <= len(buf):
        wd, mask, cookie, length = _EVENT.unpack_from(buf, off)
        off += _EVENT.size
        name = os.fsdecode(buf[off:off + length].split(b"\0", 1)[0])
        off += length
        out.append((wd, mask, cookie, name))
    return out


# ----------------------------------------------------------------------------- host facts


def read_max_user_watches() -> int | None:
    """``fs.inotify.max_user_watches``, or ``None`` when ``/proc/sys`` is not visible
    (systemd ``ProcSubset=pid``): the watcher then relies on ``ENOSPC``."""
    try:
        return int(Path("/proc/sys/fs/inotify/max_user_watches").read_text().strip())
    except (OSError, ValueError):
        return None


def _unescape_mount(field_: str) -> str:
    # /proc/self/mountinfo escapes space, tab, newline and backslash as \ooo.
    out, i = [], 0
    while i < len(field_):
        if field_[i] == "\\" and i + 4 <= len(field_) and field_[i + 1:i + 4].isdigit():
            out.append(chr(int(field_[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(field_[i])
            i += 1
    return "".join(out)


def parse_mountinfo(text: str) -> list[tuple[str, str]]:
    """``(mount point, filesystem type)`` pairs of a ``/proc/self/mountinfo`` text."""
    mounts = []
    for line in text.splitlines():
        parts = line.split()
        if "-" not in parts or len(parts) < 7:
            continue
        sep = parts.index("-", 6)
        if sep + 1 < len(parts):
            mounts.append((_unescape_mount(parts[4]), parts[sep + 1]))
    return mounts


def filesystem_type(path: Path, mountinfo: str | None = None) -> str:
    """Type of the filesystem holding ``path`` (longest mount-point prefix), or ``""``."""
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            try:                       # older kernels or restricted /proc
                mountinfo = "\n".join(f"0 0 0:0 / {f[1]} rw - {f[2]} {f[0]} rw"
                                      for f in (ln.split() for ln in Path("/proc/mounts").read_text().splitlines())
                                      if len(f) >= 3)
            except OSError:
                return ""
    best, fstype = "", ""
    p = str(path)
    for mnt, typ in parse_mountinfo(mountinfo):
        if (p == mnt or p.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
            best, fstype = mnt, typ
    return fstype


def count_dirs(root: Path, limit: int | None = None) -> int:
    """Directories a recursive watch of ``root`` needs (stops counting past ``limit``)."""
    n = 0
    for _dirpath, dirnames, _files in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in DEFAULT_EXCLUDED_DIRS]
        n += 1
        if limit is not None and n > limit:
            break
    return n


# ----------------------------------------------------------------------------- systemd


class SystemdNotifier:
    """``sd_notify(3)`` without libsystemd: one datagram per message to ``$NOTIFY_SOCKET``."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        env = os.environ if env is None else env
        addr = env.get("NOTIFY_SOCKET", "")
        self.address = ("\0" + addr[1:]) if addr.startswith("@") else addr
        self.sock: socket.socket | None = None
        if self.address:
            with contextlib.suppress(OSError):
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC)
        usec = env.get("WATCHDOG_USEC", "")
        pid = env.get("WATCHDOG_PID", "")
        self.watchdog_s = int(usec) / 1e6 if usec.isdigit() and (not pid or pid == str(os.getpid())) else 0.0

    def notify(self, message: str) -> bool:
        if self.sock is None:
            return False
        try:
            self.sock.sendto(message.encode(), self.address)
            return True
        except OSError as exc:
            log.debug(logfmt("sd_notify_failed", error=str(exc)))
            return False

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


# ----------------------------------------------------------------------------- logging


def _fmt_value(v: Any) -> str:
    if v is None:
        return '""'
    if isinstance(v, float):
        v = round(v, 3)
    s = str(v)
    if not s or any(c in s for c in ' "=\\\n\t'):
        return json.dumps(s, ensure_ascii=False)
    return s


def logfmt(event: str, **fields: Any) -> str:
    """``event=<name> key=value…``: one structured line, easy to filter in journald."""
    return " ".join([f"event={event}"] + [f"{k}={_fmt_value(v)}" for k, v in fields.items()])


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if not msg.startswith("event="):
            msg = logfmt("log", msg=msg)
        out = f"level={record.levelname.lower()} logger={record.name} {msg}"
        if record.exc_info:
            out += " exception=" + json.dumps(self.formatException(record.exc_info))
        return out


def setup_logging(verbose: bool = False) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.DEBUG if verbose else logging.INFO)


# ----------------------------------------------------------------------------- watcher


@dataclass
class CollectionState:
    name: str
    spec: dict[str, Any]
    key: tuple = ()
    root: Path | None = None
    mode: str = "disabled"                 # inotify | poll | disabled | error
    reason: str = ""
    dirs: dict[Path, int] = field(default_factory=dict)      # watched directory -> wd
    pending: set[str] = field(default_factory=set)
    rescan: bool = False
    last_event_mono: float = 0.0
    last_event_at: float | None = None
    last_index_at: float | None = None
    last_index_ok: bool | None = None
    last_error: str | None = None
    files_indexed: int = 0
    files_deleted: int = 0
    next_poll: float = 0.0
    next_retry: float = 0.0


_READ = object()


class Watcher:
    """Event loop of the watcher. ``run()`` blocks until ``stop()`` (or SIGTERM/SIGINT when
    ``install_signals``). Thread-safe accessors: ``status()``, ``stop()``."""

    def __init__(self, svc: Any, *, collections: list[str] | None = None, principal: Any = None,
                 max_user_watches: Any = _READ, mountinfo: str | None = None,
                 notifier: SystemdNotifier | None = None) -> None:
        self.svc = svc
        self.only = set(collections) if collections else None
        self.principal = principal or svc.local_principal()
        self._max_watches = max_user_watches
        self._mountinfo = mountinfo
        self.notifier = notifier or SystemdNotifier()
        self.ino = Inotify()
        self.lock = threading.RLock()
        self.cols: dict[str, CollectionState] = {}
        self.owners: dict[int, dict[str, Path]] = {}            # wd -> {collection: directory}
        self.registry: dict[int, tuple[Path, set[str]]] = {}     # wd -> (directory, file names)
        self.errors: list[dict[str, Any]] = []
        self.started_at = time.time()
        self.loop_alive = time.monotonic()
        self.busy_since: float | None = None
        self.reload_due: float | None = None
        self.next_registry_check = 0.0
        self._synced_cfg: dict[str, Any] | None = None     # svc.cfg object last synchronized
        self._stop = threading.Event()
        self._wake_r, self._wake_w = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self._keeper: threading.Thread | None = None

    # -- settings -------------------------------------------------------------------------
    def setting(self, key: str) -> Any:
        return (self.svc.cfg.get("watch") or {}).get(key, DEFAULTS["watch"][key])

    @property
    def enabled(self) -> bool:
        return bool(self.setting("enabled"))

    def max_user_watches(self) -> int | None:
        return read_max_user_watches() if self._max_watches is _READ else self._max_watches

    def watches_used(self) -> int:
        return len(set(self.owners) | set(self.registry))

    def retry_s(self) -> float:
        return min(60.0, max(1.0, float(self.setting("poll_fallback_s"))))

    def _error(self, message: str, collection: str | None = None) -> None:
        with self.lock:
            self.errors.append({"at": round(time.time(), 3), "collection": collection, "message": message})
            del self.errors[:-MAX_ERRORS]

    # -- watches ----------------------------------------------------------------------------
    def _add_dir(self, st: CollectionState, d: Path) -> None:
        wd = self.ino.add_watch(d, DIR_MASK)
        old = next((p for p, w in st.dirs.items() if w == wd and p != d), None)
        if old is not None:              # same inode re-watched under a new name (moved)
            del st.dirs[old]
        st.dirs[d] = wd
        self.owners.setdefault(wd, {})[st.name] = d

    def _add_tree(self, st: CollectionState, top: Path) -> None:
        """Watch ``top`` and its sub-directories. Raises ``OSError(ENOSPC)`` at the limit."""
        for dirpath, dirnames, _files in os.walk(top, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_EXCLUDED_DIRS)
            try:
                self._add_dir(st, Path(dirpath))
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise
                # Vanished meanwhile, unreadable, or a symlink (IN_DONT_FOLLOW, IN_ONLYDIR).
                log.debug(logfmt("watch_skipped", collection=st.name, path=dirpath, error=exc.strerror))
                dirnames[:] = []

    def _forget(self, st: CollectionState, prefix: Path | None = None) -> None:
        """Drop the watches of ``st`` (all, or those at/under ``prefix``)."""
        for d, wd in list(st.dirs.items()):
            if prefix is not None and d != prefix and prefix not in d.parents:
                continue
            del st.dirs[d]
            owners = self.owners.get(wd)
            if owners is not None:
                owners.pop(st.name, None)
                if not owners:
                    del self.owners[wd]
                    if wd not in self.registry:
                        self.ino.rm_watch(wd)

    def _to_poll(self, st: CollectionState, reason: str) -> None:
        self._forget(st)
        st.mode, st.reason, st.rescan = "poll", reason, True
        st.next_poll = time.monotonic() + float(self.setting("poll_fallback_s"))
        log.warning(logfmt("poll_fallback", collection=st.name, reason=reason,
                           interval_s=self.setting("poll_fallback_s")))

    def _to_error(self, st: CollectionState, message: str) -> None:
        self._forget(st)
        st.pending.clear()
        st.mode, st.last_error, st.last_index_ok = "error", message, False
        st.next_retry = time.monotonic() + self.retry_s()
        self._error(message, st.name)
        log.error(logfmt("collection_error", collection=st.name, error=message, retry_s=self.retry_s()))

    # -- collections ------------------------------------------------------------------------
    def _spec_key(self, spec: dict[str, Any]) -> tuple:
        return (spec.get("path"), tuple(spec.get("include") or ()), tuple(spec.get("exclude") or ()),
                spec.get("watch", True) is not False, self.enabled)

    def _setup(self, name: str, spec: dict[str, Any], *, rescan: bool,
               prev: CollectionState | None = None) -> CollectionState:
        st = CollectionState(name, spec, key=self._spec_key(spec))
        if prev is not None:                 # keep counters and history across re-setups
            for f in ("last_event_at", "last_index_at", "last_index_ok", "files_indexed", "files_deleted"):
                setattr(st, f, getattr(prev, f))
        self.cols[name] = st
        if not self.enabled or spec.get("watch", True) is False:
            st.mode, st.reason = "disabled", "watch.enabled = false" if not self.enabled else "watch = false"
            return st
        raw = spec.get("path")
        try:
            if not raw:
                raise ValueError("collections.<name>.path missing")
            root = Path(str(raw)).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise NotADirectoryError(f"{root} is not a directory")
        except (OSError, ValueError) as exc:
            self._to_error(st, f"source path unavailable: {exc}")
            return st
        st.root, st.last_error = root, None
        fstype = filesystem_type(root, self._mountinfo)
        if is_network_fs(fstype):
            self._to_poll(st, f"{fstype} filesystem: inotify does not see remote changes")
            st.rescan = rescan
            return st
        limit = self.max_user_watches()
        if limit is not None:
            available = limit - self.watches_used() - limit // 20      # leave 5% to other programs
            needed = count_dirs(root, max(available, 0))
            if needed > available:
                self._to_poll(st, f"fs.inotify.max_user_watches too low (more than {max(available, 0)} "
                                  "directories to watch, see docs/chapters/21-installation-operations.md)")
                st.rescan = rescan
                return st
        try:
            self._add_tree(st, root)
        except OSError:                       # ENOSPC
            self._to_poll(st, "inotify watch limit reached (ENOSPC)")
            st.rescan = rescan
            return st
        st.mode, st.reason, st.rescan = "inotify", "", rescan
        log.info(logfmt("collection_watched", collection=name, path=root, watched_dirs=len(st.dirs)))
        return st

    def sync_collections(self, *, initial: bool = False) -> None:
        """Bring the watched set in line with ``svc.cfg["collections"]``: add, re-watch, drop."""
        self._synced_cfg = self.svc.cfg
        desired = {n: (s or {}) for n, s in (self.svc.cfg.get("collections") or {}).items()
                   if self.only is None or n in self.only}
        with self.lock:
            for name in list(self.cols):
                if name not in desired:
                    self._forget(self.cols.pop(name))
                    log.info(logfmt("collection_removed", collection=name, index_content="kept"))
            for name, spec in desired.items():
                st = self.cols.get(name)
                if st is None:
                    self._setup(name, spec, rescan=bool(self.setting("rescan_on_start")) or not initial)
                    if not initial:
                        log.info(logfmt("collection_added", collection=name))
                elif st.key != self._spec_key(spec):
                    self._forget(st)
                    self._setup(name, spec, rescan=True, prev=st)
                    log.info(logfmt("collection_updated", collection=name, mode=self.cols[name].mode))
                else:
                    st.spec = spec
        if self.only:
            for missing in sorted(self.only - set(desired)):
                self._error(f"collection {missing!r} is not configured", missing)

    def _setup_registry(self) -> None:
        for wd, (_d, _n) in list(self.registry.items()):
            del self.registry[wd]
            if wd not in self.owners:
                self.ino.rm_watch(wd)
        files = [self.svc.sources_file, *self.svc.config_paths]
        by_dir: dict[Path, set[str]] = {}
        for f in files:
            by_dir.setdefault(f.parent, set()).add(f.name)
        for d, names in by_dir.items():
            try:
                wd = self.ino.add_watch(d, REGISTRY_MASK)
            except OSError as exc:            # missing directory: the 2 s mtime check covers it
                log.debug(logfmt("registry_unwatched", path=d, error=exc.strerror))
                continue
            prev = self.registry.get(wd)
            self.registry[wd] = (d, names | (prev[1] if prev else set()))

    def reload(self) -> None:
        warnings = self.svc.reload_config()
        for w in warnings:
            self._error(w)
        with self.lock:
            self._setup_registry()
        self.sync_collections()

    # -- events -----------------------------------------------------------------------------
    def handle(self, events: list[tuple[int, int, int, str]]) -> None:
        now_m, now = time.monotonic(), time.time()
        with self.lock:
            for wd, mask, _cookie, name in events:
                if mask & IN_Q_OVERFLOW:
                    log.warning(logfmt("queue_overflow", action="rescan"))
                    for st in self.cols.values():
                        if st.mode == "inotify":
                            st.rescan = True
                    continue
                reg = self.registry.get(wd)
                if reg is not None and name in reg[1]:
                    self.reload_due = now_m + REGISTRY_SETTLE_S
                owners = self.owners.get(wd)
                if mask & IN_IGNORED:
                    for cname, d in list((owners or {}).items()):
                        st = self.cols.get(cname)
                        if st is not None and st.dirs.get(d) == wd:
                            del st.dirs[d]
                    self.owners.pop(wd, None)
                    self.registry.pop(wd, None)
                    continue
                for cname, d in list((owners or {}).items()):
                    st = self.cols.get(cname)
                    if st is not None and st.mode == "inotify":
                        self._event(st, d, mask, name, now_m, now)

    def _event(self, st: CollectionState, d: Path, mask: int, name: str, now_m: float, now: float) -> None:
        if mask & (IN_DELETE_SELF | IN_MOVE_SELF | IN_UNMOUNT):
            if d == st.root:
                self._to_error(st, "collection root deleted, moved or unmounted")
            return                            # a sub-directory: its parent reports the change
        if not name:
            return
        p = d / name
        if mask & IN_ISDIR:
            if name in DEFAULT_EXCLUDED_DIRS:
                return
            if mask & (IN_CREATE | IN_MOVED_TO):
                try:
                    self._add_tree(st, p)     # may arrive already populated: index_paths walks it
                except OSError:
                    self._to_poll(st, "inotify watch limit reached (ENOSPC)")
                    return
            elif mask & IN_MOVED_FROM:
                self._forget(st, p)
            elif not mask & IN_DELETE:
                return
        else:
            if is_editor_temp(name):
                return
            if mask & IN_CREATE:
                # A regular file is announced by IN_CLOSE_WRITE; a symlink or a hard link is not.
                try:
                    lst = os.lstat(p)
                except OSError:
                    return
                if not (os.path.islink(p) or lst.st_nlink > 1):
                    return
            elif not mask & (IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_DELETE):
                return
        st.pending.add(str(p))
        st.last_event_mono, st.last_event_at = now_m, now
        if len(st.pending) > MAX_PENDING:
            st.pending.clear()
            st.rescan = True
        log.debug(logfmt("change", collection=st.name, path=p, mask=hex(mask)))

    # -- indexing ---------------------------------------------------------------------------
    @contextlib.contextmanager
    def _busy(self):
        self.busy_since = time.monotonic()
        try:
            yield
        finally:
            self.busy_since = None

    @staticmethod
    def collapse(paths: list[str]) -> list[str]:
        """Sorted paths without those under another listed path (a directory covers them)."""
        out: list[str] = []
        for p in sorted(paths):
            if out and (p == out[-1] or p.startswith(out[-1].rstrip("/") + "/")):
                continue
            out.append(p)
        return out

    def _run_batch(self, st: CollectionState) -> None:
        with self.lock:
            paths = self.collapse(list(st.pending))
            batch, rest = paths[:max(1, int(self.setting("max_batch")))], paths[max(1, int(self.setting("max_batch"))):]
            st.pending = set(rest)
        t0 = time.perf_counter()
        try:
            with self._busy():
                rep = self.svc.index_paths(st.name, batch, principal=self.principal)
        except FileNotFoundError as exc:
            with self.lock:
                self._to_error(st, f"source path unavailable: {exc}")
            return
        except Exception as exc:              # embeddings down, database busy...: next batch retries
            with self.lock:
                st.last_index_at, st.last_index_ok, st.last_error = time.time(), False, str(exc)
            self._error(f"indexing failed: {exc}", st.name)
            log.error(logfmt("batch_failed", collection=st.name, paths=len(batch), error=str(exc)))
            return
        with self.lock:
            st.last_index_at, st.last_index_ok, st.last_error = time.time(), True, None
            st.files_indexed += rep.indexed
            st.files_deleted += rep.deleted
        log.info(logfmt("batch", collection=st.name, paths=len(batch), indexed=rep.indexed,
                        deleted=rep.deleted, unchanged=rep.unchanged, chunks=rep.chunks,
                        embedded=getattr(rep, "embedded", 0), remaining=len(rest),
                        seconds=time.perf_counter() - t0))

    def _run_rescan(self, st: CollectionState) -> None:
        st.rescan = False
        st.pending.clear()
        t0 = time.perf_counter()
        try:
            with self._busy():
                if st.mode == "inotify" and st.root is not None:
                    with self.lock:
                        try:
                            self._add_tree(st, st.root)     # directories missed during an overflow
                        except OSError:
                            self._to_poll(st, "inotify watch limit reached (ENOSPC)")
                            st.rescan = False
                rep = self.svc.index_collection(st.name, st.root or st.spec.get("path"),
                                                principal=self.principal, trigger="watch")
        except FileNotFoundError as exc:
            with self.lock:
                self._to_error(st, f"source path unavailable: {exc}")
            return
        except Exception as exc:
            with self.lock:
                st.last_index_at, st.last_index_ok, st.last_error = time.time(), False, str(exc)
                if st.mode == "poll":
                    st.next_poll = time.monotonic() + float(self.setting("poll_fallback_s"))
            self._error(f"rescan failed: {exc}", st.name)
            log.error(logfmt("rescan_failed", collection=st.name, error=str(exc)))
            return
        with self.lock:
            st.last_index_at, st.last_index_ok, st.last_error = time.time(), True, None
            st.files_indexed += rep.indexed
            st.files_deleted += rep.deleted
        log.info(logfmt("rescan", collection=st.name, mode=st.mode, scanned=rep.scanned, indexed=rep.indexed,
                        deleted=rep.deleted, unchanged=rep.unchanged, seconds=time.perf_counter() - t0))

    def tick(self) -> None:
        """Time-driven work: registry reload, retries, polling, rescans, debounced batches."""
        now = time.monotonic()
        if self.reload_due is not None and now >= self.reload_due:
            self.reload_due = None
            self.reload()
        elif now >= self.next_registry_check:
            self.next_registry_check = now + REGISTRY_CHECK_S
            if self.svc.config_changed():
                self.reload()
            elif self.svc.cfg is not self._synced_cfg:     # reloaded by the service itself
                with self.lock:
                    self._setup_registry()
                self.sync_collections()
        debounce = float(self.setting("debounce_s"))
        for st in list(self.cols.values()):
            if self._stop.is_set() and not st.pending:
                continue
            if st.mode == "error" and now >= st.next_retry:
                with self.lock:
                    log.info(logfmt("collection_retry", collection=st.name))
                    self._setup(st.name, st.spec, rescan=True, prev=st)
                st = self.cols[st.name]
            if st.mode == "poll" and now >= st.next_poll:
                st.rescan = True
                st.next_poll = now + float(self.setting("poll_fallback_s"))
            if st.rescan and st.mode in ("inotify", "poll"):
                self._run_rescan(st)
            elif st.pending and time.monotonic() - st.last_event_mono >= debounce:
                self._run_batch(st)

    def next_timeout(self) -> float:
        """Seconds until the next time-driven work (at most 1 s)."""
        now, debounce = time.monotonic(), float(self.setting("debounce_s"))
        due = [now + 1.0]
        if self.reload_due is not None:
            due.append(self.reload_due)
        for st in self.cols.values():
            if st.rescan:
                due.append(now)
            if st.pending:
                due.append(st.last_event_mono + debounce)
            if st.mode == "poll":
                due.append(st.next_poll)
            if st.mode == "error":
                due.append(st.next_retry)
        return max(0.0, min(due) - now)

    # -- status -----------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Status document (CONTRACTS.md §2.1). Timestamps are Unix seconds (float)."""
        def ts(v: float | None) -> float | None:
            return round(v, 3) if v else None
        with self.lock:
            cols = {}
            for name, st in sorted(self.cols.items()):
                cols[name] = {
                    "path": str(st.root or st.spec.get("path") or ""), "mode": st.mode,
                    "watched_dirs": len(st.dirs), "pending": len(st.pending),
                    "last_event_at": ts(st.last_event_at), "last_index_at": ts(st.last_index_at),
                    "last_index_ok": st.last_index_ok, "last_error": st.last_error,
                    "files_indexed": st.files_indexed, "files_deleted": st.files_deleted,
                    "reason": st.reason,
                }
            return {"pid": os.getpid(), "started_at": ts(self.started_at), "heartbeat_at": ts(time.time()),
                    "inotify": {"max_user_watches": self.max_user_watches(), "watches_used": self.watches_used()},
                    "collections": cols, "errors": list(self.errors)}

    def write_status(self) -> None:
        path = Path(str(self.setting("status_file"))).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self.status(), fh, indent=1, sort_keys=True)
                    fh.write("\n")
                os.chmod(tmp, 0o640)
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
                raise
        except OSError as exc:
            log.error(logfmt("status_write_failed", path=path, error=exc.strerror or str(exc)))

    def status_line(self) -> str:
        with self.lock:
            modes: dict[str, int] = {}
            for st in self.cols.values():
                modes[st.mode] = modes.get(st.mode, 0) + 1
            pending = sum(len(st.pending) for st in self.cols.values())
        detail = ", ".join(f"{n} {m}" for m, n in sorted(modes.items())) or "no collection"
        return f"{len(self.cols)} collection(s): {detail}; {pending} pending path(s)"

    # -- keeper thread: heartbeat, status file, watchdog --------------------------------------
    def _keep(self) -> None:
        heartbeat = max(1.0, float(self.setting("heartbeat_s")))
        wd = self.notifier.watchdog_s
        next_status = next_wd = 0.0
        step = min(1.0, wd / 4) if wd else 1.0
        while not self._stop.wait(step):
            now = time.monotonic()
            if now >= next_status:
                self.write_status()
                self.notifier.notify("STATUS=" + self.status_line())
                heartbeat = max(1.0, float(self.setting("heartbeat_s")))
                next_status = now + heartbeat
            if wd and now >= next_wd:
                busy = self.busy_since
                # Healthy: the loop turned recently, or an indexing call is in progress
                # (bounded like the index timer: 6 h).
                if now - self.loop_alive < wd or (busy is not None and now - busy < 6 * 3600):
                    self.notifier.notify("WATCHDOG=1")
                next_wd = now + wd / 2

    # -- main loop --------------------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"x")

    def _on_signal(self, signum: int, _frame: Any) -> None:
        log.info(logfmt("signal", name=signal.Signals(signum).name))
        self.stop()

    def run_once(self) -> int:
        """One incremental pass over every enabled collection, then a status file. Exit code."""
        self.sync_collections(initial=True)
        for st in list(self.cols.values()):
            if st.mode in ("inotify", "poll"):
                self._run_rescan(st)
        self.write_status()
        return 1 if any(st.mode == "error" or st.last_index_ok is False for st in self.cols.values()) else 0

    def run(self, *, install_signals: bool = False) -> int:
        if install_signals:
            signal.signal(signal.SIGTERM, self._on_signal)
            signal.signal(signal.SIGINT, self._on_signal)
        with self.lock:
            self._setup_registry()
        self.sync_collections(initial=True)
        self.write_status()
        self.notifier.notify("READY=1\nSTATUS=" + self.status_line())
        log.info(logfmt("ready", collections=len(self.cols), watches=self.watches_used(),
                        max_user_watches=self.max_user_watches(),
                        watchdog_s=self.notifier.watchdog_s or None))
        self._keeper = threading.Thread(target=self._keep, name="watch-keeper", daemon=True)
        self._keeper.start()
        poller = select.poll()
        poller.register(self.ino.fd, select.POLLIN)
        poller.register(self._wake_r, select.POLLIN)
        try:
            while not self._stop.is_set():
                self.loop_alive = time.monotonic()
                ready = {fd for fd, _ in poller.poll(int(self.next_timeout() * 1000) + 1)}
                if self._wake_r in ready:
                    with contextlib.suppress(OSError):
                        os.read(self._wake_r, 512)
                if self.ino.fd in ready:
                    self.handle(self.ino.read())
                if not self._stop.is_set():
                    self.tick()
        finally:
            self.notifier.notify("STOPPING=1")
            self._flush()
            self._stop.set()
            if self._keeper is not None:
                self._keeper.join(timeout=5)
            self.write_status()
            log.info(logfmt("stopped"))
        return 0

    def _flush(self) -> None:
        """Process the pending batches on shutdown, while it stays quick."""
        deadline = time.monotonic() + SHUTDOWN_FLUSH_S
        with contextlib.suppress(Exception):
            self.handle(self.ino.read())
        for st in list(self.cols.values()):
            if not st.pending or time.monotonic() > deadline:
                continue
            if len(st.pending) > int(self.setting("max_batch")):
                log.info(logfmt("flush_skipped", collection=st.name, pending=len(st.pending)))
                continue
            self._run_batch(st)

    def close(self) -> None:
        self.ino.close()
        for fd in (self._wake_r, self._wake_w):
            with contextlib.suppress(OSError):
                os.close(fd)
        self.notifier.close()


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-rag watch",
                                description="Reindex changed files automatically (Linux inotify).")
    p.add_argument("--once", action="store_true",
                   help="one incremental pass over the watched collections, then exit")
    p.add_argument("-c", "--collection", action="extend", nargs="+", metavar="NAME",
                   help="watch only these collections (repeatable; default: all)")
    p.add_argument("--db", type=Path, help="SQLite index path (default: configuration)")
    p.add_argument("-v", "--verbose", action="store_true", help="log every change (debug level)")
    return p


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure (``--once``), 2 configuration error, 5 access denied."""
    from .config import ConfigError, config_files, load_config
    from .index import IndexError_
    from .service import RagService

    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if not sys.platform.startswith("linux"):
        log.error(logfmt("unsupported_platform", platform=sys.platform, hint="inotify is Linux-only"))
        return 2
    files = config_files()
    try:
        cfg = load_config(files)
    except ConfigError as exc:
        log.error(logfmt("config_error", error=str(exc)))
        return 2
    if args.db:
        cfg["paths"]["db"] = str(args.db)
    try:
        svc = RagService(cfg, config_paths=files)
    except IndexError_ as exc:
        log.error(logfmt("index_error", error=str(exc)))
        return 2
    principal = svc.local_principal()
    if not principal.admin:
        log.error(logfmt("access_denied", principal=principal.name,
                         hint="declare the service account with admin = true in security.users"))
        svc.close()
        return 5
    watcher = Watcher(svc, collections=args.collection, principal=principal)
    try:
        if args.once:
            return watcher.run_once()
        return watcher.run(install_signals=True)
    finally:
        watcher.close()
        svc.close()


if __name__ == "__main__":
    sys.exit(main())
