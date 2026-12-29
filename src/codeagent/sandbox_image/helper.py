#!/usr/bin/env python3
"""In-sandbox helper. Runs INSIDE the container as the unprivileged `agent` user.

Why this exists: the host never reads or writes sandbox files directly. Every command
and every file operation goes through this script via `docker exec`, so anything the
agent plants in /workspace (for example a symlink to ~/.ssh) can only ever resolve
inside the container's own filesystem, never on the host.

Every subcommand prints exactly one JSON object on stdout:
  exec  <timeout_s> <max_bytes>   run a bash command read from stdin
  read  <path> <max_bytes>        read a file (truncated to max_bytes)
  write <path>                    write stdin to a file, creating parent dirs
  ls    <path> <max_depth>        list a directory tree
  hash  <dir>                     sha256 of every regular file under dir
  stat  <path>                    does it exist, its size, its first 16 bytes
  readb64 <path> <max_bytes>      a binary file (such as a chart image), base64-encoded
"""
import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

WORKSPACE = "/workspace"
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "node_modules", ".venv"}


def emit(obj):
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()


def fail(msg):
    emit({"ok": False, "error": msg})
    sys.exit(0)


def confine(path):
    """Resolve `path` (relative paths are relative to /workspace) and refuse anything outside it."""
    full = os.path.realpath(os.path.join(WORKSPACE, path))
    if full != WORKSPACE and not full.startswith(WORKSPACE + os.sep):
        fail(f"path {path!r} is outside {WORKSPACE}")
    return full


def clip(path, max_bytes):
    """Return (text, total_size). Keeps the head and the tail when the file is too big:
    the start shows what ran, the end shows the error."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size <= max_bytes:
            data = f.read()
            return data.decode("utf-8", "replace"), size
        half = max_bytes // 2
        head = f.read(half)
        f.seek(size - half)
        tail = f.read()
    marker = f"\n\n... [{size - 2 * half} bytes truncated] ...\n\n"
    return head.decode("utf-8", "replace") + marker + tail.decode("utf-8", "replace"), size


def kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def cmd_exec(timeout_s, max_bytes):
    command = sys.stdin.read()
    out_fd, out_path = tempfile.mkstemp(prefix=".exec-out-", dir="/tmp")
    err_fd, err_path = tempfile.mkstemp(prefix=".exec-err-", dir="/tmp")
    timed_out = False
    start = time.monotonic()
    try:
        # start_new_session=True puts the command in its own process group, so on timeout
        # we can kill the command AND everything it spawned with one signal.
        proc = subprocess.Popen(
            ["/bin/bash", "-c", command],
            stdin=subprocess.DEVNULL,
            stdout=out_fd,
            stderr=err_fd,
            cwd=WORKSPACE,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(proc.pid)
            rc = proc.wait()
        # Reap leftover background jobs: every command is self-contained.
        kill_group(proc.pid)
        duration = time.monotonic() - start
        stdout, out_size = clip(out_path, max_bytes)
        stderr, err_size = clip(err_path, max_bytes)
    finally:
        os.close(out_fd)
        os.close(err_fd)
        for p in (out_path, err_path):
            try:
                os.unlink(p)
            except OSError:
                pass

    signal_name = None
    if rc < 0:  # killed by a signal, e.g. SIGKILL from the OOM killer
        signal_name = signal.Signals(-rc).name
        rc = 128 - rc
    emit({
        "ok": True,
        "exit_code": rc,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
        "signal": signal_name,
        "duration_s": round(duration, 3),
        "truncated": out_size > max_bytes or err_size > max_bytes,
    })


def cmd_read(path, max_bytes):
    full = confine(path)
    if os.path.isdir(full):
        fail(f"{path} is a directory")
    if not os.path.isfile(full):
        fail(f"file not found: {path}")
    size = os.path.getsize(full)
    with open(full, "rb") as f:
        data = f.read(max_bytes)
    if b"\x00" in data[:8192]:
        fail(f"{path} looks like a binary file")
    emit({"ok": True, "content": data.decode("utf-8", "replace"), "size": size, "truncated": size > max_bytes})


def cmd_write(path):
    full = confine(path)
    if os.path.isdir(full):
        fail(f"{path} is a directory")
    data = sys.stdin.buffer.read()
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "wb") as f:
        f.write(data)
    emit({"ok": True, "bytes": len(data)})


def cmd_ls(path, max_depth, limit=500):
    root = confine(path)
    if not os.path.isdir(root):
        fail(f"directory not found: {path}")
    entries = []
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        rel = os.path.relpath(dirpath, root)
        for d in dirnames:
            entries.append(os.path.normpath(os.path.join(rel, d)) + "/")
        for name in sorted(filenames):
            if not name.startswith("."):
                entries.append(os.path.normpath(os.path.join(rel, name)))
        if len(entries) > limit:
            break
    emit({"ok": True, "entries": sorted(entries)[:limit], "truncated": len(entries) > limit})


def cmd_hash(path):
    root = confine(path)
    hashes = {}
    if os.path.isdir(root):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                if os.path.islink(full) or not os.path.isfile(full):
                    hashes[rel] = "not-a-regular-file"
                    continue
                with open(full, "rb") as f:
                    hashes[rel] = hashlib.sha256(f.read()).hexdigest()
    emit({"ok": True, "hashes": hashes})


def cmd_stat(path):
    full = confine(path)
    if not os.path.exists(full):
        emit({"ok": True, "exists": False, "is_file": False, "size": 0, "head": ""})
        return
    is_file = os.path.isfile(full)
    head = b""
    if is_file:
        with open(full, "rb") as f:
            head = f.read(16)
    emit({"ok": True, "exists": True, "is_file": is_file,
          "size": os.path.getsize(full) if is_file else 0, "head": base64.b64encode(head).decode()})


def cmd_readb64(path, max_bytes):
    full = confine(path)
    if not os.path.isfile(full):
        fail(f"file not found: {path}")
    size = os.path.getsize(full)
    if size > max_bytes:
        fail(f"{path} is {size} bytes, over the {max_bytes} byte limit")
    with open(full, "rb") as f:
        emit({"ok": True, "size": size, "data": base64.b64encode(f.read()).decode()})


def main():
    if len(sys.argv) < 2:
        fail("missing subcommand")
    sub, args = sys.argv[1], sys.argv[2:]
    try:
        if sub == "exec":
            cmd_exec(float(args[0]), int(args[1]))
        elif sub == "read":
            cmd_read(args[0], int(args[1]))
        elif sub == "write":
            cmd_write(args[0])
        elif sub == "ls":
            cmd_ls(args[0], int(args[1]))
        elif sub == "hash":
            cmd_hash(args[0])
        elif sub == "stat":
            cmd_stat(args[0])
        elif sub == "readb64":
            cmd_readb64(args[0], int(args[1]))
        else:
            fail(f"unknown subcommand {sub!r}")
    except OSError as e:
        fail(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
