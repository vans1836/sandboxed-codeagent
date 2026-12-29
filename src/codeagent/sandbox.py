"""Sandboxes: isolated places where untrusted, model-written code runs.

`Sandbox` is the interface the rest of the system depends on. `DockerSandbox` implements it
with a locked-down container. Another backend (E2B, Firecracker, Modal) only needs to
implement the same methods.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import tarfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol

from .config import SandboxLimits

WORKSPACE = "/workspace"
IMAGE_DIR = Path(__file__).parent / "sandbox_image"
HELPER = "/opt/sandbox/helper.py"
LABEL = "codeagent.sandbox=1"


class SandboxError(RuntimeError):
    """Infrastructure failure: the sandbox itself broke (not the agent's code)."""


class SandboxFileError(Exception):
    """A file operation the agent asked for failed (missing file, bad path...). Sent back to the model."""


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0
    truncated: bool = False
    signal: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def for_model(self, timeout_s: float | None = None) -> str:
        """Render the result the way the model sees it."""
        parts = []
        if self.stdout:
            parts.append(self.stdout.rstrip("\n"))
        if self.stderr:
            parts.append(("[stderr]\n" if self.stdout else "") + self.stderr.rstrip("\n"))
        body = "\n".join(parts) if parts else "(no output)"
        status = f"[exit code {self.exit_code}]"
        if self.timed_out:
            status = f"[killed: exceeded the {timeout_s:g}s command time limit]" if timeout_s else "[killed: timed out]"
        elif self.signal == "SIGKILL":
            status += " [killed by SIGKILL, often the memory limit]"
        if self.truncated:
            status += " [output truncated]"
        return f"{body}\n{status}"


class Sandbox(Protocol):
    def exec(self, command: str, timeout_s: float | None = None) -> ExecResult: ...
    def read_file(self, path: str, max_bytes: int = 1_000_000) -> tuple[str, bool]: ...
    def write_file(self, path: str, content: str) -> None: ...
    def list_dir(self, path: str = WORKSPACE, max_depth: int = 2) -> list[str]: ...
    def hash_tree(self, path: str) -> dict[str, str]: ...
    def stat(self, path: str) -> dict: ...
    def read_bytes(self, path: str, max_bytes: int = 5_000_000) -> bytes: ...
    def copy_in(self, src_dir: Path, dest: str) -> None: ...
    def copy_out(self, dest_dir: Path) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "Sandbox": ...
    def __exit__(self, *exc) -> None: ...


# --------------------------------------------------------------------------------------
# Docker backend
# --------------------------------------------------------------------------------------

def image_tag() -> str:
    """Content-addressed tag: editing the Dockerfile or helper rebuilds automatically."""
    digest = hashlib.sha256()
    for name in ("Dockerfile", "helper.py"):
        digest.update((IMAGE_DIR / name).read_bytes())
    return f"codeagent-sandbox:{digest.hexdigest()[:12]}"


def _docker(args: list[str], *, input: bytes | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], input=input, capture_output=True, timeout=timeout)
    except FileNotFoundError as e:
        raise SandboxError("docker CLI not found. Install Docker Desktop.") from e
    except subprocess.TimeoutExpired as e:
        raise SandboxError(f"docker {args[0]} did not return within {timeout:g}s") from e


def ensure_image(force: bool = False, quiet: bool = True) -> str:
    tag = image_tag()
    if not force and _docker(["image", "inspect", tag]).returncode == 0:
        return tag
    cmd = ["docker", "build", "-t", tag, str(IMAGE_DIR)]
    proc = subprocess.run(cmd, capture_output=quiet, timeout=900)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace")[-2000:] if quiet else ""
        raise SandboxError(f"building the sandbox image failed:\n{detail}")
    return tag


def cleanup_containers() -> int:
    """Remove sandbox containers left behind by a crashed run."""
    ids = _docker(["ps", "-aq", "--filter", f"label={LABEL}"]).stdout.decode().split()
    if ids:
        _docker(["rm", "-f", *ids])
    return len(ids)


class DockerSandbox:
    """One locked-down container per attempt. Use as a context manager."""

    def __init__(self, limits: SandboxLimits, image: str | None = None, name: str | None = None):
        self.limits = limits
        self.image = image or ensure_image()
        self.name = name or f"codeagent-{uuid.uuid4().hex[:10]}"
        self.container_id: str | None = None

    # -- lifecycle ---------------------------------------------------------------------
    def run_args(self) -> list[str]:
        """The full `docker run` command line. Every flag is a guardrail."""
        lim = self.limits
        args = [
            "run", "--detach", "--rm",
            "--name", self.name,
            "--label", LABEL,
            "--network", lim.network,               # "none": no network interfaces besides loopback
            "--cpus", str(lim.cpus),                # CPU quota
            "--memory", lim.memory,                 # RAM cap ...
            "--memory-swap", lim.memory,            # ... with no extra swap
            "--pids-limit", str(lim.pids),          # fork-bomb protection
            "--ulimit", "nofile=1024:1024",
            "--read-only",                          # root filesystem is immutable
            "--tmpfs", f"/workspace:rw,exec,nosuid,nodev,size={lim.workspace_size},uid=1000,gid=1000,mode=0755",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,size={lim.tmp_size},uid=1000,gid=1000,mode=1777",
            "--cap-drop", "ALL",                    # no Linux capabilities
            "--security-opt", "no-new-privileges",  # setuid binaries cannot escalate
            "--user", "1000:1000",                  # never root
        ]
        if lim.runtime:
            args += ["--runtime", lim.runtime]
        return args + [self.image, "sleep", "infinity"]

    def start(self) -> "DockerSandbox":
        proc = _docker(self.run_args(), timeout=120)
        if proc.returncode != 0:
            raise SandboxError(f"could not start sandbox: {proc.stderr.decode(errors='replace').strip()}")
        self.container_id = proc.stdout.decode().strip()
        return self

    def close(self) -> None:
        if self.container_id:
            _docker(["rm", "-f", self.container_id], timeout=60)
            self.container_id = None

    def __enter__(self) -> "DockerSandbox":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- helper plumbing ---------------------------------------------------------------
    def _helper(self, args: list[str], stdin: bytes = b"", timeout: float = 60) -> dict:
        if not self.container_id:
            raise SandboxError("sandbox is not running")
        cmd = ["exec", "-i", "-u", "1000:1000", "-w", WORKSPACE, self.container_id, "python3", HELPER, *args]
        try:
            proc = _docker(cmd, input=stdin, timeout=timeout)
        except SandboxError:
            # The in-container timeout should always fire first. Reaching this backstop means
            # the sandbox is wedged, so destroy it rather than trust it.
            self.close()
            raise
        out = proc.stdout.decode(errors="replace").strip()
        try:
            return json.loads(out.splitlines()[-1]) if out else {}
        except json.JSONDecodeError:
            pass
        if proc.returncode == 137:
            return {"ok": False, "error": "killed (out of memory?)", "oom": True}
        raise SandboxError(
            f"sandbox helper failed (exit {proc.returncode}): {proc.stderr.decode(errors='replace')[-500:]}"
        )

    # -- the Sandbox interface ---------------------------------------------------------
    def exec(self, command: str, timeout_s: float | None = None) -> ExecResult:
        timeout = timeout_s or self.limits.command_timeout_s
        res = self._helper(
            ["exec", str(timeout), str(self.limits.max_output_bytes)],
            stdin=command.encode(),
            timeout=timeout + 30,
        )
        if res.get("oom"):
            return ExecResult(exit_code=137, stdout="", stderr="process killed: memory limit exceeded", signal="SIGKILL")
        if not res.get("ok"):
            raise SandboxError(res.get("error", "unknown helper error"))
        return ExecResult(
            exit_code=res["exit_code"],
            stdout=res["stdout"],
            stderr=res["stderr"],
            timed_out=res["timed_out"],
            duration_s=res["duration_s"],
            truncated=res["truncated"],
            signal=res.get("signal"),
        )

    def read_file(self, path: str, max_bytes: int = 1_000_000) -> tuple[str, bool]:
        res = self._helper(["read", path, str(max_bytes)])
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "read failed"))
        return res["content"], res["truncated"]

    def write_file(self, path: str, content: str) -> None:
        res = self._helper(["write", path], stdin=content.encode())
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "write failed"))

    def list_dir(self, path: str = WORKSPACE, max_depth: int = 2) -> list[str]:
        res = self._helper(["ls", path, str(max_depth)])
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "ls failed"))
        return res["entries"]

    def hash_tree(self, path: str) -> dict[str, str]:
        res = self._helper(["hash", path])
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "hash failed"))
        return res["hashes"]

    def stat(self, path: str) -> dict:
        res = self._helper(["stat", path])
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "stat failed"))
        res["head"] = base64.b64decode(res.get("head", ""))
        return res

    def read_bytes(self, path: str, max_bytes: int = 5_000_000) -> bytes:
        res = self._helper(["readb64", path, str(max_bytes)])
        if not res.get("ok"):
            raise SandboxFileError(res.get("error", "read failed"))
        return base64.b64decode(res["data"])

    def copy_in(self, src_dir: Path, dest: str) -> None:
        """Copy a trusted host directory into the sandbox (tar is unpacked inside the container)."""
        mk = self.exec(f"mkdir -p -- '{dest}'")
        if not mk.ok:
            raise SandboxError(f"mkdir {dest} failed: {mk.stderr}")
        data = make_tar(src_dir)
        proc = _docker(
            ["exec", "-i", "-u", "1000:1000", self.container_id, "tar", "-x", "-C", dest, "-f", "-"],
            input=data,
            timeout=120,
        )
        if proc.returncode != 0:
            raise SandboxError(f"copy into sandbox failed: {proc.stderr.decode(errors='replace')}")

    def copy_out(self, dest_dir: Path) -> None:
        """Export /workspace to the host. The archive is untrusted, so it is unpacked by safe_extract."""
        proc = _docker(
            ["exec", "-u", "1000:1000", self.container_id, "tar", "-c", "-C", WORKSPACE,
             "--exclude=__pycache__", "--exclude=.pytest_cache", "."],
            timeout=120,
        )
        if proc.returncode != 0:
            raise SandboxError(f"export failed: {proc.stderr.decode(errors='replace')}")
        safe_extract(proc.stdout, dest_dir)


# --------------------------------------------------------------------------------------
# Tar helpers
# --------------------------------------------------------------------------------------

def make_tar(src_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for path in sorted(src_dir.rglob("*")):
            if "__pycache__" in path.parts or path.is_symlink():
                continue
            info = tf.gettarinfo(str(path), arcname=str(path.relative_to(src_dir)))
            info.uid = info.gid = 1000
            info.uname = info.gname = "agent"
            info.mode = 0o755 if path.is_dir() else 0o644
            if path.is_file():
                with path.open("rb") as f:
                    tf.addfile(info, f)
            else:
                tf.addfile(info)
    return buf.getvalue()


def safe_extract(tar_bytes: bytes, dest_dir: Path, max_total_bytes: int = 64_000_000, max_files: int = 5_000) -> list[str]:
    """Unpack an UNTRUSTED tar. Only plain files and directories are written; symlinks,
    hardlinks, devices, absolute paths and `..` components are skipped."""
    dest = dest_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    total = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf:
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            target = (dest / rel).resolve()
            if target != dest and not target.is_relative_to(dest):
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                total += member.size
                if total > max_total_bytes or len(written) >= max_files:
                    raise SandboxError("exported workspace exceeds size limits")
                src = tf.extractfile(member)
                if src is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read())
                target.chmod(0o644)
                written.append(str(rel))
    return written
