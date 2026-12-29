"""Test doubles: a scripted fake Claude and an in-memory sandbox.

They implement the same methods as ClaudeClient and DockerSandbox, which is what lets the
whole agent loop and recovery path be tested offline, quickly and for free.
"""
from __future__ import annotations

import base64
import hashlib
import itertools
import posixpath
import shlex
from pathlib import Path
from types import SimpleNamespace as NS

from codeagent.llm import Reflection
from codeagent.sandbox import WORKSPACE, ExecResult, SandboxFileError
from codeagent.tools import EDITOR_NAME

_ids = itertools.count(1)


# ---- building fake model responses ---------------------------------------------------
def text(t: str):
    return NS(type="text", text=t)


def tool(name: str, **inp):
    return NS(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=inp)


def bash(command: str):
    return tool("bash", command=command)


def create(path: str, file_text: str):
    return tool(EDITOR_NAME, command="create", path=path, file_text=file_text)


def submit(test_command="python -m pytest -q tests", run_command="python app.py", outputs=(), summary="built it"):
    return tool("submit_result", test_command=test_command, run_command=run_command,
                outputs=list(outputs), summary=summary)


def usage(input_tokens=1000, output_tokens=200):
    return NS(input_tokens=input_tokens, output_tokens=output_tokens,
              cache_creation_input_tokens=0, cache_read_input_tokens=0)


def msg(*blocks, stop=None, use=None):
    if stop is None:
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return NS(content=list(blocks), stop_reason=stop, usage=use or usage(), stop_details=None)


class FakeLLM:
    """Plays one scripted list of responses per attempt. Records what it was sent."""

    def __init__(self, scripts, raise_on_attempt: dict | None = None, spec=None, reviews=()):
        self.scripts = [list(s) for s in scripts]
        self.raise_on_attempt = raise_on_attempt or {}
        self.attempt = -1
        self.first_prompts: list[str] = []
        self.last_messages: list = []
        self.reflection_prompts: list[str] = []
        self.spec = spec                  # build mode: what plan() returns
        self.reviews = list(reviews)      # build mode: what review() returns, in order
        self.plan_prompts: list[str] = []
        self.review_contents: list[list] = []
        self.tool_names: list[str] = []
        self.systems: list[str] = []

    def agent_turn(self, *, system, messages, tools, on_event=None):
        if len(messages) == 1:  # first turn of a new attempt
            self.attempt += 1
            self.first_prompts.append(messages[0]["content"])
            self.tool_names = [t["name"] for t in tools]
            self.systems.append(system)
        self.last_messages = messages
        if self.attempt in self.raise_on_attempt:
            raise self.raise_on_attempt[self.attempt]
        script = self.scripts[self.attempt]
        return script.pop(0) if script else msg(text("Done."))

    def reflect(self, prompt):
        self.reflection_prompts.append(prompt)
        r = Reflection(root_cause="the merge condition ignored touching intervals",
                       strategy="sort first, then merge when start <= previous end",
                       avoid=["editing the tests"])
        return r, usage(500, 100)

    def plan(self, prompt):
        self.plan_prompts.append(prompt)
        return self.spec, usage(800, 300)

    def review(self, content):
        self.review_contents.append(content)
        return self.reviews.pop(0), usage(3000, 300)


# ---- in-memory sandbox -----------------------------------------------------------------
def _norm(path: str) -> str:
    return posixpath.normpath(path if path.startswith("/") else posixpath.join(WORKSPACE, path))


class FakeSandbox:
    """Files live in a dict (str for text, bytes for binary). Commands go to `handler(command, sandbox)`."""

    instances: list["FakeSandbox"] = []

    def __init__(self, handler=None):
        self.files: dict[str, str | bytes] = {}
        self.handler = handler or (lambda cmd, sb: ExecResult(0, "", ""))
        self.commands: list[str] = []
        self.closed = False
        FakeSandbox.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True

    def exec(self, command, timeout_s=None):
        self.commands.append(command)
        if command.startswith("rm -rf -- "):
            target = command.removeprefix("rm -rf -- ").strip()
            for k in [k for k in self.files if k == target or k.startswith(target + "/")]:
                del self.files[k]
            return ExecResult(0, "", "")
        if command.startswith("rm -f -- "):
            self.files.pop(_norm(shlex.split(command)[3]), None)
            return ExecResult(0, "", "")
        if command.startswith("mkdir -p"):
            return ExecResult(0, "", "")
        return self.handler(command, self)

    def read_file(self, path, max_bytes=1_000_000):
        path = _norm(path)
        if path in self.files:
            content = self.files[path]
            if isinstance(content, bytes):
                content = content.decode(errors="replace")
            return content[:max_bytes], len(content) > max_bytes
        if path == WORKSPACE or any(k.startswith(path + "/") for k in self.files):
            raise SandboxFileError(f"{path} is a directory")
        raise SandboxFileError(f"file not found: {path}")

    def write_file(self, path, content):
        self.files[_norm(path)] = content

    def list_dir(self, path=WORKSPACE, max_depth=2):
        root = _norm(path)
        return sorted(posixpath.relpath(k, root) for k in self.files if k.startswith(root + "/"))

    def hash_tree(self, path):
        root = _norm(path)
        return {posixpath.relpath(k, root): hashlib.sha256(_bytes(v)).hexdigest()
                for k, v in self.files.items() if k.startswith(root + "/")}

    def stat(self, path):
        data = self.files.get(_norm(path))
        if data is None:
            return {"ok": True, "exists": False, "is_file": False, "size": 0, "head": b""}
        return {"ok": True, "exists": True, "is_file": True, "size": len(_bytes(data)), "head": _bytes(data)[:16]}

    def read_bytes(self, path, max_bytes=5_000_000):
        data = self.files.get(_norm(path))
        if data is None:
            raise SandboxFileError(f"file not found: {path}")
        return _bytes(data)

    def copy_in(self, src_dir: Path, dest: str):
        for f in sorted(Path(src_dir).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                self.files[f"{_norm(dest)}/{f.relative_to(src_dir).as_posix()}"] = f.read_text()

    def copy_out(self, dest_dir: Path):
        for k, v in self.files.items():
            if k.startswith(WORKSPACE + "/"):
                target = Path(dest_dir) / posixpath.relpath(k, WORKSPACE)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(_bytes(v))


def _bytes(v: str | bytes) -> bytes:
    return v if isinstance(v, bytes) else v.encode()


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64  # enough of a PNG for the magic-byte check
PNG_B64 = base64.b64encode(PNG).decode()
