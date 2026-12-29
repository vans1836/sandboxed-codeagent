"""The agent's tools: Claude's built-in bash and text-editor tools, executed inside the sandbox.

These are Anthropic-defined, schema-less tools. Claude is trained on them, so they are more
reliable than home-made equivalents. The harness only has to implement what each call does.
"""
from __future__ import annotations

import json
import posixpath
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .sandbox import WORKSPACE, Sandbox, SandboxFileError

EDITOR_NAME = "str_replace_based_edit_tool"
MAX_VIEW_CHARS = 20_000
MAX_EDIT_FILE_BYTES = 1_000_000

BASH_TOOL = {"type": "bash_20250124", "name": "bash"}
EDITOR_TOOL = {"type": "text_editor_20250728", "name": EDITOR_NAME, "max_characters": MAX_VIEW_CHARS}
TOOLS = [BASH_TOOL, EDITOR_TOOL]  # fixed order: the tool list is part of the cached prompt prefix


class ToolError(Exception):
    """The call was understood but cannot be done. The message goes back to the model."""


# Tool inputs are model output: validate them before doing anything.
class BashInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    command: str | None = None
    restart: bool = False


class EditorInput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    command: Literal["view", "create", "str_replace", "insert"]
    path: str
    view_range: list[int] | None = None
    file_text: str | None = None
    old_str: str | None = None
    new_str: str | None = None
    insert_line: int | None = None
    insert_text: str | None = None


@dataclass
class ToolOutcome:
    content: str                 # what the model sees
    is_error: bool = False
    summary: str = ""            # one line, for the console, trace and post-mortem
    meta: dict = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.is_error or self.meta.get("exit_code", 0) != 0


def resolve_path(path: str) -> str:
    """Normalise a model-supplied path and keep it inside /workspace.
    (The in-container helper checks again after resolving symlinks.)"""
    path = path.strip()
    full = posixpath.normpath(path if path.startswith("/") else posixpath.join(WORKSPACE, path))
    if full != WORKSPACE and not full.startswith(WORKSPACE + "/"):
        raise ToolError(f"path must be inside {WORKSPACE}: {path}")
    return full


def action_key(name: str, tool_input: Any) -> str:
    """Canonical form of a call, used by the stuck detector to spot repeats."""
    return f"{name}:{json.dumps(tool_input, sort_keys=True, default=str)}"


def _numbered(lines: list[str], start: int) -> str:
    return "\n".join(f"{i:6}\t{line}" for i, line in enumerate(lines, start=start))


class ToolExecutor:
    def __init__(self, sandbox: Sandbox, command_timeout_s: float):
        self.sandbox = sandbox
        self.command_timeout_s = command_timeout_s

    def run(self, name: str, raw_input: Any) -> ToolOutcome:
        try:
            if name == "bash":
                return self._bash(BashInput.model_validate(raw_input))
            if name == EDITOR_NAME:
                return self._editor(EditorInput.model_validate(raw_input))
            return ToolOutcome(f"Unknown tool {name!r}.", is_error=True, summary=f"unknown tool {name}")
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'input'}: {err['msg']}" for err in e.errors())
            return ToolOutcome(f"Invalid input for {name}: {problems}", is_error=True, summary=f"{name}: invalid input")
        except (ToolError, SandboxFileError) as e:
            return ToolOutcome(f"Error: {e}", is_error=True, summary=f"{name}: error: {e}")
        # SandboxError (the sandbox itself broke) propagates: that is an infrastructure failure.

    # -- bash --------------------------------------------------------------------------
    def _bash(self, inp: BashInput) -> ToolOutcome:
        if inp.restart:
            return ToolOutcome(
                "Shell restarted. Note: every command already runs in a fresh shell in /workspace.",
                summary="bash: restart",
            )
        if not inp.command or not inp.command.strip():
            raise ToolError("no command given")
        res = self.sandbox.exec(inp.command, timeout_s=self.command_timeout_s)
        first_line = inp.command.strip().splitlines()[0][:120]
        status = "timeout" if res.timed_out else f"exit {res.exit_code}"
        return ToolOutcome(
            content=res.for_model(self.command_timeout_s),
            is_error=res.timed_out,
            summary=f"$ {first_line} -> {status}",
            meta={"exit_code": res.exit_code, "timed_out": res.timed_out, "duration_s": res.duration_s,
                  **({"error_line": _last_line(res.stderr or res.stdout)} if not res.ok else {})},
        )

    # -- text editor -------------------------------------------------------------------
    def _editor(self, inp: EditorInput) -> ToolOutcome:
        path = resolve_path(inp.path)
        handler = {
            "view": self._view,
            "create": self._create,
            "str_replace": self._str_replace,
            "insert": self._insert,
        }[inp.command]
        return handler(path, inp)

    def _read_whole(self, path: str) -> str:
        content, truncated = self.sandbox.read_file(path, MAX_EDIT_FILE_BYTES)
        if truncated:
            raise ToolError(f"{path} is larger than {MAX_EDIT_FILE_BYTES} bytes; edit it with bash instead")
        return content

    def _view(self, path: str, inp: EditorInput) -> ToolOutcome:
        try:
            content = self._read_whole(path)
        except SandboxFileError as e:
            if "is a directory" not in str(e):
                raise
            entries = self.sandbox.list_dir(path, max_depth=2)
            listing = "\n".join(entries) or "(empty directory)"
            return ToolOutcome(f"Files in {path} (2 levels deep, hidden files excluded):\n{listing}", summary=f"view {path}/")

        lines = content.splitlines()
        start, end = 1, len(lines)
        if inp.view_range:
            if len(inp.view_range) != 2:
                raise ToolError("view_range must be [start_line, end_line]")
            start, end = inp.view_range
            end = len(lines) if end == -1 else min(end, len(lines))
            if not 1 <= start <= max(end, 1):
                raise ToolError(f"invalid view_range {inp.view_range}: the file has {len(lines)} lines")
        text = _numbered(lines[start - 1:end], start) if lines else "(empty file)"
        if len(text) > MAX_VIEW_CHARS:
            text = text[:MAX_VIEW_CHARS] + "\n... [truncated: use view_range to see the rest]"
        return ToolOutcome(text, summary=f"view {path}")

    def _create(self, path: str, inp: EditorInput) -> ToolOutcome:
        if inp.file_text is None:
            raise ToolError("file_text is required for create")
        self.sandbox.write_file(path, inp.file_text)
        n = inp.file_text.count("\n") + (0 if inp.file_text.endswith("\n") else 1)
        return ToolOutcome(f"File created successfully at: {path}", summary=f"create {path} ({n} lines)")

    def _str_replace(self, path: str, inp: EditorInput) -> ToolOutcome:
        if not inp.old_str:
            raise ToolError("old_str is required and must not be empty")
        content = self._read_whole(path)
        count = content.count(inp.old_str)
        if count == 0:
            raise ToolError(f"No replacement was performed: old_str did not appear verbatim in {path}.")
        if count > 1:
            lines = sorted({content[: m].count("\n") + 1 for m in _find_all(content, inp.old_str)})
            raise ToolError(
                f"No replacement was performed: old_str appears {count} times (lines {lines}). "
                "Include more surrounding context so it is unique."
            )
        new_str = inp.new_str or ""
        offset = content.index(inp.old_str)
        updated = content.replace(inp.old_str, new_str, 1)
        self.sandbox.write_file(path, updated)
        first = content[:offset].count("\n")
        snippet_lines = updated.splitlines()
        lo, hi = max(0, first - 3), min(len(snippet_lines), first + new_str.count("\n") + 4)
        snippet = _numbered(snippet_lines[lo:hi], lo + 1)
        return ToolOutcome(
            f"The file {path} has been edited. Snippet of the result:\n{snippet}\n"
            "Review the change and make sure it is what you intended.",
            summary=f"str_replace {path} (line {first + 1})",
        )

    def _insert(self, path: str, inp: EditorInput) -> ToolOutcome:
        text = inp.insert_text if inp.insert_text is not None else inp.new_str
        if inp.insert_line is None or text is None:
            raise ToolError("insert needs insert_line and insert_text")
        lines = self._read_whole(path).splitlines(keepends=True)
        if not 0 <= inp.insert_line <= len(lines):
            raise ToolError(f"insert_line must be between 0 and {len(lines)}")
        if not text.endswith("\n"):
            text += "\n"
        if inp.insert_line == len(lines) and lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.insert(inp.insert_line, text)
        self.sandbox.write_file(path, "".join(lines))
        return ToolOutcome(
            f"Inserted text after line {inp.insert_line} of {path}.",
            summary=f"insert {path} (after line {inp.insert_line})",
        )


def _find_all(haystack: str, needle: str):
    start = 0
    while (i := haystack.find(needle, start)) != -1:
        yield i
        start = i + 1


def _last_line(text: str) -> str:
    """The most telling line of a failed command, usually the exception (shown live in the console)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""
