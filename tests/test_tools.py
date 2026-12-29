from codeagent.sandbox import ExecResult
from codeagent.tools import EDITOR_NAME, ToolExecutor
from fakes import FakeSandbox


def editor(ex, **inp):
    return ex.run(EDITOR_NAME, inp)


def make():
    sb = FakeSandbox(handler=lambda cmd, sb: ExecResult(1, "", "boom") if "fail" in cmd else ExecResult(0, "hi\n", ""))
    return sb, ToolExecutor(sb, command_timeout_s=5)


def test_create_view_and_edit_roundtrip():
    sb, ex = make()
    assert not editor(ex, command="create", path="app.py", file_text="a = 1\nb = 2\n").is_error
    view = editor(ex, command="view", path="/workspace/app.py")
    assert "     1\ta = 1" in view.content and "     2\tb = 2" in view.content

    out = editor(ex, command="str_replace", path="app.py", old_str="b = 2", new_str="b = 3")
    assert not out.is_error
    assert sb.files["/workspace/app.py"] == "a = 1\nb = 3\n"

    out = editor(ex, command="insert", path="app.py", insert_line=0, insert_text="import os")
    assert sb.files["/workspace/app.py"] == "import os\na = 1\nb = 3\n"


def test_str_replace_must_match_exactly_once():
    sb, ex = make()
    sb.write_file("x.py", "x = 1\nx = 1\n")
    assert "did not appear" in editor(ex, command="str_replace", path="x.py", old_str="y", new_str="z").content
    dup = editor(ex, command="str_replace", path="x.py", old_str="x = 1", new_str="x = 2")
    assert dup.is_error and "appears 2 times" in dup.content
    assert sb.files["/workspace/x.py"] == "x = 1\nx = 1\n"  # unchanged


def test_view_range_and_directories():
    sb, ex = make()
    sb.write_file("pkg/a.py", "\n".join(f"line{i}" for i in range(1, 11)))
    part = editor(ex, command="view", path="pkg/a.py", view_range=[3, 4]).content
    assert "line3" in part and "line4" in part and "line5" not in part
    listing = editor(ex, command="view", path="/workspace").content
    assert "pkg/a.py" in listing


def test_paths_outside_workspace_are_refused():
    _, ex = make()
    for path in ("/etc/passwd", "../../etc/passwd", "/workspace/../root/x"):
        out = editor(ex, command="view", path=path)
        assert out.is_error and "inside /workspace" in out.content


def test_invalid_input_is_reported_to_the_model():
    _, ex = make()
    out = ex.run(EDITOR_NAME, {"path": "a.py"})  # no command
    assert out.is_error and "Invalid input" in out.content
    assert ex.run("rm_rf_everything", {}).is_error


def test_bash_reports_exit_codes_without_marking_tool_errors():
    _, ex = make()
    ok = ex.run("bash", {"command": "echo hi"})
    assert ok.content.startswith("hi") and "[exit code 0]" in ok.content and not ok.failed
    bad = ex.run("bash", {"command": "fail please"})
    assert "[exit code 1]" in bad.content and not bad.is_error and bad.failed
