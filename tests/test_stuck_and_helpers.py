import io
import tarfile

from codeagent.sandbox import safe_extract
from codeagent.stuck import StuckDetector
from codeagent.verifier import pytest_summary


def test_repeating_the_same_call_and_result_is_stuck():
    d = StuckDetector()
    for _ in range(3):
        d.record("view:a.py", "same", failed=False)
        assert d.check() is None
    d.record("view:a.py", "same", failed=False)
    assert "same tool call 4 times" in d.check()


def test_repeating_a_failing_call_is_stuck_sooner():
    d = StuckDetector()
    for out in ("err 1", "err 2", "err 3"):  # different output, same failing action
        d.record("bash:pytest", out, failed=True)
    assert "failing" in d.check()


def test_alternating_between_two_calls_is_stuck():
    d = StuckDetector()
    for _ in range(3):
        d.record("view:a.py", "A", failed=False)
        d.record("bash:pytest", "B", failed=False)
    assert "alternated" in d.check()


def test_progress_is_not_stuck_and_reset_clears_history():
    d = StuckDetector()
    for i in range(10):
        d.record(f"edit:{i}", f"ok {i}", failed=False)
    assert d.check() is None
    for _ in range(4):
        d.record("x", "y", failed=False)
    d.reset()
    assert d.check() is None


def test_pytest_summary_line():
    out = "....F\nFAILED tests/test_a.py::test_x\n==== 1 failed, 4 passed in 0.12s ===="
    assert pytest_summary(out) == "1 failed, 4 passed in 0.12s"


def test_safe_extract_only_writes_plain_files(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        def add(name, data=b"x", kind=tarfile.REGTYPE, link=""):
            info = tarfile.TarInfo(name)
            info.type, info.linkname, info.size = kind, link, (len(data) if kind == tarfile.REGTYPE else 0)
            tf.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
        add("./ok/solution.py", b"print(1)")
        add("../escape.txt")
        add("/abs/path.txt")
        add("link", kind=tarfile.SYMTYPE, link="/etc/passwd")
        add("hard", kind=tarfile.LNKTYPE, link="/etc/passwd")
    dest = tmp_path / "out"
    written = safe_extract(buf.getvalue(), dest)
    assert written == ["ok/solution.py"]
    assert (dest / "ok" / "solution.py").read_text() == "print(1)"
    assert not (tmp_path / "escape.txt").exists()
    assert not (dest / "link").exists() and not (dest / "hard").exists()
