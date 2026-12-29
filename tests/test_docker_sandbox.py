"""Integration tests: each one tries to break a guardrail and checks that it holds.

Run with a Docker daemon available. Skipped otherwise.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from codeagent.config import SandboxLimits
from codeagent.sandbox import DockerSandbox, ensure_image


def _docker_up() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


pytestmark = [pytest.mark.docker, pytest.mark.skipif(not _docker_up(), reason="Docker daemon not running")]

LIMITS = SandboxLimits(memory="256m", pids=64, command_timeout_s=5, max_output_bytes=4_000)


@pytest.fixture(scope="module")
def image():
    return ensure_image()


@pytest.fixture
def sb(image):
    with DockerSandbox(LIMITS, image=image) as box:
        yield box


def test_runs_commands_as_unprivileged_user(sb):
    r = sb.exec("id -u && pwd")
    assert r.ok
    assert r.stdout.split() == ["1000", "/workspace"]


def test_command_timeout_kills_process_group(sb):
    r = sb.exec("sleep 30 & sleep 30; echo never", timeout_s=1)
    assert r.timed_out
    assert "never" not in r.stdout
    # Nothing from the killed command survives.
    assert "sleep" not in sb.exec("ps -eo comm").stdout


def test_background_jobs_do_not_outlive_their_command(sb):
    sb.exec("sleep 300 &")
    assert "sleep" not in sb.exec("ps -eo comm").stdout


def test_network_is_disabled(sb):
    r = sb.exec(
        "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)\"",
    )
    assert not r.ok
    assert "unreachable" in r.stderr.lower() or "error" in r.stderr.lower()


def test_memory_limit_kills_hogs(sb):
    r = sb.exec("python3 -c \"x = bytearray(600 * 1024 * 1024); print('allocated')\"")
    assert not r.ok
    assert "allocated" not in r.stdout


def test_pids_limit_stops_fork_floods(sb):
    r = sb.exec("for i in $(seq 200); do sleep 5 & done; wait", timeout_s=10)
    assert "fork" in r.stderr.lower() or "resource temporarily unavailable" in r.stderr.lower()


def test_root_filesystem_is_read_only(sb):
    r = sb.exec("touch /etc/pwned || touch /opt/sandbox/helper.py")
    assert not r.ok
    assert "read-only" in r.stderr.lower()


def test_workspace_has_a_disk_quota(sb):
    r = sb.exec("head -c 200M /dev/zero > /workspace/big.bin")
    assert not r.ok
    assert "no space" in r.stderr.lower()


def test_output_is_truncated_head_and_tail(sb):
    r = sb.exec("seq 1 100000")
    assert r.truncated
    assert r.stdout.startswith("1\n2\n")
    assert r.stdout.rstrip().endswith("100000")
    assert "bytes truncated" in r.stdout


def test_file_roundtrip_and_confinement(sb):
    sb.write_file("pkg/mod.py", "print('hi')\n")
    content, truncated = sb.read_file("/workspace/pkg/mod.py")
    assert content == "print('hi')\n" and not truncated
    assert "pkg/mod.py" in sb.list_dir()
    with pytest.raises(Exception):
        sb.read_file("/etc/passwd")


def test_symlink_cannot_leak_host_files_on_export(sb, tmp_path: Path):
    sb.exec("ln -s /etc/passwd /workspace/leak && echo data > /workspace/real.txt")
    sb.copy_out(tmp_path)
    assert (tmp_path / "real.txt").read_text() == "data\n"
    assert not (tmp_path / "leak").exists()
