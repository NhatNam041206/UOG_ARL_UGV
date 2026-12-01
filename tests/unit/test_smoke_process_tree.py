"""P9b: kill_process_tree kills the child that holds the log open, so the log can be removed.

A parent process starts a child that inherits the same log handle (the layout of a venv
launcher on Windows). Killing only the parent must not be enough: the child has to die too,
and the log has to be deletable afterwards.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import psutil

from leafbot.testing.smoke import kill_process_tree

PARENT_CODE = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "print('CHILD_PID', child.pid, flush=True)\n"
    "time.sleep(120)\n"
)


def _wait_for_child_pid(log_path: Path, timeout_s: float = 30.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CHILD_PID"):
                return int(line.split()[1])
        time.sleep(0.05)
    raise AssertionError("child process did not report its pid")


def test_kill_process_tree_kills_child_and_releases_log(tmp_path: Path) -> None:
    log_path = tmp_path / "subproc.log"
    with log_path.open("w+", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-c", PARENT_CODE],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        try:
            child_pid = _wait_for_child_pid(log_path)
            assert psutil.pid_exists(child_pid)
            kill_process_tree(proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)

    assert proc.poll() is not None
    assert not psutil.pid_exists(child_pid), "child survived the tree kill"
    # On Windows this raises PermissionError while any process still holds the file open.
    log_path.unlink()
    assert not log_path.exists()


def test_kill_process_tree_is_safe_on_an_already_exited_process() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=30)
    kill_process_tree(proc)  # must not raise
    assert proc.returncode == 0


def test_kill_process_tree_kills_several_children(tmp_path: Path) -> None:
    n_children = 2
    code = (
        "import subprocess, sys, time\n"
        f"kids = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])"
        f" for _ in range({n_children})]\n"
        "print('CHILD_PID', ' '.join(str(k.pid) for k in kids), flush=True)\n"
        "time.sleep(120)\n"
    )
    log_path = tmp_path / "many.log"
    with log_path.open("w+", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-c", code], stdout=log_fh, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 30
            pids: list[int] = []
            while time.monotonic() < deadline and len(pids) < n_children:
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("CHILD_PID"):
                        pids = [int(x) for x in line.split()[1:]]
                time.sleep(0.05)
            assert len(pids) == n_children
            kill_process_tree(proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
    assert all(not psutil.pid_exists(pid) for pid in pids)
    log_path.unlink()
