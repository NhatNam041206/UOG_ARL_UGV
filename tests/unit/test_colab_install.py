"""Tests for `install_package` (RV01-001): pinned install, one retry without constraints, and the
guard against replacing Colab's CUDA torch. The pip runner and the torch probe are fakes, so no
package is installed and no network is used."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from leafbot.data.colab import install_package

CUDA_BEFORE = {"torch": "2.8.0+cu126", "cuda": True, "ultralytics": None}
CUDA_AFTER_SAME = {"torch": "2.8.0+cu126", "cuda": True, "ultralytics": "8.4.162"}


class FakePip:
    """Records every call. `fail_when` decides, from the arguments, whether the call fails."""

    def __init__(self, fail_when: Any = lambda args: False) -> None:
        self.calls: list[list[str]] = []
        self.fail_when = fail_when

    def __call__(self, args: list[str], cwd: str | Path) -> tuple[int, str]:
        self.calls.append(list(args))
        if self.fail_when(args):
            return 1, "line one\nERROR: No matching distribution found for scipy==1.17.1\n"
        return 0, "Successfully installed leafbot-0.1.0\n"


def _probe(*states: dict[str, Any]):  # type: ignore[no-untyped-def]
    queue = list(states)

    def probe() -> dict[str, Any]:
        return queue.pop(0)

    return probe


def test_pinned_install_succeeds_without_retry(tmp_path: Path) -> None:
    pip = FakePip()
    summary = install_package(
        tmp_path,
        "constraints_colab.txt",
        runner=pip,
        probe=_probe(CUDA_BEFORE, CUDA_AFTER_SAME),
    )
    assert summary["pinned"] is True and summary["retried"] is False and summary["returncode"] == 0
    assert len(pip.calls) == 1
    assert pip.calls[0] == ["install", "-e", ".[train,web]", "-c", "constraints_colab.txt"]
    assert summary["versions"]["torch"] == "2.8.0+cu126"


def test_failed_pinned_install_retries_once_without_constraints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pip = FakePip(fail_when=lambda args: "-c" in args)
    summary = install_package(
        tmp_path,
        "constraints_colab.txt",
        runner=pip,
        probe=_probe(CUDA_BEFORE, CUDA_AFTER_SAME),
    )
    assert len(pip.calls) == 2
    assert pip.calls[0][-2:] == ["-c", "constraints_colab.txt"]
    assert pip.calls[1] == ["install", "-e", ".[train,web]"]
    assert summary["pinned"] is False and summary["retried"] is True and summary["returncode"] == 0
    out = capsys.readouterr().out
    assert "PIP FAILED WITH THE PINNED CONSTRAINTS" in out
    assert "No matching distribution found for scipy==1.17.1" in out
    assert "RETRYING WITHOUT CONSTRAINTS" in out
    assert "NOT pinned" in out


def test_install_fails_loudly_when_both_attempts_fail(tmp_path: Path) -> None:
    pip = FakePip(fail_when=lambda args: True)
    with pytest.raises(RuntimeError, match="pip install failed \\(exit 1\\)"):
        install_package(tmp_path, "constraints_colab.txt", runner=pip, probe=_probe(CUDA_BEFORE))
    assert len(pip.calls) == 2


def test_refuses_when_the_install_replaces_cuda_torch(tmp_path: Path) -> None:
    pip = FakePip()
    cpu_after = {"torch": "2.15.0+cpu", "cuda": False, "ultralytics": "8.4.224"}
    with pytest.raises(RuntimeError, match="the install replaced Colab's CUDA torch"):
        install_package(
            tmp_path, "constraints_colab.txt", runner=pip, probe=_probe(CUDA_BEFORE, cpu_after)
        )


def test_refuses_when_torch_version_changes_even_if_cuda_stays(tmp_path: Path) -> None:
    pip = FakePip()
    newer = {"torch": "2.9.0+cu128", "cuda": True, "ultralytics": "8.4.162"}
    with pytest.raises(RuntimeError, match="replaced Colab's CUDA torch"):
        install_package(tmp_path, None, runner=pip, probe=_probe(CUDA_BEFORE, newer))


def test_no_torch_before_install_is_not_a_replacement(tmp_path: Path) -> None:
    pip = FakePip()
    before = {"torch": None, "cuda": None}
    after = {"torch": "2.15.0+cpu", "cuda": False, "ultralytics": "8.4.162"}
    summary = install_package(tmp_path, None, runner=pip, probe=_probe(before, after))
    assert summary["pinned"] is False and summary["retried"] is False
    assert summary["versions"]["torch"] == "2.15.0+cpu"


def test_install_record_is_written_as_json(tmp_path: Path) -> None:
    pip = FakePip()
    record = tmp_path / "install_record.json"
    install_package(
        tmp_path,
        "constraints_colab.txt",
        record_path=record,
        runner=pip,
        probe=_probe(CUDA_BEFORE, CUDA_AFTER_SAME),
    )
    data = json.loads(record.read_text(encoding="utf-8"))
    assert data["pinned"] is True
    assert data["torch_before"]["torch"] == "2.8.0+cu126"
    assert data["constraints"] == "constraints_colab.txt"
