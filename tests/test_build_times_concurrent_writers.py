"""Concurrent writers to the shared build history do not race (#594)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tools"))
import subprocess_timeout_from_history as sth  # noqa: E402


@pytest.fixture
def history(tmp_path, monkeypatch):
    target = tmp_path / "tmp" / "build_times.json"
    monkeypatch.setattr(sth, "HISTORY", target)
    return target


def test_threads_writing_at_once_keep_every_run(history):
    """Threads share a pid: the old scratch name collided and one replace failed."""
    workers = 8
    rounds = 25
    barrier = threading.Barrier(workers)
    errors = []

    def writer():
        try:
            for _ in range(rounds):
                barrier.wait(timeout=30)
                sth.record("sim", 1.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    saved = json.loads(history.read_text())
    assert saved["sim"]["runs"] == workers * rounds


def test_processes_writing_at_once_do_not_lose_updates(history):
    """Parallel worktrees write the same file; no update may be overwritten."""
    workers = 4
    rounds = 15
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import subprocess_timeout_from_history as sth\n"
        "sth.HISTORY = Path(sys.argv[2])\n"
        "for _ in range(int(sys.argv[3])):\n"
        "    sth.record('sim', 2.0)\n"
        "    sth._record_timeout('firmware', 60.0)\n"
    )
    tools = str(Path(__file__).resolve().parents[1] / "scripts" / "tools")
    procs = [subprocess.Popen((sys.executable, "-c", code, tools, str(history), str(rounds)))
             for _ in range(workers)]
    for proc in procs:
        assert proc.wait(timeout=60) == 0

    saved = json.loads(history.read_text())
    assert saved["sim"]["runs"] == workers * rounds
    assert saved["firmware"]["timeouts"] == workers * rounds
