#!/usr/bin/env python3
#
# Shared helper: run a build, bounded by what previous builds actually took.
# SPDX-License-Identifier: BSD-3-Clause

"""
Runs a subprocess with a timeout derived from measured history rather than
guessed.

The problem this solves is that an unbounded build hangs forever when
place-and-route wedges, and a generously fixed timeout costs that full wait
every time something goes wrong. Neither tells you quickly that a build is
stuck.

So durations are recorded per command family, and each run is allowed the
slowest previously observed time plus a margin. A build that overruns that is
not slow, it is stuck, and killing it early is the whole point.

The first run of anything has no history, so it gets a generous ceiling and is
recorded. From then on the bound tightens to what the machine has demonstrated
it can do.

    from subprocess_timeout_from_history import run_bounded
    result = run_bounded(["make"], family="firmware", cwd=ROOT)
"""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main_tree(root=ROOT):
    """The MAIN working tree, so every worktree shares one history (#435).

    A per-worktree history leaves every family at FIRST_RUN_LIMIT forever.
    """
    try:
        common = subprocess.run(
            ("git", "rev-parse", "--path-format=absolute", "--git-common-dir"),
            cwd=root, capture_output=True, text=True, check=True, timeout=10)
        main = Path(common.stdout.strip()).parent
        if (main / "scripts").is_dir():
            return main
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        pass
    return Path(root)


HISTORY = main_tree() / "tmp" / "build_times.json"

# Fraction added to the slowest observed run: limit = 3x the slowest. History is taken on an
# idle box; the shared dev box runs several agents, and 25% killed healthy sims. A hang is
# caught by the stall timeout, not by this backstop (house rule, awto-dan#53).
MARGIN = 2.0

# Ceiling for a family with no recorded history, in seconds. Generous because
# nothing is known yet; it is replaced by measurement after one successful run.
FIRST_RUN_LIMIT = 900.0

# Floor, so a family whose builds are fast does not end up with a bound so
# tight that normal jitter trips it.
MINIMUM_LIMIT = 30.0


def _load():
    if HISTORY.exists():
        try:
            return json.loads(HISTORY.read_text())
        except json.JSONDecodeError:
            # A corrupt history is not worth failing over: discard and rebuild.
            return {}
    return {}


@contextlib.contextmanager
def _history_lock():
    """Serialize read-modify-write of the shared history (#594).

    Agents run in parallel worktrees and share one file (#435), so two writers
    can load the same history and the later replace silently drops the earlier
    one's update. The kernel releases `flock` if a holder dies, so a crashed
    writer cannot wedge the others. Each open() is a separate file description,
    so the lock also excludes threads inside one process.
    """
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY.with_name(f"{HISTORY.name}.lock"), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _save(history):
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: worktrees now share this file, and a torn read discards it all.
    # Unique scratch per writer: two threads share a pid, and a shared scratch
    # name let one writer's replace pull the file out from under the other
    # (FileNotFoundError, #594).
    scratch = HISTORY.with_name(
        f"{HISTORY.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}")
    try:
        scratch.write_text(json.dumps(history, indent=2, sort_keys=True))
        os.replace(scratch, HISTORY)
    finally:
        scratch.unlink(missing_ok=True)


def _update(family, change):
    """Apply `change` to one family under the lock, then save (#594).

    Loading before the lock would let two concurrent writers overwrite each
    other's counts; the load, change and replace happen as one transaction.
    """
    with _history_lock():
        history = _load()
        change(history.setdefault(family, {}))
        _save(history)


def limit_for(family, floor=None):
    """The timeout this family should get, and why.

    `floor` raises the minimum for a caller that knows something history cannot:
    a build run beside seven others is slower than every run recorded alone, and
    a bound from those recordings would kill it while it was working (#295, #351).
    """
    floor = MINIMUM_LIMIT if floor is None else max(MINIMUM_LIMIT, floor)
    history = _load()
    recorded = history.get(family, {})
    slowest = recorded.get("slowest")

    if slowest is None:
        return max(FIRST_RUN_LIMIT, floor), "no history yet"

    bound = max(floor, slowest * (1 + MARGIN))
    return bound, f"slowest was {slowest:.0f}s, +{int(MARGIN*100)}%"


def record(family, elapsed):
    """Remember how long a SUCCESSFUL run of `family` took.

    Public because streamed runs (`devlog.spawn`) cannot go through
    `run_bounded` -- they need the child's output line by line -- but their
    bounds should tighten from measurement just the same.
    """
    def change(recorded):
        recorded["slowest"] = max(recorded.get("slowest", 0.0), elapsed)
        recorded["last"] = elapsed
        recorded["runs"] = recorded.get("runs", 0) + 1

    _update(family, change)


class KilledEarly(Exception):
    """A `watch` callback asked for the child to be stopped. Carries its reason."""


def _watched(proc, bound, started, watch, watch_every, family, command):
    """`communicate`, in slices, with `watch` between them.

    Retrying `communicate` after a `TimeoutExpired` is the documented way to
    wait again -- the reader threads keep going and nothing already read is
    lost.
    """
    while True:
        remaining = bound - (time.perf_counter() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, bound)
        try:
            return proc.communicate(timeout=min(watch_every, remaining))
        except subprocess.TimeoutExpired:
            reason = watch()
            if not reason:
                continue
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            elapsed = time.perf_counter() - started
            # Named the same way a timeout names itself, because a kill that
            # does not say why is the mystery this module exists to prevent.
            print(f"  STOPPED {family} at {elapsed:.0f}s: {reason}")
            raise KilledEarly(reason)


def _record_timeout(family, bound):
    """Raise the baseline after a kill, so the next attempt can finish.

    Records `timeouts` beside it: a family that keeps expiring is a hang, and
    the count is what distinguishes that from a design that simply grew.
    """
    def change(recorded):
        recorded["slowest"] = max(recorded.get("slowest", 0.0), bound)
        recorded["timeouts"] = recorded.get("timeouts", 0) + 1

    _update(family, change)


def run_bounded(command, *, family, cwd=None, env=None, capture=True,
                merge_stderr=False, floor=None, watch=None, watch_every=15.0):
    """Run `command`, killed if it overruns what this family has needed before.

    Returns the CompletedProcess, or None if it was killed. A killed run is
    deliberately not recorded: a hang is not evidence about how long a
    successful build takes.

    `merge_stderr` puts the child's stderr in `stdout`, for callers that log one
    interleaved stream rather than two.

    `watch` is called every `watch_every` seconds while the child runs. Return a
    reason from it to KILL the child early; return None to let it continue. It
    is how a run that is provably not going to succeed stops costing wall clock
    instead of waiting out its whole bound -- a diverging place-and-route is
    knowable a minute in and was being waited out for twenty (#540).

    `watch_every` of 15 s: a nextpnr router iteration is seconds, and the
    divergence rule needs three consecutive rises, so this sees several
    iterations per call. On expiry of the bound the timeout path below runs
    unchanged.
    """
    bound, reason = limit_for(family, floor)
    started = time.perf_counter()
    if merge_stderr:
        streams = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
    elif capture:
        streams = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    else:
        streams = {}

    # OWN SESSION, so the whole tree can be killed and not just the shell.
    # `subprocess.run`'s timeout kills the direct child only: an orphaned
    # nextpnr outlived its build by 1831 s and slowed every build after it
    # (#440).
    proc = subprocess.Popen(command, cwd=cwd, env=env, text=True,
                            start_new_session=True, **streams)
    try:
        if watch is None:
            stdout, stderr = proc.communicate(timeout=bound)
        else:
            stdout, stderr = _watched(proc, bound, started, watch, watch_every,
                                      family, command)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        # WHAT overran, the LIMIT and where it came from, and the ELAPSED. A
        # bound that expires without naming itself turns a hang into a mystery,
        # which is the failure this module exists to prevent (#295).
        print(f"  TIMEOUT {family}: killed at {bound:.0f}s ({reason}), "
              f"elapsed {time.perf_counter() - started:.0f}s")
        print(f"    {' '.join(str(part) for part in command)[:160]}")
        # A timeout is evidence the true duration is AT LEAST the bound, so
        # recording it can only loosen -- unlike a fast failure, which is why
        # the success path below is selective. Without this a design that grows
        # past 1.25x of its own history can never build again: every attempt is
        # killed and no attempt updates the baseline.
        _record_timeout(family, bound)
        return None

    result = subprocess.CompletedProcess(command, proc.returncode,
                                         stdout, stderr)
    elapsed = time.perf_counter() - started

    # Only successful runs update the history. A failing build can be much
    # faster than a working one -- synthesis errors out early -- and recording
    # it would tighten the bound until real builds start being killed.
    if result.returncode == 0:
        record(family, elapsed)

    return result


def report():
    """Print what has been learned, for inspection."""
    history = _load()
    if not history:
        print("no build history recorded yet")
        return

    print(f"  {'family':<24}{'slowest':>10}{'last':>10}{'runs':>6}{'bound':>9}")
    for family, recorded in sorted(history.items()):
        bound, reason = limit_for(family)
        floored = "floor" if "30" in f"{bound:.0f}" and recorded['slowest'] * 1.25 < MINIMUM_LIMIT else ""
        print(f"  {family:<24}{recorded['slowest']:>9.2f}s"
              f"{recorded.get('last', 0):>9.2f}s"
              f"{recorded.get('runs', 0):>6}{bound:>8.0f}s  {floored}")


if __name__ == "__main__":
    report()
