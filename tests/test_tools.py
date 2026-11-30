"""Tests for coding_agent/tools.py: multi_edit, read-only git, detectors, background bash."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from coding_agent import tools

# ── multi_edit ─────────────────────────────────────────────────────────


def _edit(path: Path, *pairs: tuple[str, str]) -> str:
    return tools.multi_edit.invoke(
        {"path": str(path), "edits": [{"old": o, "new": n} for o, n in pairs]}
    )


def test_multi_edit_applies_in_order(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("alpha beta")
    # The second edit only matches because the first one ran.
    out = _edit(f, ("alpha", "gamma"), ("gamma beta", "done"))
    assert out.startswith("applied 2 edits")
    assert f.read_text() == "done"


def test_multi_edit_missing_find_string_writes_nothing(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one two")
    out = _edit(f, ("one", "1"), ("absent", "x"))
    assert "[error] edit 2" in out and "matched 0 times" in out
    assert f.read_text() == "one two"


def test_multi_edit_repeated_find_string_writes_nothing(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x x")
    out = _edit(f, ("x", "y"))
    assert "[error] edit 1" in out and "matched 2 times" in out
    assert f.read_text() == "x x"


def test_multi_edit_missing_file(tmp_path):
    assert "file not found" in _edit(tmp_path / "nope.txt", ("a", "b"))


def test_multi_edit_noop(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("same")
    assert "no changes" in _edit(f, ("same", "same"))


# ── git / git_diff are read-only ───────────────────────────────────────


@pytest.fixture
def git_calls(monkeypatch):
    calls: list[list[str]] = []

    def fake(args, cwd="."):
        calls.append(list(args))
        return "ok"

    monkeypatch.setattr(tools, "_git", fake)
    return calls


@pytest.mark.parametrize("sub", ["commit", "push", "reset", "checkout", "add", "rm",
                                 "stash", "merge", "rebase", "clean", "apply", "fetch"])
def test_git_refuses_mutating_subcommand(git_calls, sub):
    out = tools.git.invoke({"subcommand": sub, "extra_args": ""})
    assert "[error]" in out and "whitelist" in out
    assert git_calls == []


@pytest.mark.parametrize("sub,args", [
    ("branch", "-D feature"),
    ("branch", "-d feature"),
    ("branch", "--delete feature"),
    ("branch", "--del feature"),          # abbreviated long flag
    ("branch", "-dD feature"),            # combined short flags
    ("branch", "-m old new"),
    ("branch", "newbranch"),
    ("branch", "--set-upstream-to=origin/main"),
    ("tag", "v1"),
    ("tag", "-d v1"),
    ("tag", "-a v1 -m msg"),
    ("config", "user.name evil"),
    ("config", "--unset user.name"),
    ("config", "--get user.name --unset user.email"),
    ("remote", "add o http://x"),
    ("remote", "remove o"),
    ("remote", "set-url o http://x"),
    ("reflog", "expire --all"),
    ("reflog", "delete HEAD@{0}"),
    ("log", "--output=/tmp/koda-pwn"),
    ("log", "--output /tmp/koda-pwn"),
    ("log", "--out=/tmp/koda-pwn"),       # abbreviated option prefix
    ("log", "--ou=/tmp/koda-pwn"),
    ("show", "--output=/tmp/koda-pwn HEAD"),
])
def test_git_refuses_mutating_flags(git_calls, sub, args):
    out = tools.git.invoke({"subcommand": sub, "extra_args": args})
    assert out.startswith("[error]"), out
    assert git_calls == []


@pytest.mark.parametrize("sub,args", [
    ("status", "--short --branch"),
    ("log", "-5 --oneline"),
    ("log", "--pretty=format:'%h %s'"),
    ("show", "HEAD"),
    ("branch", ""),
    ("branch", "-a"),
    ("branch", "-vv"),
    ("branch", "--show-current"),
    ("branch", "--list 'feat*'"),
    ("branch", "--contains HEAD"),
    ("tag", ""),
    ("tag", "-l 'v*'"),
    ("tag", "-n5"),
    ("remote", "-v"),
    ("remote", "get-url origin"),
    ("config", "--get user.name"),
    ("config", "--list"),
    ("reflog", ""),
    ("rev-parse", "HEAD"),
])
def test_git_allows_read_only_calls(git_calls, sub, args):
    assert tools.git.invoke({"subcommand": sub, "extra_args": args}) == "ok"
    assert len(git_calls) == 1 and git_calls[0][0] == sub


def test_git_diff_builds_read_only_args(git_calls):
    tools.git_diff.invoke({"staged": True, "file": "a.py"})
    tools.git_diff.invoke({})
    assert git_calls == [["diff", "--cached", "--", "a.py"], ["diff"]]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_and_git_diff_on_real_repo(tmp_path):
    def run(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (tmp_path / "f.txt").write_text("one\n")
    run("add", "f.txt")
    run("commit", "-qm", "first")
    (tmp_path / "f.txt").write_text("two\n")

    assert "M f.txt" in tools.git.invoke(
        {"subcommand": "status", "extra_args": "--short", "path": str(tmp_path)}
    )
    assert "+two" in tools.git_diff.invoke({"path": str(tmp_path)})
    out = tools.git.invoke(
        {"subcommand": "log", "extra_args": "--output=pwn.txt", "path": str(tmp_path)}
    )
    assert out.startswith("[error]") and not (tmp_path / "pwn.txt").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_branch_creation_refused_on_real_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    out = tools.git.invoke(
        {"subcommand": "branch", "extra_args": "sneaky", "path": str(tmp_path)}
    )
    assert out.startswith("[error]")
    refs = subprocess.run(["git", "branch", "--list", "sneaky"], cwd=tmp_path,
                          capture_output=True, text=True).stdout
    assert refs == ""


# ── detectors ──────────────────────────────────────────────────────────


def test_detect_test_framework(tmp_path):
    d = tools._detect_test_framework
    assert d(tmp_path) == ""
    (tmp_path / "go.mod").write_text("module x")
    assert d(tmp_path) == "go"
    (tmp_path / "Cargo.toml").write_text("")
    assert d(tmp_path) == "cargo"
    (tmp_path / "package.json").write_text('{"scripts": {"test": "x"}}')
    assert d(tmp_path) == "npm-test"
    (tmp_path / "package.json").write_text('{"devDependencies": {"jest": "1"}}')
    assert d(tmp_path) == "jest"
    (tmp_path / "tests").mkdir()
    assert d(tmp_path) == "pytest"


def test_detect_test_framework_pytest_via_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    assert tools._detect_test_framework(tmp_path) == "pytest"


def test_detect_type_checker(tmp_path):
    d = tools._detect_type_checker
    assert d(tmp_path) == ""
    (tmp_path / "tsconfig.json").write_text("{}")
    assert d(tmp_path) == "tsc"
    (tmp_path / "pyrightconfig.json").write_text("{}")
    assert d(tmp_path) == "pyright"
    (tmp_path / "mypy.ini").write_text("")
    assert d(tmp_path) == "mypy"


def test_detect_type_checker_pyproject(tmp_path):
    pp = tmp_path / "pyproject.toml"
    pp.write_text("[tool.pyright]\n")
    assert tools._detect_type_checker(tmp_path) == "pyright"
    pp.write_text("[tool.mypy]\n")
    assert tools._detect_type_checker(tmp_path) == "mypy"
    pp.write_text("[project]\nname='x'\n")
    (tmp_path / "m.py").write_text("")
    assert tools._detect_type_checker(tmp_path) == "mypy"


def test_detect_linter(tmp_path):
    d = tools._detect_linter
    assert d(tmp_path) == ""
    (tmp_path / "package.json").write_text("{}")
    assert d(tmp_path) == "eslint"
    (tmp_path / "eslint.config.js").write_text("")
    assert d(tmp_path) == "eslint"
    (tmp_path / "ruff.toml").write_text("")
    assert d(tmp_path) == "ruff"


def test_detect_linter_python_fallbacks(tmp_path):
    (tmp_path / "x.py").write_text("")
    assert tools._detect_linter(tmp_path) == "ruff"
    other = tmp_path / "sub"
    other.mkdir()
    (other / "pyproject.toml").write_text("[tool.ruff]\n")
    assert tools._detect_linter(other) == "ruff"


# ── background bash ────────────────────────────────────────────────────


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); treat it as dead when /proc says so.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(autouse=True)
def _bg_teardown():
    yield
    tools._cleanup_background_procs()


def _pid(started: str) -> int:
    return int(started.split("pid=")[1].split(":")[0])


def test_background_start_read_output_then_exit(tmp_path):
    started = tools.bash_background.invoke({"command": "echo hello; echo oops 1>&2",
                                            "path": str(tmp_path)})
    bash_id = started.split("bash_id=")[1].split()[0]
    assert _wait(lambda: tools._BG_PROCS[bash_id].proc.poll() is not None)
    assert _wait(lambda: tools._BG_PROCS[bash_id]._chars >= len("hello\n[stderr] oops\n"))
    out = tools.bash_output.invoke({"bash_id": bash_id})
    assert "hello" in out and "[stderr] oops" in out and "exited (code 0)" in out
    # Exited processes are dropped from the registry once delivered.
    assert bash_id not in tools._BG_PROCS
    assert "unknown bash_id" in tools.bash_output.invoke({"bash_id": bash_id})


def test_background_kill_stops_process(tmp_path):
    started = tools.bash_background.invoke({"command": "sleep 30", "path": str(tmp_path)})
    bash_id = started.split("bash_id=")[1].split()[0]
    pid = _pid(started)
    assert _alive(pid)
    assert "running" in tools.bash_output.invoke({"bash_id": bash_id})
    assert tools.kill_bash.invoke({"bash_id": bash_id}).startswith("killed")
    assert _wait(lambda: not _alive(pid))
    assert bash_id not in tools._BG_PROCS
    assert "unknown bash_id" in tools.kill_bash.invoke({"bash_id": bash_id})


def test_background_kill_reaches_children_of_exited_shell(tmp_path):
    """Failing test for the cleanup bug: the shell exits, its child keeps running."""
    marker = tmp_path / "child.pid"
    cmd = f"sleep 30 & echo $! > {marker}"
    started = tools.bash_background.invoke({"command": cmd, "path": str(tmp_path)})
    bash_id = started.split("bash_id=")[1].split()[0]
    assert _wait(lambda: marker.exists() and marker.read_text().strip())
    child = int(marker.read_text())
    assert _wait(lambda: tools._BG_PROCS[bash_id].proc.poll() is not None)  # shell reaped
    assert _alive(child)
    tools.kill_bash.invoke({"bash_id": bash_id})
    assert _wait(lambda: not _alive(child))


def test_background_cleanup_on_exit_kills_everything(tmp_path):
    started = tools.bash_background.invoke({"command": "sleep 30", "path": str(tmp_path)})
    pid = _pid(started)
    assert _alive(pid)
    tools._cleanup_background_procs()
    assert tools._BG_PROCS == {}
    assert _wait(lambda: not _alive(pid))


def test_background_rejects_empty_command():
    assert tools.bash_background.invoke({"command": "  "}).startswith("[error]")
