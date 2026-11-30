"""Path-limit tests for koda/tools/fs.py.

Design note: absolute and ``~`` paths are *mapped into* the workspace (``/etc/passwd``
-> ``{root}/etc/passwd``) rather than refused. Each test asserts the safe outcome:
the resolved path can never leave the root.
"""

from __future__ import annotations

import pytest

from koda.tools import fs


@pytest.fixture
def root(tmp_path, monkeypatch):
    jail = (tmp_path / "jail").resolve()
    jail.mkdir()
    monkeypatch.setattr(fs, "_ROOT", jail)
    fs._READ_CACHE.clear()
    (tmp_path / "secret.txt").write_text("TOP-SECRET")
    return jail


def _inside(p, root):
    p.relative_to(root)


def test_dotdot_escape_refused(root):
    with pytest.raises(ValueError, match="escapes"):
        fs._resolve("../secret.txt")


def test_nested_dotdot_escape_refused(root):
    (root / "sub").mkdir()
    with pytest.raises(ValueError, match="escapes"):
        fs._resolve("sub/../../secret.txt")


def test_absolute_dotdot_escape_refused(root):
    with pytest.raises(ValueError, match="escapes"):
        fs._resolve("/../secret.txt")


def test_backslash_dotdot_cannot_escape(root):
    # On POSIX a backslash is an ordinary filename character, so this is an
    # odd file name inside the root, never a parent-directory step.
    try:
        p = fs._resolve("..\\secret.txt")
    except ValueError as e:
        assert "escapes" in str(e)
    else:
        _inside(p, root)


def test_absolute_path_is_mapped_inside_root(root):
    p = fs._resolve("/etc/passwd")
    assert p == root / "etc" / "passwd"
    _inside(p, root)


def test_absolute_path_outside_root_cannot_read_real_file(root, tmp_path):
    out = fs.read_file.invoke({"file_path": str(tmp_path / "secret.txt")})
    assert "TOP-SECRET" not in out


def test_absolute_path_inside_root_accepted(root):
    (root / "a.txt").write_text("hi")
    assert fs._resolve(str(root / "a.txt")) == root / "a.txt"


def test_tilde_is_not_expanded(root):
    p = fs._resolve("~/x")
    assert p == root / "~" / "x"
    _inside(p, root)


def test_tilde_user_is_not_expanded(root):
    p = fs._resolve("~root/.ssh/id_rsa")
    _inside(p, root)
    assert not str(p).startswith("/root")


def test_symlink_file_pointing_outside_refused(root, tmp_path):
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(ValueError, match="symlink"):
        fs._resolve("link.txt")
    with pytest.raises(ValueError, match="symlink"):
        fs.read_file.invoke({"file_path": "link.txt"})


def test_symlink_directory_pointing_outside_refused(root, tmp_path):
    (root / "d").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        fs._resolve("d/secret.txt")


def test_write_through_symlink_refused(root, tmp_path):
    (root / "d").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        fs.write_file.invoke({"file_path": "d/new.txt", "content": "x"})
    assert not (tmp_path / "new.txt").exists()


def test_plain_relative_path_resolves(root):
    assert fs._resolve("a/b.txt") == root / "a" / "b.txt"
    assert fs._resolve("/") == root
