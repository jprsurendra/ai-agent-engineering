"""Tests for guards/safe_files.py, on a temporary folder."""
import os

import pytest

from guards.safe_files import SafeFolder, UnsafePath


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "attachments"
    root.mkdir()
    (root / "complaint.txt").write_text("The shoes are too tight. शिकायत", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("API_KEY=do-not-read", encoding="utf-8")
    (tmp_path / "attachments_old").mkdir()
    (tmp_path / "attachments_old" / "x.txt").write_text("old", encoding="utf-8")
    return SafeFolder(root, max_bytes=100)


def reason(folder, name):
    with pytest.raises(UnsafePath) as error:
        folder.read_text(name)
    return error.value.reason


def test_reads_a_normal_file(folder):
    assert folder.read_text("complaint.txt") == "The shoes are too tight. शिकायत"
    assert folder.list_names() == ["complaint.txt"]


@pytest.mark.parametrize("name, expected", [
    ("../secret.txt", "path_separator"),
    ("../attachments_old/x.txt", "path_separator"),
    ("/etc/passwd", "path_separator"),
    ("..\\secret.txt", "path_separator"),
    ("....txt", "path_separator"),
    (".env", "bad_name"),
    ("complaint.txt\x00.png", "bad_name"),
    ("", "bad_name"),
    ("run.sh", "suffix_not_allowed"),
    ("missing.txt", "not_found"),
])
def test_bad_names(folder, name, expected):
    assert reason(folder, name) == expected


def test_symlink_pointing_outside_is_refused(folder, tmp_path):
    os.symlink(tmp_path / "secret.txt", folder.root / "link.txt")
    assert reason(folder, "link.txt") == "outside_folder"
    assert "link.txt" not in folder.list_names()


def test_symlink_swapped_in_after_the_check_is_not_followed(folder, tmp_path, monkeypatch):
    # Simulate the race: the path is checked while it is a normal file, then replaced by a
    # symlink before open(). O_NOFOLLOW makes the open fail.
    target = folder.root / "late.txt"
    target.write_text("fine", encoding="utf-8")
    original = SafeFolder.path_for

    def check_then_swap(self, name):
        path = original(self, name)
        target.unlink()
        os.symlink(tmp_path / "secret.txt", target)
        return path

    monkeypatch.setattr(SafeFolder, "path_for", check_then_swap)
    assert reason(folder, "late.txt") == "cannot_open"


def test_fifo_is_refused(folder):
    os.mkfifo(folder.root / "pipe.txt")
    assert reason(folder, "pipe.txt") in ("not_a_regular_file", "cannot_open")


def test_too_large(folder):
    (folder.root / "big.txt").write_text("x" * 101, encoding="utf-8")
    assert reason(folder, "big.txt") == "too_large"


def test_not_utf8(folder):
    (folder.root / "bin.txt").write_bytes(b"\xff\xfe\x00bad")
    assert reason(folder, "bin.txt") == "not_utf8"


def test_error_message_never_contains_the_requested_path(folder):
    with pytest.raises(UnsafePath) as error:
        folder.read_text("../secret.txt")
    assert "secret" not in str(error.value)
