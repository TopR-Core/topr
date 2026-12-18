# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import os
import stat
import sys

import pytest
import requests

from topr_core.datapool import read_data


class _Response:
    ok = True
    status_code = 200

    def __init__(self, chunks):
        self._chunks = chunks

    def iter_content(self, chunk_size):
        for chunk in self._chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    """Point the datapool at a temporary directory instead of the installed package."""
    monkeypatch.setattr(
        read_data,
        "get_data_path",
        lambda filename=None, dirname=None: str(tmp_path / (filename or "")),
    )
    return tmp_path


def _serve(monkeypatch, chunks):
    monkeypatch.setattr(read_data.requests, "get", lambda *args, **kwargs: _Response(chunks))


def test_download_is_written_atomically(monkeypatch, data_dir):
    _serve(monkeypatch, [b"abc", b"def"])
    read_data.download_data("set.h5")
    assert (data_dir / "set.h5").read_bytes() == b"abcdef"
    assert sorted(p.name for p in data_dir.iterdir()) == ["set.h5"]


def test_interrupted_download_leaves_nothing_behind(monkeypatch, data_dir):
    # a connection dropped mid-stream used to escape as ChunkedEncodingError and leave a
    # truncated file that every later run picked up
    _serve(monkeypatch, [b"abc", requests.exceptions.ChunkedEncodingError("reset")])
    with pytest.raises(read_data.DatapoolDownloadError, match="interrupted"):
        read_data.download_data("set.h5")
    assert list(data_dir.iterdir()) == []


def test_unwritable_data_dir_falls_back_to_bundled_copy(monkeypatch, tmp_path):
    # e.g. a read-only site-packages: the write fails, which must stay a warning
    missing = tmp_path / "missing"
    monkeypatch.setattr(
        read_data,
        "get_data_path",
        lambda filename=None, dirname=None: str(missing / (filename or "")),
    )
    _serve(monkeypatch, [b"abc"])
    with pytest.warns(UserWarning, match="Falling back"):
        result = read_data._load_datapool("set.h5", lambda path: "remote", lambda: "bundled")
    assert result == "bundled"


def test_interrupted_download_falls_back_to_bundled_copy(monkeypatch, data_dir):
    _serve(monkeypatch, [b"abc", requests.exceptions.ConnectionError("reset")])
    with pytest.warns(UserWarning, match="Falling back"):
        result = read_data._load_datapool("set.h5", lambda path: "remote", lambda: "bundled")
    assert result == "bundled"


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_stale_part_file_in_read_only_dir_falls_back(monkeypatch, data_dir):
    # with a stale .part from an interrupted run, the write succeeds but renaming and the
    # cleanup both fail; the cleanup error used to escape instead of the fallback
    (data_dir / "set.h5.part").write_bytes(b"stale")
    _serve(monkeypatch, [b"abc"])
    data_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.warns(UserWarning, match="Falling back"):
            result = read_data._load_datapool("set.h5", lambda path: "remote", lambda: "bundled")
    finally:
        data_dir.chmod(stat.S_IRWXU)
    assert result == "bundled"
