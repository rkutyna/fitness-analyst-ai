"""`/health` says which engine build is answering (downstream #696).

A client ends a back-off early when the server's advertised capabilities
change; a server upgrade that adds no capability flag was invisible until the
`engine_build` key. It is computed once at import from the package version
and, when known, a short source revision, never by running git, and it must
disclose nothing about the deployment.
"""
from __future__ import annotations

import getpass
import json
import re
import socket
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from health_advisor import build_info, receiver

FORMAT = re.compile(r"^[0-9A-Za-z.!+_-]+?(\+g[0-9a-f]{12})?$")
SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"


def _client(vault, monkeypatch):
    monkeypatch.setattr(receiver, "SHARED_SECRET", "hk-secret")
    return TestClient(receiver.create_app(vault))


def test_health_carries_a_stable_well_formed_engine_build(vault, monkeypatch):
    with _client(vault, monkeypatch) as client:
        first = client.get("/health")
        second = client.get("/health")

    assert first.status_code == 200 and second.status_code == 200
    build = first.json()["engine_build"]
    assert build == second.json()["engine_build"] == build_info.ENGINE_BUILD
    assert FORMAT.match(build), build
    assert build.startswith(build_info._version())


def test_engine_build_discloses_no_path_host_or_user():
    build = build_info.ENGINE_BUILD
    # The revision is hex and may contain any short hex run by chance, so the
    # host and user checks read only the part before it.
    named = build.split("+g")[0]
    assert "/" not in build and "\\" not in build and ":" not in build
    assert str(Path.home()) not in build
    for secretish in (socket.gethostname(), getpass.getuser()):
        if len(secretish) >= 3:
            assert secretish.lower() not in named.lower()


def test_health_reads_the_import_time_value_and_never_recomputes(
        vault, monkeypatch):
    """Mutation (recorded): `build_info.compute()` in `_health` in place of the
    constant makes this red."""
    def boom(*_a, **_k):
        raise AssertionError("computed per request")
    monkeypatch.setattr(build_info, "compute", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    with _client(vault, monkeypatch) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["engine_build"] == build_info.ENGINE_BUILD


@pytest.fixture
def no_git_no_vcs(monkeypatch):
    """No subprocess may run, and the installed distribution records no VCS
    revision, so only a checkout beside the package can supply one."""
    def boom(*_a, **_k):
        raise AssertionError("build_info ran a process")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(build_info, "_vcs_install_revision", lambda: None)
    monkeypatch.setattr(build_info, "_version", lambda: "9.8.7")


def _package(root: Path) -> Path:
    package = root / "health_advisor"
    package.mkdir(parents=True)
    return package


def test_an_install_without_git_metadata_answers_with_the_version_alone(
        tmp_path, no_git_no_vcs):
    """A wheel or tarball: no .git beside the package. Mutation (recorded):
    returning `version + "+gunknown"` from the fallback makes this red."""
    assert build_info.compute(_package(tmp_path / "site-packages")) == "9.8.7"


def test_a_repository_above_the_parent_is_not_read(tmp_path, no_git_no_vcs):
    """A wheel in a virtualenv inside some other repository must not report
    that repository's commit: only the package's own parent is looked at."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text(SHA + "\n")
    package = _package(tmp_path / "venv" / "site-packages")

    assert build_info.compute(package) == "9.8.7"


def test_a_checkout_on_a_branch_reports_the_loose_ref(tmp_path, no_git_no_vcs):
    git = tmp_path / ".git"
    (git / "refs" / "heads" / "topic").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/topic/x\n")
    (git / "refs" / "heads" / "topic" / "x").write_text(SHA + "\n")

    assert build_info.compute(_package(tmp_path)) == "9.8.7+g0123456789ab"


def test_a_packed_ref_and_a_detached_head_are_read(tmp_path, no_git_no_vcs):
    git = tmp_path / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        f"{OTHER} refs/heads/other\n{SHA} refs/heads/main\n")
    package = _package(tmp_path)
    assert build_info.compute(package) == "9.8.7+g0123456789ab"

    (git / "HEAD").write_text(OTHER + "\n")
    assert build_info.compute(package) == "9.8.7+gfedcba987654"


def test_a_linked_worktree_reads_the_branch_from_the_common_dir(
        tmp_path, no_git_no_vcs):
    common = tmp_path / "main" / ".git"
    wt_git = common / "worktrees" / "wt"
    wt_git.mkdir(parents=True)
    (common / "refs" / "heads").mkdir(parents=True)
    (common / "refs" / "heads" / "task").write_text(SHA + "\n")
    (wt_git / "HEAD").write_text("ref: refs/heads/task\n")
    (wt_git / "commondir").write_text("../..\n")
    wt = tmp_path / "wt"
    package = _package(wt)
    (wt / ".git").write_text(f"gitdir: {wt_git}\n")

    assert build_info.compute(package) == "9.8.7+g0123456789ab"


def test_a_malformed_checkout_falls_back_to_the_version(tmp_path, no_git_no_vcs):
    git = tmp_path / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/gone\n")
    package = _package(tmp_path)
    assert build_info.compute(package) == "9.8.7"

    (git / "HEAD").write_text("not a sha\n")
    assert build_info.compute(package) == "9.8.7"

    (git / "HEAD").unlink()
    assert build_info.compute(package) == "9.8.7"


class _FakeDist:
    def __init__(self, direct_url):
        self._direct_url = direct_url

    def read_text(self, name):
        assert name == "direct_url.json"
        return self._direct_url


@pytest.mark.parametrize("direct_url,expected", [
    (json.dumps({"url": "https://git.example.org/someone/repo.git",
                 "vcs_info": {"vcs": "git", "commit_id": SHA,
                              "requested_revision": "main"}}),
     "9.8.7+g0123456789ab"),
    (json.dumps({"url": "file:///home/someone/src/repo",
                 "dir_info": {"editable": True}}), "9.8.7"),
    (None, "9.8.7"),
    ("{not json", "9.8.7"),
])
def test_a_pip_vcs_install_reports_only_its_commit(
        tmp_path, monkeypatch, direct_url, expected):
    """`pip install git+URL@rev` records the commit in direct_url.json; only
    the commit is used, never the URL beside it."""
    monkeypatch.setattr(build_info, "_version", lambda: "9.8.7")
    monkeypatch.setattr(build_info.metadata, "distribution",
                        lambda _name: _FakeDist(direct_url))

    build = build_info.compute(_package(tmp_path / "site-packages"))

    assert build == expected
    assert "example" not in build and "someone" not in build
