"""Which engine build is answering: a stable, non-secret identifier.

`ENGINE_BUILD` is computed once, at import, and never per request. Its form is
the package version, plus `+g<12 hex>` (PEP 440 local-version style) when the
source revision is known:

    0.1.0+g1a2b3c4d5e6f    a checkout, or a pip install from a VCS URL
    0.1.0                  a wheel or sdist with no revision recorded

Nothing else is ever included: no path, host, user, branch name or URL. The
revision is read without running git:

1. a git checkout directly above this package (an editable or source install):
   `.git` (a directory, or a worktree's `gitdir:` file) -> HEAD -> the ref's
   file or `packed-refs`. Only the package's own parent directory is looked
   at, never a walk upward, so a wheel in a virtualenv that happens to sit
   inside some other repository does not report that repository's commit;
2. else pip's `direct_url.json` `vcs_info.commit_id`, which pip records for a
   `pip install git+...@<rev>`; the URL beside it is never read out.

Any failure falls back to the version alone. A dirty working tree is not
detectable without running git and is not reported.
"""
from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path

DISTRIBUTION = "fitness-analyst-ai"
_SHORT = 12
_SHA = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")


def _version() -> str:
    try:
        return metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _git_dir(root: Path) -> Path | None:
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        text = dot_git.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            target = Path(text[len("gitdir:"):].strip())
            return target if target.is_absolute() else (root / target)
    return None


def _ref_sha(git_dir: Path, ref: str) -> str | None:
    common = git_dir
    commondir = git_dir / "commondir"
    if commondir.is_file():
        rel = Path(commondir.read_text(encoding="utf-8").strip())
        common = rel if rel.is_absolute() else (git_dir / rel)
    for base in (git_dir, common):
        loose = base / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return None


def _checkout_revision(package_dir: Path) -> str | None:
    git_dir = _git_dir(package_dir.parent)
    if git_dir is None:
        return None
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref:"):
        return _ref_sha(git_dir, head[len("ref:"):].strip())
    return head


def _vcs_install_revision() -> str | None:
    try:
        raw = metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    vcs = json.loads(raw).get("vcs_info") or {}
    return vcs.get("commit_id")


def compute(package_dir: Path | None = None) -> str:
    """The identifier for the package at `package_dir` (this package's own
    directory by default). Never raises."""
    version = _version()
    package_dir = package_dir or Path(__file__).resolve().parent
    for source in (lambda: _checkout_revision(package_dir), _vcs_install_revision):
        try:
            sha = source()
        except Exception:  # an unreadable or odd layout: version alone
            sha = None
        if sha and _SHA.match(sha.strip().lower()):
            return f"{version}+g{sha.strip().lower()[:_SHORT]}"
    return version


ENGINE_BUILD = compute()
