"""Where the ms-eCPA kernel is found (ms-eCPA, ms-eCPA+ and ms-eCPA+(PR) entrants).

The kernel is not part of this repository. It is released in CPA_and_eCPA_flash,
https://github.com/jmoortgat/CPA_and_eCPA_flash, and the Paper V results were reproduced
with commit :data:`KERNEL_COMMIT` of that repository. Install it once, beside this one:

    git clone https://github.com/jmoortgat/CPA_and_eCPA_flash
    git -C CPA_and_eCPA_flash checkout 64453ec4e4ec7001618995a127615fbfac085acf
    pip install -e CPA_and_eCPA_flash                     # same interpreter as the scoring
    bash CPA_and_eCPA_flash/multisalt/ms_ecpa_plus/fortran/build.sh           # libecpa_plus
    PLUS=1 bash CPA_and_eCPA_flash/multisalt/ms_ecpa_plus/pr/fortran/build.sh # libecpa_plus_pr
    make -C CPA_and_eCPA_flash/multisalt/fortran                              # libecpa

The kernel root is the clone's ``multisalt/`` folder (it holds ``ms_ecpa``,
``ms_ecpa_plus``, ``fitting``, ``params/published`` and ``data/guess_tables``). It is
taken from the environment variable ``MS_ECPA_ROOT`` if set, else from the location of the
installed ``ms_ecpa_plus`` package. Nothing is read from a fixed local path.

The root must be a git checkout of :data:`KERNEL_COMMIT` without local changes to the
tracked files; otherwise the ms-eCPA entrants refuse to load. ``MS_ECPA_ALLOW_UNPINNED=1``
turns that into a warning (for a kernel at another commit, or a copy without git
metadata); the commit actually loaded is recorded in every score and fit file.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import warnings
from pathlib import Path

KERNEL_REPO = "https://github.com/jmoortgat/CPA_and_eCPA_flash"
KERNEL_COMMIT = "64453ec4e4ec7001618995a127615fbfac085acf"


def _find_root():
    env = os.environ.get("MS_ECPA_ROOT")
    if env:
        return Path(env).resolve()
    try:
        spec = importlib.util.find_spec("ms_ecpa_plus")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parents[1]


#: the kernel root (``multisalt/`` of a CPA_and_eCPA_flash clone), or None
ROOT = _find_root()

_INSTALL = (f"the ms-eCPA kernel is not installed: clone {KERNEL_REPO}, check out "
            f"{KERNEL_COMMIT[:7]}, 'pip install -e' it and build its Fortran libraries "
            "(see bench/models/ms_ecpa_kernel.py and the README), or set MS_ECPA_ROOT to "
            "its multisalt/ folder")


def require() -> Path:
    """The kernel root; ImportError with installation instructions when it is missing."""
    if ROOT is None or not (ROOT / "ms_ecpa_plus").is_dir() or not (ROOT / "ms_ecpa").is_dir():
        raise ImportError(_INSTALL)
    return ROOT


def refit_dir() -> Path:
    """The ms-eCPA+ route code (refit_iv.py, validation_iv.py, brackets_phase4.json)."""
    return require() / "ms_ecpa_plus" / "refit"


def published_dir() -> Path:
    """The published parameter files of ms-eCPA, ms-eCPA+ and ms-eCPA+(PR)."""
    return require() / "params" / "published"


def guess_dir() -> Path:
    """The flash initial-guess tables read by the ms-eCPA library."""
    return require() / "data" / "guess_tables"


def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def identity() -> dict:
    """Commit of the loaded kernel and whether it is the pinned one; raises (or warns with
    MS_ECPA_ALLOW_UNPINNED=1) when it is not."""
    require()
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no", "--", ".")
    info = {"repository": KERNEL_REPO, "commit": head, "expected_commit": KERNEL_COMMIT,
            "modified": bool(status) if status is not None else None, "pinned": False}
    problems = []
    if head is None:
        problems.append("the kernel is not a git checkout")
    elif head != KERNEL_COMMIT:
        problems.append(f"the kernel is at {head[:10]}, expected {KERNEL_COMMIT[:10]}")
    if status:
        problems.append(f"the kernel has local changes:\n{status}")
    if problems:
        msg = "ms-eCPA kernel: " + "; ".join(problems)
        if os.environ.get("MS_ECPA_ALLOW_UNPINNED") == "1":
            warnings.warn(msg + " (MS_ECPA_ALLOW_UNPINNED=1)")
        else:
            raise RuntimeError(msg + f". Check out {KERNEL_COMMIT[:7]} of {KERNEL_REPO}, or "
                               "set MS_ECPA_ALLOW_UNPINNED=1.")
    else:
        info["pinned"] = True
    return info
