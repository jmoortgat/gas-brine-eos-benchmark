"""Which ms-eCPA library the ms-eCPA entrants (ecpa_paperII*) load.

The library is part of the model, so it is pinned: the entrants load the kernel released in
CPA_and_eCPA_flash at the commit named in :mod:`bench.models.ms_ecpa_kernel`, found through
the installed ``ms_ecpa`` packages or ``MS_ECPA_ROOT`` (see that module for installation).
The Papers II/III entrants reach the kernel through ``msecpa_route``.

The flash initial-guess tables are data of the kernel repository
(``multisalt/data/guess_tables``); ``MS_ECPA_GUESS_DIR`` overrides their location.

``KERNEL`` records what was loaded (repository, commit, whether it is the pinned commit);
the scoring and refit drivers write it into every result file.

History: the Paper V final run used the same kernel code before its public release (the
library md5s and the per-row scores are compared in the README of this repository).
"""
from __future__ import annotations

import os
from pathlib import Path

from .. import ms_ecpa_kernel as _K

ROUTE = "ms-ecpa"
PINNED_COMMIT = _K.KERNEL_COMMIT

#: the kernel root (multisalt/ of a CPA_and_eCPA_flash clone)
MS_CODE = _K.require()
os.environ.setdefault("MS_ECPA_GUESS_DIR", str(_K.guess_dir()))
GUESS_DIR = Path(os.environ["MS_ECPA_GUESS_DIR"])
if not GUESS_DIR.is_dir():
    raise RuntimeError(f"{GUESS_DIR} is missing (the library reads its initial guesses there)")

#: What was loaded: repository, commit, whether it matches the pin.
KERNEL = dict(_K.identity(), route=ROUTE)
