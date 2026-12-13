"""Fetch the GasBrineBench data files that Paper V scored, and check them by md5.

    python3 code/bench/data/fetch_gbb.py                  # GitHub, tag v1.2.0 (default)
    python3 code/bench/data/fetch_gbb.py --zenodo         # Zenodo archive of v1.2.0
    python3 code/bench/data/fetch_gbb.py --local PATH     # a local GasBrineBench clone

Paper V scored GasBrineBench version v1.2.0 (git tag v1.2.0, commit a2ed9a7;
Zenodo version DOI 10.5281/zenodo.23243932). The data are not copied into this
repository. This script writes the eight data files the benchmark reads into
code/bench/data/ and checks each against the md5 listed in GBB_VERSION.txt; a
mismatch stops with an error and nothing is overwritten.

The other files of code/bench/data/ are derived from that version and are part of
this repository: GBB_RELIABLE.csv (the rows GasBrineBench flags as reliable),
GBB_EXCLUDED_FLAGS.txt, source_groups.csv (laboratory groups) and cv_folds_k10.csv
(the cross-validation folds). vendor_gbb.py documents how they were made.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = "v1.2.0"
COMMIT = "a2ed9a7bb1ba5dd9f3dd2366c93d845de5c38c03"
GITHUB_RAW = f"https://raw.githubusercontent.com/jmoortgat/GasBrineBench/{TAG}/data/"
ZENODO_URL = ("https://zenodo.org/records/23243932/files/"
              "jmoortgat/GasBrineBench-v1.2.0.zip?download=1")
ZENODO_MD5 = "ef82d1ff4be94c6217687ef8d393cfc4"


def manifest() -> dict:
    """{file name: md5} from GBB_VERSION.txt."""
    out = {}
    for ln in (HERE / "GBB_VERSION.txt").read_text().splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].endswith(".csv"):
            out[p[1]] = p[0]
    return out


def _get(url: str, tries: int = 4) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "gas-brine-eos-benchmark"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def from_github(names):
    return {n: _get(GITHUB_RAW + n) for n in names}


def from_zenodo(names):
    blob = _get(ZENODO_URL)
    got = hashlib.md5(blob).hexdigest()
    if got != ZENODO_MD5:
        raise SystemExit(f"Zenodo archive md5 {got} != {ZENODO_MD5}")
    z = zipfile.ZipFile(io.BytesIO(blob))
    out = {}
    for n in names:
        hits = [m for m in z.namelist() if m.endswith("/data/" + n)]
        if len(hits) != 1:
            raise SystemExit(f"{n}: {len(hits)} matches in the Zenodo archive")
        out[n] = z.read(hits[0])
    return out


def from_local(path, names):
    blob = subprocess.run(["git", "-C", str(path), "archive", "--format=tar", COMMIT, "data"],
                          check=True, capture_output=True).stdout
    t = tarfile.open(fileobj=io.BytesIO(blob))
    return {n: t.extractfile(f"data/{n}").read() for n in names}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--zenodo", action="store_true", help="download the Zenodo archive")
    g.add_argument("--local", metavar="PATH", help="a local GasBrineBench git clone")
    a = ap.parse_args(argv)
    want = manifest()
    names = sorted(want)
    if a.local:
        data = from_local(a.local, names)
    elif a.zenodo:
        data = from_zenodo(names)
    else:
        data = from_github(names)
    bad = [n for n in names if hashlib.md5(data[n]).hexdigest() != want[n]]
    if bad:
        raise SystemExit("md5 mismatch, nothing written: " + ", ".join(bad))
    for n in names:
        (HERE / n).write_bytes(data[n])
        print(f"{want[n]}  {n}")
    print(f"GasBrineBench {TAG}: {len(names)} files written to {HERE}")


if __name__ == "__main__":
    sys.exit(main())
