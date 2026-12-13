"""Vendor one committed GasBrineBench version into bench/data, then rebuild the
laboratory groups and the cross-validation folds from it by the same rules as v1.1.1.

    python3 bench/data/vendor_gbb.py /path/to/GasBrineBench <git ref> "<label>"   (from code/)

The data come from `git archive <ref>` of the given GasBrineBench checkout, never from its
working tree, so a vendored version is always a commit (tag or sha) that can be named and
re-created.  Paper V used v1.2.0 (commit a2ed9a7).  In this repository the data files
themselves are not stored: bench/data/fetch_gbb.py downloads them and checks their md5;
the derived files written by steps 2-4 below are stored.

Steps (all deterministic):
  1. the eight CSVs the bench scores (FAMILIES) from <ref>:data/ -> bench/data/;
     families GasBrineBench has that the bench does not score are listed, not copied
  2. GBB_VERSION.txt: label, ref, commit sha, md5 per file; GBB_EXCLUDED_FLAGS.txt: that
     version's default-excluded flags (read by bench.core.conventions); GBB_RELIABLE.csv:
     the rows of that version's load(reliable=True), by family and file position (the
     refit loader fits on these only, plus the fit-only targets)
  3. source_groups.csv via make_source_groups.py, with GasBrineBench's tools/ taken from
     the same <ref> (key -> paper -> lab group parsing of that version)
  4. cv_folds_k10.csv via cv.write_folds over the scored properties (k = 10, seed = 0),
     the call tests/test_cv.py checks the committed file against
Run it on a dedicated bench branch; it overwrites the vendored data in place.
"""
import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
FAMILIES = ["solubility", "y_h2o", "rho", "phi_osm", "psat_ratio", "dh_sol", "eps_r",
            "ternary"]
PROPS = ["solubility_molality", "xc_saltfree", "y_h2o", "rho", "phi_osm", "psat_ratio"]


def archive(gbb, ref, path):
    blob = subprocess.run(["git", "-C", gbb, "archive", "--format=tar", ref, path],
                          check=True, capture_output=True).stdout
    return tarfile.open(fileobj=io.BytesIO(blob))


def main(gbb, ref, label):
    sha = subprocess.run(["git", "-C", gbb, "rev-parse", "--verify", f"{ref}^{{commit}}"],
                         check=True, capture_output=True, text=True).stdout.strip()
    tar = archive(gbb, sha, "data")
    have = {Path(m.name).stem for m in tar.getmembers() if m.name.endswith(".csv")
            and Path(m.name).parent.as_posix() == "data"}
    missing = [f for f in FAMILIES if f not in have]
    if missing:
        raise SystemExit(f"{ref}: data/ lacks {missing}")
    lines = []
    for fam in FAMILIES:
        b = tar.extractfile(f"data/{fam}.csv").read()
        (HERE / f"{fam}.csv").write_bytes(b)
        lines.append(f"{hashlib.md5(b).hexdigest()} {fam}.csv")
    (HERE / "GBB_VERSION.txt").write_text(
        f"GasBrineBench {label} (git {ref} = {sha} of {gbb})\n"
        f"Vendored {date.today()} from 'git archive {sha} data'; do not edit by hand. md5:\n"
        + "\n".join(lines) + "\n")
    # GasBrineBench's own default-excluded flags, from the same commit (one list, no copy)
    import ast
    vocab = archive(gbb, sha, "gasbrinebench/vocab.py").extractfile("gasbrinebench/vocab.py").read().decode()
    excl = None
    for node in ast.parse(vocab).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DEFAULT_EXCLUDED_FLAGS" for t in node.targets):
            excl = ast.literal_eval(node.value)
    if not excl:
        raise SystemExit(f"{ref}: gasbrinebench/vocab.py has no DEFAULT_EXCLUDED_FLAGS")
    (HERE / "GBB_EXCLUDED_FLAGS.txt").write_text(
        f"# GasBrineBench {label} ({sha}) gasbrinebench/vocab.py DEFAULT_EXCLUDED_FLAGS; "
        "written by vendor_gbb.py, do not edit\n" + "\n".join(excl) + "\n")
    print("default-excluded flags:", ", ".join(excl))

    # The version's own load(reliable=True), run from that commit's package on its data: the
    # (family, position in the family file) of every reliable row -> GBB_RELIABLE.csv.  The
    # bench's refit loader numbers rows by position in the same, byte-identical file.
    with tempfile.TemporaryDirectory() as tmp:
        archive(gbb, sha, "gasbrinebench").extractall(tmp)
        archive(gbb, sha, "data").extractall(tmp)
        import importlib
        sys.path.insert(0, tmp)
        for k in [k for k in sys.modules if k == "gasbrinebench" or k.startswith("gasbrinebench.")]:
            del sys.modules[k]
        gbbpkg = importlib.import_module("gasbrinebench")
        L = importlib.import_module("gasbrinebench.loader")
        orig = L.load_family

        def load_family_pos(name, *a, **k):
            df = orig(name, *a, **k)
            df["_pos"] = range(len(df))
            return df
        L.load_family = load_family_pos
        rel = L.load(FAMILIES, where=Path(tmp) / "data", reliable=True, derive=False)
        L.load_family = orig
        sys.path.remove(tmp)
        lines = ["family,pos"] + [f"{f},{int(p)}" for f, p in zip(rel["family"], rel["_pos"])]
        (HERE / "GBB_RELIABLE.csv").write_text(
            "\n".join(lines) + "\n")
        print(f"reliable rows (load(reliable=True) of {gbbpkg.__name__} at {sha[:7]}): {len(rel)}")
    extra = sorted(have - set(FAMILIES))
    if extra:
        print("not scored by the bench, not vendored:", ", ".join(extra))

    with tempfile.TemporaryDirectory() as tmp:          # that version's own key parser
        archive(gbb, sha, "tools").extractall(tmp)
        sys.argv = ["make_source_groups.py", tmp]
        import importlib.util
        spec = importlib.util.spec_from_file_location("msg", HERE / "make_source_groups.py")
        msg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(msg)
        msg.main(tmp)

    from bench.core import cv, refit
    rows = refit.load_rows(PROPS)
    gmap = cv.source_group_map()
    fo = cv.write_folds(rows, k=10, seed=0)
    cvc = sorted(cv.cv_cells(rows, gmap))
    per = [sum(1 for g in fo.values() if g == f) for f in range(10)]
    print(f"{len(rows)} scored rows, {len(fo)} cross-validated groups, "
          f"groups per fold {min(per)}-{max(per)}")
    print("cross-validated cells:", ", ".join("/".join(c) if isinstance(c, tuple) else str(c)
                                               for c in cvc))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
