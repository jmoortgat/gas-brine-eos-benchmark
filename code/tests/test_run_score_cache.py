"""run_score --cache-dir: concurrent re-scores of one model need separate
result caches (they shared bench/cache/<model>.parquet and a read hit a
half-written copy during the 2026-10-02 SW cross-validation chain)."""
from pathlib import Path

from bench import run_score
from bench.core import scoring


def test_cache_dir_isolates_the_result_cache(tmp_path):
    cd, rd = tmp_path / "cache", tmp_path / "results"
    before = {p.name: p.stat().st_mtime_ns for p in scoring.CACHE_DIR.glob("sw_msw*")}
    run_score.main(["--model", "sw_msw", "--limit", "20", "--fresh",
                    "--nproc", "1", "--results-dir", str(rd),
                    "--cache-dir", str(cd)])
    assert list(cd.glob("sw_msw.parquet*"))                  # written HERE
    after = {p.name: p.stat().st_mtime_ns for p in scoring.CACHE_DIR.glob("sw_msw*")}
    assert after == before                                   # shared cache untouched
    assert list(rd.glob("sw_msw*_score.csv"))
