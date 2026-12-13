"""Tests for the stress evaluation mode (Task: geothermal-envelope
extension, 2026-09) and the new never-author-validated rho_brine
capability of soreide_whitson and e_pr_cpa.

Covered:

- default mode is unchanged: no stress column, params hash identical
  to the pre-stress convention (spot-checked against the shipped
  in-domain e_pr_cpa results file), stress kwarg default inert;
- POLICY guards: a stress-aware fake model and the real e_pr_cpa
  MS_MAX_GAS=3.5 guard are bypassed under stress only; the 6 m
  e-PR-CPA CO2 row is scored 'ok' with a LARGE POSITIVE deviation
  (the documented salting-in inversion) instead of 'unsupported';
- STRUCTURAL Unsupported (Soreide-Whitson with CaCl2) is identical in
  both modes;
- cache separation: default and stress evaluations of the same row_id
  live under different params hashes in the same cache file and never
  replay across modes;
- rho_brine: finite positive densities from both models, with the
  documented untranslated-PR light bias for Soreide-Whitson (~15-20%
  light for water near ambient), the near-fitted e-PR-CPA pure-water
  density, the rho_validated_by_authors=False marker on both, and
  duan staying NotAvailable (structural: no liquid-mixture EoS);
- CLI: --stress writes *_stress_* results files carrying the
  stress_evaluated column.

Run: cd code && PYTHONPATH=. python3 -m pytest
tests/test_stress_mode.py -q
"""
import math
from pathlib import Path

import pandas as pd
import pytest

from bench.core.base import BrineGasModel, IONS, NotAvailable, Unsupported
from bench.core import scoring
from bench import models as bmodels
import bench.run_score as run_score

W = [0.0] * 6                        # pure water
NACL1 = [1.06, 1.06, 0, 0, 0, 0]     # Al Ghafri NaCl series molality
NACL6 = [6.0, 6.0, 0, 0, 0, 0]       # 6 m NaCl (Paper-IV envelope edge)
CACL2 = [0.0, 2.0, 0.0, 1.0, 0.0, 0.0]  # 1 m CaCl2


def mk_rows(specs):
    """Rows frame in the load_rows schema from tuples
    (property, gas, T, P, mi6, value) — same helper as
    tests/test_scoring.py."""
    recs = []
    for i, (prop, gas, T, P, mi, val) in enumerate(specs):
        rec = {"dataset_id": "synthetic", "source": "SYN",
               "gas": gas, "property": prop, "T_K": T, "P_bar": P,
               "value": val, "uncertainty": float("nan"),
               "quality": "T", "tag": "test-only", "row_id": f"s{i:04d}"}
        for ion, m in zip(IONS, mi):
            rec[f"m_{ion}"] = m
        recs.append(rec)
    return pd.DataFrame(recs)


# ------------------------------------------------- stress-aware fake
class StressCapFake(BrineGasModel):
    """Closed-form model with one POLICY guard: NaCl molality > 3.5
    raises Unsupported UNLESS the harness-set self.stress is True —
    the same convention e_pr_cpa implements for MS_MAX_GAS."""

    name = "stresscap_fake"
    engine = "python"
    references = ["synthetic"]
    stress = False          # harness-settable flag (scoring convention)
    calls = 0               # class-level eval counter (serial path)
    MS_CAP = 3.5

    def published_params(self):
        return {"k": 0.01}

    def set_params(self, params):
        pass

    def solubility(self, gas, T_K, P_bar, mi):
        StressCapFake.calls += 1
        ms = mi[0]
        if ms > self.MS_CAP and not self.stress:
            raise Unsupported("policy cap: ms > 3.5 (synthetic)")
        return 0.01 * P_bar * (1.0 + ms)   # any finite closed form


@pytest.fixture
def stresscap_registered():
    bmodels.REGISTRY["stresscap_fake"] = StressCapFake
    StressCapFake.calls = 0
    yield
    del bmodels.REGISTRY["stresscap_fake"]


# ================================================= default unchanged
def test_default_mode_columns_and_hash(stresscap_registered, tmp_path):
    """No stress kwarg == stress=False == pre-stress behavior: same
    hash, same columns (no stress_evaluated), same results."""
    rows = mk_rows([("solubility_molality", "co2", 350, 100.0, W, 1.0)])
    s_implicit, sum_implicit = scoring.score(
        "stresscap_fake", rows, nproc=1, cache_dir=tmp_path / "a")
    s_explicit, sum_explicit = scoring.score(
        "stresscap_fake", rows, nproc=1, cache_dir=tmp_path / "b",
        stress=False)
    assert "stress_evaluated" not in s_implicit.columns
    assert "stress_evaluated" not in s_explicit.columns
    assert "stress" not in sum_implicit.columns
    assert list(s_implicit["pred"]) == list(s_explicit["pred"])
    assert (sum_implicit["params_hash"].iloc[0]
            == sum_explicit["params_hash"].iloc[0])
    # hash convention: stress=False adds nothing to the hashed blob
    m = StressCapFake()
    assert scoring.params_hash_of(m) == scoring.params_hash_of(
        m, stress=False)
    assert scoring.params_hash_of(m) != scoring.params_hash_of(
        m, stress=True)


def test_default_hash_matches_shipped_results():
    """Spot check that the default e_pr_cpa params hash is unchanged
    by the stress extension: it must still match the hash stamped on
    the shipped in-domain results (otherwise the existing cache and
    results would be silently orphaned)."""
    f = scoring.RESULTS_DIR / "e_pr_cpa_summary.csv"
    if not f.exists():
        pytest.skip("no shipped e_pr_cpa results to compare against")
    shipped = pd.read_csv(f)["params_hash"].iloc[0]
    probe = bmodels.get_model("e_pr_cpa")
    assert scoring.params_hash_of(probe) == shipped


# ============================================ policy cap under stress
def test_policy_cap_bypassed_and_cache_separation(stresscap_registered,
                                                  tmp_path):
    rows = mk_rows([
        ("solubility_molality", "co2", 350, 100.0, NACL6, 7.0),
        ("solubility_molality", "co2", 350, 100.0, W, 1.0),
    ])
    # default: 6 m row policy-blocked, water row fine
    s1, sum1 = scoring.score("stresscap_fake", rows, nproc=1,
                             cache_dir=tmp_path)
    assert list(s1["status"]) == ["unsupported", "ok"]
    n1 = StressCapFake.calls
    # stress: cap bypassed -> both ok; column marks the rows
    s2, sum2 = scoring.score("stresscap_fake", rows, nproc=1,
                             cache_dir=tmp_path, stress=True)
    assert list(s2["status"]) == ["ok", "ok"]
    assert s2["stress_evaluated"].all()
    assert sum2["stress"].all()
    # pred = 0.01*100*(1+6) = 7.0 -> dev 0 for the 6 m row
    assert s2["pred"].iloc[0] == pytest.approx(7.0)
    assert StressCapFake.calls == n1 + 2     # full re-eval (new hash)
    assert (sum1["params_hash"].iloc[0] != sum2["params_hash"].iloc[0])
    # cache separation: default replay stays unsupported and cached...
    s3, _ = scoring.score("stresscap_fake", rows, nproc=1,
                          cache_dir=tmp_path)
    assert StressCapFake.calls == n1 + 2     # no new evaluations
    assert s3["cached"].all()
    assert list(s3["status"]) == ["unsupported", "ok"]
    # ...and the stress replay stays ok and cached
    s4, _ = scoring.score("stresscap_fake", rows, nproc=1,
                          cache_dir=tmp_path, stress=True)
    assert StressCapFake.calls == n1 + 2
    assert s4["cached"].all()
    assert list(s4["status"]) == ["ok", "ok"]


def test_e_pr_cpa_6m_co2_stress_row(tmp_path):
    """The real thing: a 6 m NaCl CO2 row (Messabeb 2016, 323 K,
    100.9 bar, 0.4376 mol/kgw) is 'unsupported' in default mode
    (MS_MAX_GAS = 3.5 policy guard) and scores under stress with the
    documented LARGE POSITIVE deviation (salting-in inversion of the
    printed gas-ion kij convention; module docstring of
    bench/models/e_pr_cpa/model.py quotes +230..+380% at 6 m)."""
    rows = mk_rows([("solubility_molality", "co2", 323.0, 100.9,
                     NACL6, 0.437629)])
    s_def, _ = scoring.score("e_pr_cpa", rows, nproc=1,
                             cache_dir=tmp_path)
    assert s_def["status"].iloc[0] == "unsupported"
    assert "3.5" in s_def["error"].iloc[0]
    s_str, _ = scoring.score("e_pr_cpa", rows, nproc=1,
                             cache_dir=tmp_path, stress=True)
    assert s_str["status"].iloc[0] == "ok"
    assert bool(s_str["stress_evaluated"].iloc[0])
    assert math.isfinite(s_str["pred"].iloc[0])
    # honest out-of-domain error, not a fudge: strongly positive
    assert s_str["dev"].iloc[0] > 50.0
    # direct-call twin of the convention
    m = bmodels.get_model("e_pr_cpa")
    with pytest.raises(Unsupported):
        m.solubility("co2", 323.0, 100.9, NACL6)
    m.stress = True
    assert m.solubility("co2", 323.0, 100.9, NACL6) > 0.437629


# ==================================== structural unsupported unchanged
def test_structural_unsupported_survives_stress(tmp_path):
    """Soreide-Whitson has no CaCl2 parameterization — STRUCTURAL:
    stress mode must not change the status."""
    rows = mk_rows([("solubility_molality", "co2", 323.0, 150.0,
                     CACL2, 0.964182)])
    for stress in (False, True):
        scored, _ = scoring.score("sw_original", rows, nproc=1,
                                  cache_dir=tmp_path / f"c{stress}",
                                  stress=stress)
        assert scored["status"].iloc[0] == "unsupported"
        assert "NaCl only" in scored["error"].iloc[0]
    # e_pr_cpa's missing-gas parameterization is structural too
    m = bmodels.get_model("e_pr_cpa")
    m.stress = True
    with pytest.raises(Unsupported):
        m.solubility("n2", 323.0, 100.0, W)


# ================================================== rho_brine capability
def test_sw_rho_brine_pr_light_bias():
    sw = bmodels.get_model("sw_original")
    assert sw.rho_validated_by_authors is False
    rho_w = sw.rho_brine(298.15, 1.0, W)
    # untranslated PR liquid water is ~15-20% light (documented in the
    # model docstring; measured 847.8 kg/m3 vs 997.0 -> -15.0%)
    assert 997.0 * 0.75 < rho_w < 997.0 * 0.90
    # brine: heavier than same-condition PR water (salt mass included),
    # still finite/positive; Al Ghafri obs at this point is 1042.49
    rho_b = sw.rho_brine(298.0, 99.0, NACL1)
    assert math.isfinite(rho_b) and rho_b > rho_w
    assert 700.0 < rho_b < 1100.0
    # above the water critical point there is no liquid volume
    with pytest.raises(NotAvailable):
        sw.rho_brine(650.0, 100.0, W)
    # structural: no CaCl2
    with pytest.raises(Unsupported):
        sw.rho_brine(298.15, 99.0, CACL2)


def test_e_pr_cpa_rho_brine():
    m = bmodels.get_model("e_pr_cpa")
    assert m.rho_validated_by_authors is False
    # water parameters were fitted incl. sat. liquid density, so pure
    # water is close (measured 1005.8 vs 997.0 at 298 K / 1 bar)
    rho_w = m.rho_brine(298.15, 1.0, W)
    assert 940.0 < rho_w < 1070.0
    # brine-only property: NOT capped by MS_MAX_GAS -> 6 m computes in
    # default mode (finite, positive; accuracy is what scoring reports)
    rho_6m = m.rho_brine(448.0, 684.0, NACL6)
    assert math.isfinite(rho_6m) and rho_6m > 0.0
    with pytest.raises(Unsupported):
        m.rho_brine(298.15, 99.0, CACL2)


def test_duan_rho_stays_structurally_absent():
    """A gamma-phi correlation has no liquid-mixture EoS: rho_brine
    must stay NotAvailable in every mode (base-class default)."""
    m = bmodels.get_model("duan")
    m.stress = True
    with pytest.raises(NotAvailable):
        m.rho_brine(298.15, 1.0, NACL1)


def test_rho_scoring_dispatch_sw(tmp_path):
    """rho rows score end-to-end for SW with the documented light
    bias (Al Ghafri 298 K / 99 bar / 1.06 m: obs 1042.49)."""
    rows = mk_rows([("rho", "", 298.0, 99.0, NACL1, 1042.49)])
    scored, _ = scoring.score("sw_original", rows, nproc=1,
                              cache_dir=tmp_path)
    assert scored["status"].iloc[0] == "ok"
    assert scored["dev_kind"].iloc[0] == "rel%"
    assert -25.0 < scored["dev"].iloc[0] < -5.0


# ================================================================= CLI
def test_cli_stress_suffix(tmp_path):
    """--stress writes *_stress_* files (in-domain results never
    overwritten) whose score csv carries stress_evaluated=True."""
    rc = run_score.main([
        "--model", "sw_msw", "--props", "solubility_molality",
        "--limit", "5", "--fresh", "--nproc", "1", "--stress",
        "--results-dir", str(tmp_path)])
    assert rc == 0
    for suffix in ("_score.csv", "_summary.csv", "_scorecard.md"):
        f = tmp_path / f"sw_msw_stress{suffix}"
        assert f.exists() and f.stat().st_size > 0
    assert not (tmp_path / "sw_msw_score.csv").exists()
    scored = pd.read_csv(tmp_path / "sw_msw_stress_score.csv")
    assert scored["stress_evaluated"].all()
