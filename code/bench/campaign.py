"""The uniform re-optimization rule, and the capability table it forces.

WHY THIS FILE EXISTS
--------------------
The round-1/round-2 refits that preceded it were not run under one
protocol.  Each entrant's fit carried its own ``--props``/``--gases``/
thinning, chosen when that entrant was added, and nothing recorded the
choice: the objective had to be reverse-engineered afterwards from the
checkpoint's ``selected_row_ids``.  Doing that turned up a round-1
checkpoint (``refit_e_pr_cpa_c3.json``) whose objective contained
``phi_osm`` and ``psat_ratio`` rows, although round 1 is described as
solubility-only.  That is not a bookkeeping slip: round 1 versus round
2 IS the paper's designed contrast, so an entrant whose round 1 already
saw the round-2 families is not on the axis the table claims to plot.

A literally identical objective across entrants is impossible.
ePC-SAFT has no CH4.  ms-eCPA returns neither density nor osmotic
coefficient.  So the protocol fixes a RULE instead, applies the same
rule to everyone, and lets model capability -- and nothing else --
decide what falls out:

    Round 1   gas solubility only, on BOTH bases (molality and
              salt-free mole fraction), every gas the entrant
              supports.

    Round 2   every family the entrant can evaluate.

    Both      ``--balance``, the same thinning, the same seed, the same
              sigma floors, the same convergence test, and no
              per-entrant switches of any kind.  The ONLY admissible
              difference between two entrants' objectives is a family
              or a gas the model cannot physically evaluate -- and
              every such omission is tabulated by
              :func:`capability_table`.

    THE TWO ROUNDS DIFFER IN EXACTLY ONE RESPECT: which families are
    in the objective.  Everything else is held fixed, deliberately.
    Round 1 carries TWO families (the two solubility bases, of
    unequal size), so leaving ``--balance`` off there -- as the first
    draft of this rule did -- would have changed the weighting scheme
    at the same moment as the scope, and the contrast is supposed to
    isolate the effect of scope alone.  Family balance is therefore on
    in both rounds, where with a single family it would be a pure
    rescaling and with two it is not.

The command lines are therefore character-identical across entrants
within a round; see :data:`ROUNDS`.  Nothing here is per-entrant except
the interpreter, which is a packaging fact (which venv holds the
engine), not an objective choice.

TWO RULE DETAILS THAT ARE NOT OBVIOUS
-------------------------------------
*Sigma floors stay where they are.*  Row sigma is
``max(stated uncertainty, family floor)`` with the floors in
``refit.SIGMA_DEFAULTS``, including the 18.6 % floor on ``y_h2o``.
That floor is a measured cross-source reproducibility, not a taste
parameter: without it the water-content rows dominate a multi-property
objective and trade away 2-5x of solubility accuracy to chase them.

*Thinning is family-keyed* (``--thin-by-family``).  The quota is 12
rows per (family, gas, salt, source) group.  Keying it on the family
is what makes the two rounds comparable: the solubility rows round 1
selects are then exactly the solubility rows round 2 selects, so a
round-1-to-round-2 difference is attributable to objective scope and
not to a reshuffled training set.  See
``refit.stratified_subset``.

USAGE
-----
    # capability probe (cheap: a few rows per family x gas)
    python bench/campaign.py --probe e_pr_cpa --round 1
    # the table, once every entrant x round has been probed
    python bench/campaign.py --table
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core import refit                       # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PROBE_DIR = RESULTS_DIR / "campaign_uniform"

#: gas-solubility families, on the two bases the database carries.
#: They are the SAME measurements expressed twice; both are fitted so
#: that no entrant is judged on a basis conversion it never saw.
SOLUBILITY = ("solubility_molality", "xc_saltfree")

#: every family a benchmark model can be asked for.  ``eps_r`` is in
#: the database but not on the BrineGasModel contract -- no entrant can
#: evaluate it, so it is not part of the rule.
ALL_FAMILIES = SOLUBILITY + ("y_h2o", "rho", "phi_osm", "psat_ratio",
                             "dh_sol")

#: rows per (family, gas, salt, source) group
THIN = 12
SEED = 0

#: hard cap on least_squares' own evaluation count.  Deliberately far
#: above anything a fit here has needed (the largest to date is 3707)
#: so that it never terminates a run: scipy's DEFAULT cap is
#: 100 x n_params, which for the 65-parameter entrant is a silent
#: ~6500-evaluation budget of exactly the kind this campaign exists to
#: remove.  If a fit reaches this number it has not converged, and the
#: checkpoint says so.
MAX_NFEV = 200000

#: The ONLY difference between the two rounds is ``props``.  Any future
#: edit that makes some other key differ between them breaks the
#: designed contrast -- see the module docstring.
ROUNDS = {
    1: dict(tag="u1", props=SOLUBILITY, balance=True,
            note="gas solubility only, both bases, all supported gases"),
    2: dict(tag="u2", props=ALL_FAMILIES, balance=True,
            note="every family the entrant can evaluate"),
}

#: Round uD (2026-09-30, author decision for Paper V): the objective IS
#: the metric the paper reports -- the sum over property families of the
#: per-family AAD (relative %, absolute for phi_osm / psat_ratio), each
#: family weight one, NO sigma and no sigma floors.  Same families, same
#: row selection (thinning, seed, tag rule) as round 2.  Tag rule, as for
#: every round and every entrant: quality-'U' rows and 'lle-regime' rows
#: are excluded, everything else -- 'fit-eligible' AND 'test-only' -- is
#: in; so the 22 dh_sol rows (all tagged test-only) are in the objective
#: of every entrant that can evaluate dh_sol, exactly as in round 2.
#: Stored under round key 3; the checkpoint tag is uD_<start>.
ROUNDS[3] = dict(tag="uD", props=ALL_FAMILIES, balance=False,
                 objective="aad",
                 note="sum of per-family AAD (paper metric), no sigma")

#: Round uD2 (2026-10-01, author decision for Paper V): round uD with
#: dh_sol REMOVED from the objective.  dh_sol (Koschel 2006 dissolution
#: enthalpies) is a test-only property in Paper IV and is not fitted;
#: it stays in the full-database re-score as a reported validation
#: family.  Everything else (relative-% AAD per family, equal family
#: weights, thinning, seed, tag rule, starts, evaluation cap) is uD.
#: Stored under round key 4; the checkpoint tag is uD2_<start>.
ROUNDS[4] = dict(ROUNDS[3], tag="uD2",
                 props=tuple(p for p in ALL_FAMILIES if p != "dh_sol"),
                 note="round uD without dh_sol in the objective "
                      "(dh_sol validation only)")
assert {k: v for k, v in ROUNDS[3].items() if k not in ("tag", "props",
                                                        "note")} == \
       {k: v for k, v in ROUNDS[4].items() if k not in ("tag", "props",
                                                        "note")}
assert set(ROUNDS[3]["props"]) - set(ROUNDS[4]["props"]) == {"dh_sol"}

#: Round uD3 (2026-10-01, author decision for Paper V): round uD2 with
#: the gas-phase families SPLIT BY GAS.  In uD2 the pooled solubility
#: family was 57 % CO2 / 12 % CH4 rows, and the refits traded CH4 brine
#: solubility for CO2.  Family rule (refit.family_key): solubility_molality,
#: xc_saltfree and y_h2o each become one family for co2, one for ch4
#: (where the database has rows) and ONE pooled family for all other gases;
#: rho, phi_osm, psat_ratio stay one family each.  Every family weight one.
#: Everything else (props, relative-% AAD, thinning 12 per (family, gas,
#: salt, source) -- thinning is NOT changed by the split --, seed, tag rule,
#: starts, evaluation cap) is uD2.  Round key 5; checkpoint tag uD3_<start>.
SPLIT_GASES = ("co2", "ch4")
ROUNDS[5] = dict(ROUNDS[4], tag="uD3", split_gases=SPLIT_GASES,
                 note="uD2 with solubility/xc_saltfree/y_h2o split by gas "
                      "(co2, ch4, other)")
assert {k: v for k, v in ROUNDS[4].items() if k not in ("tag", "note")} == \
       {k: v for k, v in ROUNDS[5].items()
        if k not in ("tag", "note", "split_gases")}

#: Round G3 (2026-10-01, author decision for Paper V): the uD3 objective on
#: the full GasBrineBench v1.1.1 database (bench/data, GBB_VERSION.txt)
#: instead of the 2026-09 v0 snapshot, with grouped cross-validation
#: (bench.core.cv; --cv-fold F holds out one fold of source groups).
#: Objective definition, thinning, seed, starts and evaluation cap are
#: exactly uD3; only the database (and the optional held-out fold)
#: change, plus ONE deliberate difference: the thinning quota (12 per
#: family, gas, salt) is per PUBLICATION, not per source cell (see
#: refit.stratified_subset).  Round key 6; checkpoint tag G3_<start>[_f<F>].
ROUNDS[6] = dict(ROUNDS[5], tag="G3", thin_by_paper=True,
                 note="uD3 objective on GasBrineBench v1.1.1, thinning "
                      "quota per publication, optional grouped-CV fold")
assert {k: v for k, v in ROUNDS[5].items() if k not in ("tag", "note")} == \
       {k: v for k, v in ROUNDS[6].items()
        if k not in ("tag", "note", "thin_by_paper")}

#: Round G2: uD2 (pooled gas families, no split) on the same GasBrineBench
#: database, thinning and CV machinery as G3.  Exists only so that the
#: choice between the pooled (uD2) and the gas-split (uD3) objective is
#: made on the cross-validated score of the fast entrants, not on a score
#: that includes the fitted rows.  Round key 7; tag G2_<start>[_f<F>].
ROUNDS[7] = dict(ROUNDS[4], tag="G2", thin_by_paper=True,
                 note="uD2 objective on GasBrineBench v1.1.1, thinning per "
                      "publication, optional grouped-CV fold")

#: the ten Paper V entrants, as fitted (fit evaluator names)
UD_ENTRANTS = ("sw_original", "sw_msw", "sw_liu2022",
               "sw_liu2022_ascomputed", "duan", "e_pr_cpa", "epcsaft",
               "esaft_vr_mie_teqp", "ecpa_paperII_f",
               "ecpa_plus_v2_betapos_f")

#: cap on least_squares' own evaluation count in round uD.  With the
#: parallel Jacobian that count is the number of residual evaluations
#: at trial points (~ TRF iterations); the Jacobian columns come on top.
#: u2 needed 13-74.  A fit that hits the cap is recorded NOT converged.
MAX_NFEV_UD = 100

#: uD start points: the published parameters (the documented start every
#: entrant has) and, where it exists, the round-2 optimum.  The lower
#: final objective is taken; both are recorded.
UD_STARTS = ("pub", "u2")

#: "warm" start (2026-10-02): resume a fit from the best-so-far parameters of the SAME fold's
#: earlier checkpoint (start_dir/warm_<model>_f<F>.json, or warm_<model>_all.json for the
#: all-data fit).  Used to continue the eSAFT-VR Mie fits on the numba engine; every fold
#: resumes from a fit that never saw its held-out laboratories.
WARM_START = "warm"

#: second start for an entrant that has NO round-2 optimum (added after the
#: u2 campaign: ms-eCPA+(PR), 2026-10-01): a seeded perturbation of the
#: published point, written by models/ecpa_plus_pr/make_pert_start.py into
#: refit_<model>_pert.json (x_best) in the start directory.  Takes the place
#: of u2 for that entrant only; the objective is unchanged.
PERT_START = "pert"

assert {k: v for k, v in ROUNDS[1].items() if k not in ("tag", "props",
                                                        "note")} == \
       {k: v for k, v in ROUNDS[2].items() if k not in ("tag", "props",
                                                        "note")}, \
    "the two rounds must differ in their property families and nothing else"

#: entrant -> which interpreter holds its engine.  'venv' is the main
#: project venv; 'venv-pcsaft' is the separate numpy-1.26 environment
#: the zmeri pcsaft build needs (installing it into the main venv would
#: break the others).  This is the ONLY per-entrant variation in the
#: campaign, and it is packaging, not protocol.
ENTRANTS = {
    "sw_original":            dict(interp="venv"),
    "sw_msw":                 dict(interp="venv"),
    "sw_liu2022":             dict(interp="venv"),
    "sw_liu2022_ascomputed":  dict(interp="venv"),
    "duan":                   dict(interp="venv"),
    "spycher_pruess":         dict(interp="venv"),
    "e_pr_cpa":               dict(interp="venv"),
    "e_pr_cpa_nb":            dict(interp="venv"),
    "epcsaft":                dict(interp="venv-pcsaft"),
    "esaft_vr_mie_teqp":      dict(interp="venv"),
    "esaft_vr_mie_teqp_nb":   dict(interp="venv"),
    "ecpa_ours_f":            dict(interp="venv", needs_ms=True),
    "ecpa_paperII_f":         dict(interp="venv", needs_ms=True),
    "ecpa_paperII_f2":        dict(interp="venv", needs_ms=True),
    # ms-eCPA+ V2 (final Paper IV model), added 2026-09-28 under the SAME
    # rule: the command line is the one every entrant gets.
    "ecpa_plus_v2_f":         dict(interp="venv", needs_ms=True),
    "ecpa_plus_v2_betapos_f": dict(interp="venv", needs_ms=True),
    # ms-eCPA+ with the divalent-brine extension (Born(T) radius + Peneloux law, Ca/Mg;
    # 2026-10-04), same rule
    "ecpa_plus_v2_born_f":    dict(interp="venv", needs_ms=True),
    # ms-eCPA+(PR) (2026-10-01): V2 with the Peng-Robinson cubic, same rule.
    "ecpa_plus_pr_f":         dict(interp="venv", needs_ms=True),
    "ecpa_plus_pr_born_f":    dict(interp="venv", needs_ms=True),   # PR + divalent-brine extension
    # controls of the PR paper (2026-10-04): no Born(T); SRK with the PR pure-component treatment
    "ecpa_plus_v2_noborn_f":  dict(interp="venv", needs_ms=True),
    "ecpa_plus_pr_noborn_f":  dict(interp="venv", needs_ms=True),
    "ecpa_plus_v2_born_sym_f": dict(interp="venv", needs_ms=True),
}

#: entrants fitted through one evaluator and re-scored through another.
#: Recorded here so the re-score step cannot drift from the fit step.
#:
#: Since 2026-10-02 (one model code base, everything compiled) every current fit entrant
#: re-scores THROUGH ITSELF: the compiled twins agree with the Python entrants to ~1e-13
#: (ms-eCPA f2: 5,931 rows; ms-eCPA+ SRK/PR: 6,937 rows) and re-score 10-30x faster.  The
#: older mappings below are kept for the rounds that used them.
RESCORE_AS = {
    "ecpa_ours_f": "ecpa_ours",
    "ecpa_paperII_f": "ecpa_paperII_p4",          # rounds up to G2 (2026-10-02)
    "ecpa_paperII_f2": "ecpa_paperII_f2",
    "esaft_vr_mie_teqp": "esaft_vr_mie_teqp",
    "esaft_vr_mie_teqp_nb": "esaft_vr_mie_teqp_nb",
    "e_pr_cpa_nb": "e_pr_cpa_nb",
    "ecpa_plus_v2_f": "ecpa_plus_v2",
    "ecpa_plus_v2_betapos_f": "ecpa_plus_v2_betapos_f",
    "ecpa_plus_v2_born_f": "ecpa_plus_v2_born_f",
    "ecpa_plus_pr_f": "ecpa_plus_pr_f",
    "ecpa_plus_pr_born_f": "ecpa_plus_pr_born_f",
    "ecpa_plus_v2_noborn_f": "ecpa_plus_v2_noborn_f",
    "ecpa_plus_pr_noborn_f": "ecpa_plus_pr_noborn_f",
    "ecpa_plus_v2_born_sym_f": "ecpa_plus_v2_born_sym_f",
}

#: the entrants of a full one-commit rerun (stage_one.sh): every model on its fastest
#: engine that reproduces the reference to rounding
ONE_COMMIT_ENTRANTS = ("sw_original", "sw_msw", "sw_liu2022", "sw_liu2022_ascomputed",
                       "duan", "epcsaft", "e_pr_cpa_nb", "esaft_vr_mie_teqp_nb",
                       "ecpa_paperII_f2", "ecpa_plus_v2_betapos_f", "ecpa_plus_pr_f")

#: The final Paper V / PR-paper / Paper IV-revision run (decided 2026-10-04): the one-commit
#: entrants with ms-eCPA+ and ms-eCPA+(PR) replaced by their Born(T) versions (the published
#: versions are not run again).  The Born(T) entrants start from FINAL_STARTS, every other
#: entrant from its published parameters.
FINAL_ENTRANTS = ("sw_original", "sw_msw", "sw_liu2022", "sw_liu2022_ascomputed",
                  "duan", "epcsaft", "e_pr_cpa_nb", "esaft_vr_mie_teqp_nb",
                  "ecpa_paperII_f2", "ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f")
#: Every final entrant starts warm (bench/results/starts_final): the Born(T) entrants from
#: make_born_starts.py, the other nine from their v1.2 decision runs' all-data fits
#: (make_warm_starts.py).  Every fold of an entrant starts from the same file.
FINAL_STARTS = {m: "warm" for m in FINAL_ENTRANTS}
#: Added after the final run (2026-10-05): Spycher-Pruess (ECO2N V2.0), run locally with the
#: same round-7 rule, from its published parameters (it has no earlier fit to start from).
ADDED_ENTRANTS = ("spycher_pruess",)
#: entrants without published parameters (their parameters ARE this run's all-data fit):
#: no published-parameter score
NO_PUBLISHED = ("ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f")
#: Rerun of the two Born(T) entrants with the multistart transfer kij, and the PR paper's
#: controls (decided 2026-10-04): no Born(T) term (SRK, PR), and SRK with the PR entrant's
#: pure-component treatment (bench/controls/srk_pure.py).  Launched by launch_final.sh rerun.
RERUN_ENTRANTS = ("ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f", "ecpa_plus_v2_noborn_f",
                  "ecpa_plus_pr_noborn_f", "ecpa_plus_v2_born_sym_f")


def cli_args(model: str, rnd: int) -> list:
    """The OBJECTIVE command line for one (entrant, round).

    Identical for every entrant within a round, by construction: the
    model name is the only substitution.  Resource choices (how many
    worker processes, which node) are deliberately NOT here -- see
    :func:`run_args` and :func:`resources`.  Nothing that decides what
    is being minimized may vary per entrant; nothing that decides how
    fast it is minimized belongs in the objective.
    """
    r = ROUNDS[rnd]
    out = ["--model", model, "--tag", r["tag"],
           "--props", ",".join(r["props"]),
           "--max-rows-per-group", str(THIN), "--thin-by-family",
           "--seed", str(SEED),
           "--max-nfev", str(MAX_NFEV_UD if rnd in (3, 4, 5, 6, 7) else MAX_NFEV),
           "--parallel-jac"]
    if r["balance"]:
        out.append("--balance")
    if r.get("objective"):
        out += ["--objective", r["objective"]]
    if r.get("split_gases"):
        out += ["--split-gas-families", ",".join(r["split_gases"])]
    if r.get("thin_by_paper"):
        out.append("--thin-by-paper")
    return out


def ud_args(model: str, start: str, nproc: int, start_dir=None,
            rnd: int = 3, cv_fold=None) -> list:
    """Round uD command line for one (entrant, start).  The objective
    part is cli_args(model, 3), character-identical across entrants;
    the start only changes the checkpoint tag and the initial point."""
    if start not in UD_STARTS + (PERT_START, WARM_START):
        raise ValueError(start)
    if rnd not in (3, 4, 5, 6, 7):
        raise ValueError(rnd)
    if cv_fold is not None and rnd not in (6, 7):
        raise ValueError("--cv-fold is defined for rounds 6 (G3) and 7 (G2)")
    out = cli_args(model, rnd)
    out[out.index("--tag") + 1] = (f"{ROUNDS[rnd]['tag']}_{start}"
                                   + (f"_f{cv_fold}" if cv_fold is not None
                                      else ""))
    if start == WARM_START:
        d = Path(start_dir) if start_dir else RESULTS_DIR
        fold = "all" if cv_fold is None else f"f{cv_fold}"
        out += ["--x0-from", str(d / f"warm_{model}_{fold}.json"), "--x0-label", "warm"]
    elif start in ("u2", PERT_START):
        d = Path(start_dir) if start_dir else RESULTS_DIR
        out += ["--x0-from", str(d / f"refit_{model}_{start}.json"),
                "--x0-label", start]
    else:
        out += ["--x0-label", "published"]
    if cv_fold is not None:
        out += ["--cv-fold", str(cv_fold)]
    return out + ["--nproc", str(nproc)]


def run_args(model: str, rnd: int, nproc: int) -> list:
    """The full command line: objective + this run's worker count."""
    return cli_args(model, rnd) + ["--nproc", str(nproc)]


# ------------------------------------------------- measured unit costs
#: Measured single-process seconds per row, per entrant per round,
#: on a batch sapphire node (Xeon Platinum 8468), 2026-09-14, over a
#: 40-row stratified sample of that round's own rows.
#:
#: These are UPPER bounds for the pooled run: the probe walks rows in
#: database order, whereas the refit pool sorts neighbour-first for the
#: entrants that carry a warm start, so those rows converge in fewer
#: iterations in the real fit than they do here.
#:
#: They exist so the 96-core/48-core split below is derived from
#: measurement rather than from an impression of which model feels
#: slow.  Re-measure with tools/costprobe if the models change.
T_ROW_S = {
    "sw_original":           {1: 2.0e-5, 2: 2.0e-5},
    "sw_msw":                {1: 1.0e-5, 2: 2.0e-5},
    "sw_liu2022":            {1: 1.0e-5, 2: 2.0e-5},
    "sw_liu2022_ascomputed": {1: 1.0e-5, 2: 2.0e-5},
    "duan":                  {1: 1.0e-5, 2: 1.0e-5},
    "spycher_pruess":        {1: 1.0e-5, 2: 1.0e-5},
    "epcsaft":               {1: 1.59e-2, 2: 1.08e-2},
    "e_pr_cpa":              {1: 4.85e-2, 2: 6.90e-2},
    "e_pr_cpa_nb":           {1: 1.0e-2, 2: 1.0e-2},      # estimate; measure with bench/run_cost_sweep.py
    "ecpa_ours_f":           {1: 1.875e-1, 2: 1.527e-1},
    "ecpa_paperII_f":        {1: 1.858e-1, 2: 1.517e-1},
    "ecpa_paperII_f2":       {1: 1.0e-2, 2: 1.0e-2},      # estimate; measure after wiring
    # Apple M-series workstation, 8 workers, round-2 rows, 2026-09-28
    "ecpa_plus_v2_f":        {1: 1.77e-2, 2: 1.77e-2},
    "ecpa_plus_v2_betapos_f": {1: 1.77e-2, 2: 1.77e-2},
    "ecpa_plus_v2_born_f":    {1: 1.77e-2, 2: 1.77e-2},    # assumed = betapos
    "ecpa_plus_pr_f":        {1: 1.77e-2, 2: 1.77e-2},   # assumed = V2
    "ecpa_plus_pr_born_f":   {1: 1.77e-2, 2: 1.77e-2},   # assumed = V2
    "ecpa_plus_v2_noborn_f": {1: 1.77e-2, 2: 1.77e-2},
    "ecpa_plus_pr_noborn_f": {1: 1.77e-2, 2: 1.77e-2},
    "ecpa_plus_v2_born_sym_f": {1: 1.77e-2, 2: 1.77e-2},
    "esaft_vr_mie_teqp":     {1: 8.233e-1, 2: 5.707e-1},
    "esaft_vr_mie_teqp_nb":  {1: 5.0e-2, 2: 5.0e-2},      # measured 2026-10-02, 80 database rows
}

#: free-parameter count per entrant: the length of the fitted vector (param_names of the
#: refit records), except the two Born(T) entrants: 63 + 8 (Born radius, volume shift) = 71.
#: Their vectors also carry the 17 transfer-gas parameters (TRANSFER_GASES; kij and salting
#: factors of N2, H2, C2H6, C3H8), which the all-data fits move by less than 3e-5; the paper
#: treats them as fixed at their salt-free values (author decision 2026-10-07).
N_FREE_PARAMS = {
    "sw_original": 27, "sw_msw": 8, "sw_liu2022": 11,
    "sw_liu2022_ascomputed": 11, "duan": 18, "spycher_pruess": 6, "epcsaft": 12,
    "e_pr_cpa": 22, "e_pr_cpa_nb": 22, "esaft_vr_mie_teqp": 32, "esaft_vr_mie_teqp_nb": 32,
    "ecpa_ours_f": 65, "ecpa_paperII_f": 63, "ecpa_paperII_f2": 63, "ecpa_plus_v2_f": 63,
    "ecpa_plus_v2_betapos_f": 63, "ecpa_plus_v2_born_f": 71, "ecpa_plus_pr_f": 63,
    "ecpa_plus_pr_born_f": 71, "ecpa_plus_v2_noborn_f": 63, "ecpa_plus_pr_noborn_f": 63,
    "ecpa_plus_v2_born_sym_f": 63,
}

#: rows the rule offers per round (see round_rows)
ROWS_PER_ROUND = {1: 1553, 2: 2477}

#: TRF iterations to budget for.  Recorded ls.nfev across all 29
#: previous checkpoints spans 12-67, so 60 is a pessimistic upper
#: bound rather than a typical value.  Used ONLY for sizing the
#: resource request -- no fit is stopped at this number.
ITERS_UPPER = 60

#: a fit projected to run longer than this on an ordinary 48-core node
#: earns one of the 18 sapphire nodes.  The threshold is not about
#: fairness: a job finishing in minutes gains nothing from twice the
#: cores, and 18 nodes against 20 jobs would monopolise the pool.
HEAVY_HOURS = 2.0

#: Cores for a heavy fit.  NOT 96, although 96 is what the sapphire
#: nodes have, and the scaling argument for 96 is sound -- the fits are
#: row-limited (2477 rows against 96 workers), so the pool stays full.
#:
#: The constraint is scheduling, measured rather than assumed: at plan
#: time NOT ONE of the 18 sapphire nodes had 96 idle CPUs (best was
#: 92, most were 20-60 idle), because they are shared and already
#: carry other work.  A -c 96 job cannot start until a whole node
#: drains, so all six heavy fits would have queued behind an event
#: that might not arrive for days -- which defeats the reason for
#: submitting everything at once, namely that the campaign's wall
#: clock should be the slowest FIT and not the slowest WAIT.
#:
#: 64 fits into holes that exist now (five nodes had >= 64 idle) and
#: still buys 1.33x over 48 on cores that are individually faster.
#: Raise to 96 if the partition is quiet; nothing else has to change.
HEAVY_CORES = 64

#: Memory per job.  NOT --mem=0: that requests the node's ENTIRE 500 GB
#: and makes the job wait for a completely free node on top of the core
#: requirement.  Measured peak RSS is ~0.3 GB per worker process, so
#: even 96 workers need well under 50 GB; these are generous.
MEM_HEAVY = "120G"
MEM_LIGHT = "64G"


def projected_wall_h(model: str, rnd: int, nproc: int) -> float:
    """Pessimistic wall-clock estimate, hours.

    evaluations ~ (n_params + 1) x iterations, because each TRF
    iteration costs one residual evaluation plus one per
    finite-difference Jacobian column.
    """
    evals = (N_FREE_PARAMS[model] + 1) * ITERS_UPPER
    r = 2 if rnd in (3, 4) else rnd
    secs = evals * ROWS_PER_ROUND[r] * T_ROW_S[model][r] / nproc
    return secs / 3600.0


def resources(model: str, rnd: int) -> dict:
    """Cores, memory and node constraint for one (entrant, round).

    The only nodes on the batch partition with more than 56 cores are
    the 18 sapphire ones (15 `shared` + 3 `gomez`, 96c/500 GB);
    everything else is mostly 40-48.  So asking for more than 48 cores
    and asking for sapphire are the same request, and it is spent only
    where the measured projection says it buys hours.
    """
    if projected_wall_h(model, rnd, 48) > HEAVY_HOURS:
        return dict(cores=HEAVY_CORES, constraint="sapphire",
                    nproc=HEAVY_CORES, mem=MEM_HEAVY)
    return dict(cores=48, constraint=None, nproc=48, mem=MEM_LIGHT)


def round_rows(rnd: int):
    """The rows the rule offers in this round, before any model sees
    them -- identical for every entrant."""
    rows = refit.load_rows(props=list(ROUNDS[rnd]["props"]))
    return refit.stratified_subset(rows, THIN, seed=SEED, by_prop=True)


# ----------------------------------------------------------- probing
def probe(model_name: str, rnd: int, per_cell: int = 5) -> dict:
    """Construct the entrant and ask it for a few rows of every
    (family, gas) cell the round offers, recording what it answers.

    This is both the pre-submission smoke test -- a model that cannot
    be built here must not be given a 200-hour job -- and the evidence
    for the capability table.  It is deliberately cheap: the exact
    per-row decline counts come from the real job's own prescreen,
    which the driver prints and the checkpoint stores.
    """
    from bench.core.refit import _classified_eval, evaluate_row
    from bench.models import get_model

    rows = round_rows(rnd)
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r.prop, r.gas or "-")].append(r)

    model = get_model(model_name)             # smoke test: constructs?
    cells = {}
    for cell in sorted(by_cell):
        g = by_cell[cell]
        step = max(len(g) // per_cell, 1)
        sample = g[::step][:per_cell]
        counts = defaultdict(int)
        why = None
        for row in sample:
            status, _ = _classified_eval(model, row)
            counts[status] += 1
            if status != "ok" and why is None:
                # the table has to say WHICH capability forced the
                # omission, so keep the model's own words, not just
                # the status word.
                try:
                    evaluate_row(model, row)
                except Exception as exc:
                    # NotAvailable is normally raised bare (it IS the
                    # message: the contract's optional capability is
                    # not implemented), so give it words.
                    msg = str(exc) or (
                        "property not provided by this model"
                        if type(exc).__name__ == "NotAvailable"
                        else "(no message)")
                    why = f"{type(exc).__name__}: {msg}"[:300]
        cells["|".join(cell)] = dict(
            offered=len(g), sampled=len(sample),
            status=dict(sorted(counts.items())), why=why)
    return dict(model=model_name, round=rnd, tag=ROUNDS[rnd]["tag"],
                engine=getattr(model, "engine", "?"),
                n_free_params=len(model.free_param_spec()),
                interpreter=sys.executable,
                rows_offered=len(rows), cells=cells)


#: error fraction above which the probe merely REMARKS on the entrant.
#: Scattered failures are ordinary: some genuinely hard points do not
#: converge, and the refit absorbs them as a 10-sigma penalty, counted
#: and reported.  They are not a reason to withhold a job.
NOTABLE_ERROR_FRACTION = 0.05


def gate(report: dict) -> list:
    """Reasons this (entrant, round) must NOT be given a long job.

    This exists so that a smoke test means something.  The first
    version of this campaign's smoke run checked only the probe's exit
    code, and happily passed an entrant whose every gas row was raising
    ``undefined symbol: ecpa_a_res`` from a Fortran library that
    predated its own sources.  A model that CONSTRUCTS is not a model
    that ANSWERS.

    The discriminator between a broken environment and hard physics is
    not the error RATE but its PATTERN.  A missing shared library or an
    unimportable module kills every row of a cell uniformly; a hard
    flash point fails on its own and its neighbours still answer.  So
    the blocking condition is a DEAD CELL -- a (family, gas) the model
    does not decline as unsupported, yet never once answers -- plus the
    degenerate case of an objective with nothing in it.
    """
    bad = []
    n_err = n_tot = n_obj = 0
    for k, v in report["cells"].items():
        st = v["status"]
        n_tot += v["sampled"]
        n_err += st.get("error", 0) + st.get("nonfinite", 0)
        if "ok" in st:
            n_obj += v["offered"]
            continue
        # not answered at all: fine if the model DECLARES it cannot
        # (unsupported / notavailable), broken if it tried and failed
        if v["sampled"] and (st.get("error", 0) + st.get("nonfinite", 0)
                             == v["sampled"]):
            bad.append(f"dead cell {k}: all {v['sampled']} sampled rows "
                       f"raised, none answered &mdash; {v.get('why')}")
    if n_obj == 0:
        bad.append("no row of this round is in the objective: the fit "
                   "would have nothing to minimize")
    report["error_fraction"] = round(n_err / max(n_tot, 1), 4)
    report["rows_in_objective"] = n_obj
    return bad


_SUPPORTED = ("ok",)


def capability_table(probes: list) -> str:
    """Markdown: for each entrant x round, which families, which gases,
    how many rows, and what capability forced each omission."""
    fams = list(ALL_FAMILIES)
    lines = []
    lines.append("### Families in the objective\n")
    head = "| entrant | round | " + " | ".join(fams) + " | rows offered |"
    lines.append(head)
    lines.append("|" + "---|" * (len(fams) + 3))
    for p in probes:
        marks, offered = [], 0
        for f in fams:
            cells = {k: v for k, v in p["cells"].items()
                     if k.split("|")[0] == f}
            if not cells:
                marks.append("&ndash;")       # not in this round's rule
                continue
            n_ok = sum(v["offered"] for v in cells.values()
                       if any(s in _SUPPORTED for s in v["status"]))
            if n_ok == 0:
                marks.append("no")
            else:
                marks.append(str(n_ok))
                offered += n_ok
        lines.append(f"| {p['model']} | {p['round']} | "
                     + " | ".join(marks) + f" | {offered} |")

    lines.append("\n### Gases in the solubility families\n")
    gases = sorted({k.split("|")[1] for p in probes for k in p["cells"]
                    if k.split("|")[0] in SOLUBILITY})
    lines.append("| entrant | round | " + " | ".join(gases) + " |")
    lines.append("|" + "---|" * (len(gases) + 2))
    for p in probes:
        marks = []
        for g in gases:
            cells = {k: v for k, v in p["cells"].items()
                     if k.split("|")[0] in SOLUBILITY
                     and k.split("|")[1] == g}
            if not cells:
                marks.append("&ndash;")
                continue
            ok = sum(v["offered"] for v in cells.values()
                     if any(s in _SUPPORTED for s in v["status"]))
            marks.append(str(ok) if ok else "no")
        lines.append(f"| {p['model']} | {p['round']} | "
                     + " | ".join(marks) + " |")

    lines.append("\n### Omissions, and the capability that forced each\n")
    lines.append("Cells the rule offered and the model did not answer, "
                 "grouped by the reason the model itself gave. Rows "
                 "omitted here are the ONLY admissible difference "
                 "between two entrants' objectives.\n")
    lines.append("| entrant | round | omitted cells | rows | "
                 "reason reported by the model |")
    lines.append("|---|---|---|---|---|")
    for p in probes:
        # group the omitted cells by the model's own message, so a
        # single capability limit is one table row and not fifteen
        byreason = defaultdict(list)
        for k in sorted(p["cells"]):
            v = p["cells"][k]
            if any(s in _SUPPORTED for s in v["status"]):
                continue
            byreason[(v.get("why") or "").replace("|", "\\|")].append(
                (k, v["offered"]))
        for why, cells in sorted(byreason.items(),
                                 key=lambda kv: -sum(c[1] for c in kv[1])):
            names = ", ".join(f"`{k.replace('|', '/')}`" for k, _ in cells)
            n = sum(c[1] for c in cells)
            lines.append(f"| {p['model']} | {p['round']} | {names} | "
                         f"{n} | {why} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--probe", metavar="MODEL")
    ap.add_argument("--round", type=int, choices=(1, 2, 3, 4, 5, 6, 7),
                    help="1 = u1, 2 = u2, 3 = uD (AAD objective), "
                         "4 = uD2 (uD without dh_sol), "
                         "5 = uD3 (uD2, gas families split by gas), "
                         "6 = G3 (uD3 on GasBrineBench v1.1.1, grouped CV), "
                         "7 = G2 (uD2 on GasBrineBench v1.1.1, grouped CV)")
    ap.add_argument("--cv-fold", type=int, default=None,
                    help="round 6: hold out this fold")
    ap.add_argument("--start", choices=UD_STARTS + (PERT_START, WARM_START),
                    default=None,
                    help="round 3 only: start point for --cli")
    ap.add_argument("--start-dir", default=None,
                    help="round 3 --start u2: directory of the u2 "
                         "checkpoints")
    ap.add_argument("--per-cell", type=int, default=5)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--cli", metavar="MODEL",
                    help="print the refit arguments for MODEL (needs "
                         "--round and --nproc)")
    ap.add_argument("--nproc", type=int, default=None,
                    help="worker count for --cli; default: whatever "
                         "--resources would allocate")
    ap.add_argument("--resources", metavar="MODEL",
                    help="print 'cores constraint nproc' for MODEL "
                         "(needs --round)")
    ap.add_argument("--plan", action="store_true",
                    help="print the whole campaign's resource plan")
    args = ap.parse_args(argv)

    if args.cli and args.round in (3, 4, 5, 6, 7):
        nproc = args.nproc or resources(args.cli, 3)["nproc"]
        print(" ".join(ud_args(args.cli, args.start or "pub", nproc,
                               args.start_dir, args.round, args.cv_fold)))
        return 0

    if args.cli:
        nproc = args.nproc or resources(args.cli, args.round)["nproc"]
        print(" ".join(run_args(args.cli, args.round, nproc)))
        return 0

    if args.resources:
        r = resources(args.resources, args.round)
        print(f"{r['cores']} {r['constraint'] or '-'} {r['nproc']} "
              f"{r['mem']}")
        return 0

    if args.plan:
        print(f"{'entrant':24s} {'rnd':>3s} {'rows':>5s} {'par':>4s} "
              f"{'s/row':>9s} {'h@48':>7s} {'h@alloc':>8s} {'alloc':>20s}")
        n_heavy = n_light = 0
        worst = 0.0
        for model in ENTRANTS:
            for rnd in (1, 2):
                r = resources(model, rnd)
                h48 = projected_wall_h(model, rnd, 48)
                hal = projected_wall_h(model, rnd, r["nproc"])
                worst = max(worst, hal)
                alloc = (f"{r['cores']}c "
                         + (r['constraint'] or 'any') + f" {r['mem']}")
                if r["constraint"]:
                    n_heavy += 1
                else:
                    n_light += 1
                print(f"{model:24s} {rnd:3d} {ROWS_PER_ROUND[rnd]:5d} "
                      f"{N_FREE_PARAMS[model]:4d} "
                      f"{T_ROW_S[model][rnd]:9.2e} {h48:7.2f} {hal:8.2f} "
                      f"{alloc:>20s}")
        print(f"\n{n_heavy} jobs on {HEAVY_CORES}-core sapphire nodes "
              f"(18 such nodes exist), {n_light} on ordinary nodes")
        print(f"threshold: > {HEAVY_HOURS} h projected at 48 cores")
        print(f"campaign wall clock ~ slowest single fit: {worst:.1f} h "
              f"(all jobs submitted together)")
        return 0

    if args.probe:
        rep = probe(args.probe, args.round, args.per_cell)
        PROBE_DIR.mkdir(parents=True, exist_ok=True)
        out = PROBE_DIR / f"probe_{args.probe}_r{args.round}.json"
        rep["gate"] = gate(rep)
        out.write_text(json.dumps(rep, indent=1))
        for cell in sorted(rep["cells"]):
            v = rep["cells"][cell]
            why = f"   {v['why']}" if v.get("why") else ""
            print(f"  {cell:34s} offered={v['offered']:5d} "
                  f"{v['status']}{why}")
        print(f"\nwrote {out}")
        if rep["gate"]:
            for r in rep["gate"]:
                print(f"GATE FAIL [{args.probe} round {args.round}]: {r}",
                      file=sys.stderr)
            return 1
        note = ("" if rep["error_fraction"] <= NOTABLE_ERROR_FRACTION
                else f"  (note: {rep['error_fraction']:.0%} of sampled "
                     f"rows fail to converge; the fit penalizes them)")
        print(f"GATE PASS [{args.probe} round {args.round}]  "
              f"rows_in_objective={rep['rows_in_objective']}{note}")
        return 0

    if args.table:
        probes = []
        for model in ENTRANTS:
            for rnd in (1, 2):
                f = PROBE_DIR / f"probe_{model}_r{rnd}.json"
                if f.exists():
                    probes.append(json.loads(f.read_text()))
                else:
                    print(f"missing probe: {f}", file=sys.stderr)
        md = capability_table(probes)
        out = PROBE_DIR / "capability_table.md"
        out.write_text(md)
        print(md)
        print(f"wrote {out}", file=sys.stderr)
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
