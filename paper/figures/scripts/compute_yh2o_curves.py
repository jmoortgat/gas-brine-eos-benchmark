"""Compute model y_H2O(P) curves for fig_yh2o via the bench registry.

Run TWICE (the engines live in different interpreters); each run writes
its own CSV under paper/figures/data/ and the plot script combines
them:

    python3 compute_yh2o_curves.py system
    <SAFT python> compute_yh2o_curves.py venv

Panels (chosen for data coverage, see fig_yh2o.py):
    A  co2 / pure water, 298.15 K (Hou, Valtz, King data)
    B  co2 / pure water, 373.15 K (Hou, Muller, Todheide data)
    C  co2 / 2.56 mol/kg NaCl, 358.15 K (Jooss 2026 data)

Every curve uses the entrant of the final run. Failures/Unsupported are recorded as NaN and simply leave
gaps in the curves.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
sys.path.insert(0, str(CODE))

from bench.models import get_model  # noqa: E402

PANELS = {
    "A": dict(gas="co2", T_K=298.15, m_NaCl=0.0,
              P=np.geomspace(5.0, 210.0, 24)),
    "B": dict(gas="co2", T_K=373.15, m_NaCl=0.0,
              P=np.geomspace(6.0, 1000.0, 24)),
    "C": dict(gas="co2", T_K=358.15, m_NaCl=2.56,
              P=np.geomspace(10.0, 700.0, 24)),
}

from bench import assemble_one as A1  # noqa: E402  (the final run)

#: entrants of the final run, at their re-optimized parameters (all-data fit)
GROUPS = {
    "system": ["spycher_pruess", "sw_original", "sw_msw", "e_pr_cpa_nb", "ecpa_plus_v2_born_f"],
    "venv": ["epcsaft", "esaft_vr_mie_teqp_nb"],
    # own process: the PR entrant cannot share one with ms-eCPA+ (SRK)
    "pr": ["ecpa_plus_pr_born_f"],
}


def _model(entrant):
    """The entrant at its re-optimized parameters (all-data fit of the final run)."""
    import json
    model = get_model(entrant)
    st = A1.START_OF.get(entrant, A1.START)
    x = json.loads((A1.ONE / f"refit_{entrant}_G2_{st}.json").read_text())["x_best"]
    model.set_params({k: v for k, v in x.items() if k in model.published_params()})
    return model


def main(group):
    rows = []
    for entrant in GROUPS[group]:
        name = A1.NAMES[entrant]          # model name of the figure code
        model = _model(entrant)
        for panel, spec in PANELS.items():
            m = spec["m_NaCl"]
            mi = (m, m, 0.0, 0.0, 0.0, 0.0)  # IONS order Na, Cl, ...
            for P in spec["P"]:
                try:
                    y = float(model.y_h2o(spec["gas"], spec["T_K"],
                                          float(P), mi))
                except Exception as exc:  # noqa: BLE001
                    print(f"  {name} {panel} P={P:.1f}: "
                          f"{exc.__class__.__name__}: {exc}")
                    y = float("nan")
                rows.append(dict(panel=panel, model=name,
                                 T_K=spec["T_K"], m_NaCl=m,
                                 P_bar=float(P), y=y))
            print(f"{name} panel {panel} done")
    out = HERE.parent / "data" / f"yh2o_curves_{group}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
