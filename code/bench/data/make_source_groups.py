"""Generate source_groups.csv: every distinct `source` cell of the vendored
GasBrineBench CSVs -> published paper -> lab group.

  python3 make_source_groups.py /path/to/GasBrineBench

The parsing of the free-form source keys is GasBrineBench's own
(tools/make_sources.py: apply_source_key_fix, parse_source_key,
canonical_id), so the key -> paper map is the one SOURCES.md uses.

Lab group = lower-cased first-author surname.  Two papers by the same
first author are treated as one group for cross-validation: the same
laboratory, apparatus and often the same sample preparation.  The rule
is deliberately conservative: common surnames (Wang, Liu, Guo, Zhao)
merge unrelated groups, which only makes the held-out set LESS likely to
share a laboratory with the training set, never more.
"""
import csv
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FAMILIES = ["solubility", "y_h2o", "rho", "phi_osm", "psat_ratio",
            "dh_sol", "eps_r", "ternary"]


def main(gbb):
    sys.path.insert(0, str(Path(gbb) / "tools"))
    import make_sources as ms
    rows = {}
    for fam in FAMILIES:
        d = pd.read_csv(HERE / f"{fam}.csv", keep_default_na=False)
        for src, g in d.groupby("source"):
            rec = rows.setdefault(src, dict(source=src, n_rows=0, families=set()))
            rec["n_rows"] += len(g)
            rec["families"].add(fam)
    out = []
    for src, rec in sorted(rows.items()):
        fixed = ms.apply_source_key_fix(src)
        surname, year, suffix = ms.parse_source_key(fixed)
        out.append(dict(source=src, paper=ms.canonical_id(surname, year, suffix),
                        group=surname.lower().replace(" ", ""),
                        n_rows=rec["n_rows"],
                        families=";".join(sorted(rec["families"]))))
    with open(HERE / "source_groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), "source keys,", len({o["paper"] for o in out}), "papers,",
          len({o["group"] for o in out}), "groups")


if __name__ == "__main__":
    main(sys.argv[1])
