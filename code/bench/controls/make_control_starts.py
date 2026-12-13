"""Start files of the control entrants (warm_<model>_{all,f0..f9}.json in bench/results/starts_final).
    python3 bench/controls/make_control_starts.py MODEL        (one model per process, from code/)
noborn entrants: their published parameters (Paper IV / PR published sets with the transfer kij
refitted on v1.2 salt-free data); no Born(T) law, no CO2-Ca/Mg energy shift (that shift belongs
to the Born(T) law).  born_sym: the start file of the final SRK entrant (same parameter names)."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
model = sys.argv[1]
D = Path(__file__).resolve().parents[1] / "results" / "starts_final"
if model == "ecpa_plus_v2_born_sym_f":
    for f in ["all"] + [f"f{i}" for i in range(10)]:
        rec = json.loads((D / f"warm_ecpa_plus_v2_born_f_{f}.json").read_text())
        rec["model"] = model
        rec["note"] = "start of ecpa_plus_v2_born_f (symmetric pure-component control)"
        (D / f"warm_{model}_{f}.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
else:
    from bench.models import get_model
    x = {k: float(v) for k, v in get_model(model).published_params().items()}
    rec = dict(model=model, x_best=x, note="published parameters (control without the Born(T) law)")
    for f in ["all"] + [f"f{i}" for i in range(10)]:
        (D / f"warm_{model}_{f}.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
print(model, "starts written")
