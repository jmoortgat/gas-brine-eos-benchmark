"""Round G2/G3 'warm' start: each fold resumes from ITS OWN earlier checkpoint."""
from bench import campaign as C


def _arg(args, flag):
    return args[args.index(flag) + 1]


def test_warm_start_is_per_fold():
    a = C.ud_args("esaft_vr_mie_teqp_nb", "warm", 32, "/starts", rnd=7, cv_fold=3)
    assert _arg(a, "--tag") == "G2_warm_f3"
    assert _arg(a, "--x0-from") == "/starts/warm_esaft_vr_mie_teqp_nb_f3.json"
    assert _arg(a, "--x0-label") == "warm" and _arg(a, "--cv-fold") == "3"


def test_warm_start_all_data():
    a = C.ud_args("esaft_vr_mie_teqp_nb", "warm", 32, "/starts", rnd=7)
    assert _arg(a, "--tag") == "G2_warm"
    assert _arg(a, "--x0-from") == "/starts/warm_esaft_vr_mie_teqp_nb_all.json"
    assert "--cv-fold" not in a


def test_numba_entrant_is_registered():
    from bench.models import REGISTRY
    assert "esaft_vr_mie_teqp_nb" in REGISTRY
    assert C.RESCORE_AS["esaft_vr_mie_teqp_nb"] == "esaft_vr_mie_teqp_nb"
