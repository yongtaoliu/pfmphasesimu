import numpy as np

from pfmphase.convert import convert, C_UP, C_DOWN, A_X, A_Y
from pfmphase.synthetic import make


def test_synthetic_scan_is_recovered():
    amp, pha, truth = make(a_width=12)
    res = convert(amp, pha, up_phase_deg=180.0)
    lab = res["labels"]
    assert (lab == truth).mean() > 0.98
    a_true, a_found = truth >= 2, lab >= 2
    assert (a_true & a_found).sum() / (a_true | a_found).sum() > 0.85
    # stripe axes
    assert (lab[truth == A_X] == A_X).mean() > 0.95
    assert (lab[truth == A_Y] == A_Y).mean() > 0.95
    # background offset (15 % of the signal in the synthetic scan)
    assert abs(res["response_info"]["background_over_signal"] - 0.15) < 0.03


def test_up_phase_flips_polarity():
    amp, pha, truth = make()
    a = convert(amp, pha, up_phase_deg=180.0, find_a=False)["labels"]
    b = convert(amp, pha, up_phase_deg=0.0, find_a=False)["labels"]
    assert ((a == C_UP) == (b == C_DOWN)).all()


def test_resampling_and_radians():
    amp, pha, _ = make()
    res = convert(amp[:180], np.deg2rad(pha[:180]), grid=64, scan_size_nm=(2000, 1406))
    assert res["phase_unit"] == "rad"
    assert res["P3"].shape == (45, 64)
    assert abs(res["dx_nm"][0] - 2000 / 64) < 1e-9


def test_broad_a_domains():
    """Broad stripes (the default): two of them touch, so a few hundred pixels
    at the junction stay "unknown" and the accuracy is a little lower."""
    amp, pha, truth = make()
    lab = convert(amp, pha, up_phase_deg=180.0)["labels"]
    assert (lab == truth).mean() > 0.96
    a_true, a_found = truth >= 2, lab >= 2
    assert (a_true & a_found).sum() / (a_true | a_found).sum() > 0.9
    assert (lab[truth == A_X] == A_X).mean() > 0.88
    assert (lab[truth == A_Y] == A_Y).mean() > 0.88
