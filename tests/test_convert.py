import numpy as np

import matplotlib.pyplot as plt
import pytest

from pfmphase.convert import (convert, convert_p3, as_domains, load_image, C_UP, C_DOWN,
                              A_X, A_Y)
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


def test_convert_p3_matches_amplitude_phase_route():
    amp, pha, truth = make(a_width=12)
    p3 = np.select([truth == 1, truth == 0], [1.0, -1.0], 0.0)
    res = convert_p3(0.7 * p3, grid=64, scan_size_nm=(1000.0, 1000.0))    # arbitrary scale
    assert (res["labels_native"] == truth).mean() > 0.98
    dom = as_domains(res)
    assert dom["P3"].shape == (64, 64) and abs(dom["dx_nm"] - 1000 / 64) < 1e-9
    assert "amplitude" not in dom
    ref = convert(amp, pha, up_phase_deg=180.0, grid=64)
    assert (np.sign(np.round(dom["P3"])) == np.sign(np.round(ref["P3"]))).mean() > 0.95


def test_load_image_formats(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.uniform(-180, 180, (20, 30))
    np.save(tmp_path / "a.npy", a)
    np.savez(tmp_path / "a.npz", phase=a, other=np.zeros(3))
    np.savetxt(tmp_path / "a.csv", a, delimiter=",")
    for name in ("a.npy", "a.npz", "a.csv"):
        assert np.allclose(load_image(tmp_path / name), a)
    # 8-bit grey image: same picture when plotted with the origin at the bottom
    plt.imsave(tmp_path / "a.png", a, cmap="gray", vmin=-180, vmax=180, origin="lower")
    b = load_image(tmp_path / "a.png", value_range=(-180, 180))
    assert b.shape == a.shape and np.abs(b - a).max() < 2 * 360 / 255    # 8-bit grey levels
    plt.imsave(tmp_path / "c.png", a, cmap="viridis", origin="lower")
    with pytest.warns(UserWarning):
        load_image(tmp_path / "c.png")
    with pytest.raises(ValueError):
        np.savez(tmp_path / "two.npz", x=a, y=a)
        load_image(tmp_path / "two.npz")
