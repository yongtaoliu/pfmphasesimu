import numpy as np

from pfmphase import FilmModel
from pfmphase import sspfm as sp


def test_waveform():
    bias, start = sp.bias_waveform(10.0, 4)
    assert len(bias) == 20 and bias[start] == 10.0 and bias[-1] == 10.0
    assert bias.min() == -10.0


def test_analyze_loop():
    bias, start = sp.bias_waveform(10.0, 20)
    b = bias[start:]
    half = (len(b) - 1) // 2
    # response falls on the ascending branch at +4 V, rises on the descending at -2 V
    pr = np.r_[np.tanh(-(b[:half + 1] + 2.0) / 0.5), np.tanh(-(b[half + 1:] - 4.0) / 0.5)]
    out = sp.analyze_loop(b, pr)
    assert out["switched"]
    assert abs(out["v_c_neg"] + 2.0) < 0.3 and abs(out["v_c_pos"] - 4.0) < 0.3
    assert abs(out["imprint"] - 1.0) < 0.3
    assert not sp.analyze_loop(b, np.full_like(b, 0.8))["switched"]


def test_tip_profile_and_windows():
    m = FilmModel((4, 16, 16), dx_nm=10, thickness_nm=20, elastic=False)
    f = sp.tip_profile(m, [(8, 8), (0, 0)], 20.0)
    assert f.shape == (2, 16, 16) and f[0, 8, 8] == 1.0 and f[1, 0, 0] == 1.0
    assert np.isclose(f[1, 0, 15], f[1, 0, 1])           # periodic
    w = sp.readout_weights(m, [(8, 8)], 20.0)
    assert np.isclose(float(w.sum()), 1.0)
    maps = np.arange(3 * 20 * 30, dtype=float).reshape(3, 20, 30)
    wins, centers = sp.crop_windows(maps, [(12, 9), (0, 0)], (8, 8))
    assert wins.shape == (3, 2, 8, 8)
    assert wins[0, 0, 4, 4] == maps[0, 9, 12] and tuple(centers[0]) == (4.0, 4.0)
    assert wins[0, 1, 4, 4] == maps[0, 0, 0]


def test_uniform_electrode_loop_switches_symmetrically():
    m = FilmModel((6, 8, 8), dx_nm=15.6, thickness_nm=30)
    v_max = 3.0 * m.volt_unit * m.nz * m.dz               # field of 3 E0
    res = sp.simulate_sspfm(m, m.uniform_state(1.0), [(4, 4)], v_max, n_quarter=5,
                            n_on=60, n_off=30, n_relax=40, profile="uniform")
    loop = res.loops[0]
    assert loop["switched"]
    assert loop["v_c_pos"] > 0 > loop["v_c_neg"]           # positive bias switches down
    assert abs(loop["imprint"]) < 0.15 * loop["width"]
    assert loop["pr_max"] > 0.7 and loop["pr_min"] < -0.7
