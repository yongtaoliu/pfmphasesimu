import numpy as np

from pfmphase import FilmModel, fit, sspfm
from pfmphase.bo import minimize_bo


def _domains():
    P3 = np.ones((24, 24))
    P3[:, :12] = -1.0
    z = np.zeros_like(P3)
    return dict(P1=z, P2=z, P3=P3, labels=(P3 > 0).astype(np.uint8), dx_nm=15.6)


SIM = dict(nz=4, window=(12, 12), radius_nm=30.0)
BIAS = np.r_[np.linspace(0, 26, 4)[1:], np.linspace(26, -26, 7)[1:], np.linspace(-26, 0, 4)[1:]]
POINTS = np.array([(12.0, 12.0), (18.0, 12.0), (6.0, 12.0)])


def test_bo_beats_random_search():
    x0 = np.array([0.3, 0.7])
    f = lambda x: float(((x - x0) ** 2).sum())
    X, y = minimize_bo(f, 2, n_init=6, n_iter=14, seed=0)
    rng = np.random.default_rng(0)
    assert y.min() < 2e-3
    assert y.min() < min(f(r) for r in rng.random((20, 2)))


def test_bo_resumes_from_history():
    f = lambda x: float(((x - 0.4) ** 2).sum())
    X, y = minimize_bo(f, 2, n_init=5, n_iter=3, seed=0)
    calls = []
    X2, y2 = minimize_bo(lambda x: calls.append(1) or f(x), 2, n_init=5, n_iter=6,
                         seed=0, X0=X, y0=y)
    assert len(calls) == 3 and len(y2) == 11 and np.allclose(y2[:8], y)


def test_scale_offset():
    sim = np.linspace(-1, 1, 50)
    a, b, e = fit.scale_offset(sim, -35.0 * sim + 5.0)
    assert np.isclose(a, -35.0) and np.isclose(b, 5.0) and e < 1e-10
    assert fit.scale_offset(np.zeros(50), sim)[2] > 0.99      # flat loop: loss ~ 1


def test_param_mapping_roundtrip():
    for p in fit.space(("t_on", "dx_reduced", "eps_b", "noise", "screening_length_nm")):
        for u in (0.0, 0.37, 1.0):
            assert np.isclose(p.to_unit(p.from_unit(u)), u)
    assert fit.space(("t_on",), t_on=(1, 8))[0].high == 8


def test_custom_bias_sequence():
    m = FilmModel((4, 12, 12), dx_nm=15.6, thickness_nm=30)
    res = sspfm.simulate_sspfm(m, m.uniform_state(1.0), [(6, 6)], bias=BIAS, n_on=10,
                               n_off=10, n_relax=10)
    assert np.array_equal(res.bias, BIAS) and res.pr_off.shape == (1, len(BIAS))
    assert sspfm.last_cycle_start(sspfm.bias_waveform(10.0, 4)[0]) == 3


def test_objective_is_zero_at_the_truth_and_fit_runs(tmp_path):
    true = dict(t_on=1.0, dx_reduced=0.55, eps_b=20.0)
    blank = fit.Measured(BIAS, np.zeros((3, len(BIAS))), POINTS)
    sim = fit.LoopObjective(_domains(), blank, 30.0, **SIM).simulate(true, np.arange(3))
    assert np.ptp(sim.pr_off) > 0.5                     # the loops do switch
    meas = fit.Measured(BIAS, -35.0 * sim.pr_off + 5.0, POINTS)
    path = tmp_path / "measured.npz"
    fit.save_measured(path, meas.bias, meas.response, meas.points_px)
    loaded = fit.load_measured(str(path))
    assert np.allclose(loaded.response, meas.response)

    obj = fit.LoopObjective(_domains(), loaded, 30.0, train_idx=[0, 1], **SIM)
    at_truth = obj.evaluate(true)
    assert at_truth["loss"] < 1e-8 and np.isclose(at_truth["scale"], -35.0)
    assert obj.evaluate(dict(t_on=0.3, dx_reduced=0.3, eps_b=60.0))["loss"] > 0.05

    hist = tmp_path / "history.json"
    res = fit.fit_parameters(obj, fit.space(("t_on", "dx_reduced"), t_on=(0.5, 2.0)),
                             n_init=5, n_iter=3, history_path=str(hist),
                             validation_idx=[2], verbose=False)
    assert len(res.history) == 8 and hist.exists()
    assert res.best_loss == min(h["loss"] for h in res.history)
    assert res.validation_loss is not None
    fit.plot_fit(str(tmp_path / "fit.png"), res, obj, [2])
    assert res.n_init == 5
    fig = fit.plot_optimization(str(tmp_path / "process.png"), res, truth=true)
    assert len(fig.axes) >= 3 and (tmp_path / "process.png").exists()
    fit.save_fit(str(tmp_path / "fit.json"), res, obj)

    # a first guess is evaluated first and counts as a point of the initial design
    guess = dict(t_on=1.5, dx_reduced=0.6)
    res2 = fit.fit_parameters(obj, fit.space(("t_on", "dx_reduced"), t_on=(0.5, 2.0)),
                              n_init=3, n_iter=1, verbose=False, start=guess)
    assert len(res2.history) == 4 and res2.n_init == 3
    assert all(np.isclose(res2.history[0]["params"][k], v) for k, v in guess.items())
    try:
        fit.fit_parameters(obj, fit.space(("t_on",)), n_init=2, n_iter=0, verbose=False,
                           start=dict(t_on=99.0))
        assert False
    except ValueError:
        pass
