"""Fit uniform model parameters to measured SS-PFM loops by Bayesian
optimization.

Parameters that can be fitted (all uniform over the film)
---------------------------------------------------------
    t_on                 length of one bias pulse in reduced time units,
                         t_on = pulse duration * alpha0 * L. With the pulse
                         duration known from the experiment, this is the
                         kinetic coefficient L. The number of time steps is
                         t_on / dt; the bias-off time is off_ratio * t_on,
                         where off_ratio is the ratio of your off and on times.
    dx_reduced           wall width in grid points, i.e. wall energy and grid
                         pinning (equivalent to the gradient coefficient).
    eps_b                background permittivity.
    noise                Langevin noise amplitude                  (optional)
    screening_length_nm  effective screening length of the surface (optional)

No bias scale is fitted: the simulation is run at the measured biases.

Measured data file (.npz)
-------------------------
    bias        (n,)    pulse biases in volts, in the order applied
    response    (B, n)  off-field response of B loops (any units)
    points_px   (B, 2)  tip positions (x, y) in grid points of the domain map
                        (or points_nm, in nanometres from the image origin)
    response_on (B, n)  optional on-field response

Objective
---------
For each parameter set the loops are simulated at the training positions with
the measured bias sequence. One global scale and one global offset map the
simulated response (<P3>/P0) onto the measured units by least squares; the
loss is the RMS residual divided by the standard deviation of the measured
data (1.0 means "no better than a constant", 0 is a perfect match). A scale
of either sign is allowed, so the sign convention of the measured response
does not matter. Runs that fail or go unstable get a loss of 2.
"""
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import sspfm
from .bo import minimize_bo
from .film import stable_dt
from .materials import pbtio3


# ----------------------------------------------------------------------------
# Measured loops
# ----------------------------------------------------------------------------
@dataclass
class Measured:
    bias: np.ndarray                 # (n,)
    response: np.ndarray             # (B, n) off-field
    points_px: np.ndarray            # (B, 2)
    response_on: np.ndarray = None   # (B, n) or None


def save_measured(path, bias, response, points_px, response_on=None):
    d = dict(bias=np.asarray(bias, float), response=np.asarray(response, float),
             points_px=np.asarray(points_px, float))
    if response_on is not None:
        d["response_on"] = np.asarray(response_on, float)
    np.savez_compressed(path, **d)


def load_measured(path, dx_nm=None):
    d = np.load(path, allow_pickle=False)
    for k in ("bias", "response"):
        if k not in d:
            raise ValueError(f"{path} has no array '{k}' (found {list(d.keys())})")
    bias = np.asarray(d["bias"], float).ravel()
    resp = np.atleast_2d(np.asarray(d["response"], float))
    if "points_px" in d:
        pts = np.atleast_2d(d["points_px"]).astype(float)
    elif "points_nm" in d:
        if not dx_nm:
            raise ValueError("points_nm given: the grid spacing dx_nm is needed")
        pts = np.atleast_2d(d["points_nm"]).astype(float) / dx_nm
    else:
        raise ValueError(f"{path} needs 'points_px' or 'points_nm'")
    if resp.shape != (len(pts), len(bias)):
        raise ValueError(f"response has shape {resp.shape}, expected "
                         f"(number of points, number of biases) = {(len(pts), len(bias))}")
    on = np.atleast_2d(np.asarray(d["response_on"], float)) if "response_on" in d else None
    if on is not None and on.shape != resp.shape:
        raise ValueError("response_on must have the same shape as response")
    return Measured(bias, resp, pts, on)


# ----------------------------------------------------------------------------
# Search space
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def from_unit(self, u):
        if self.log:
            v = np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low)))
        else:
            v = self.low + u * (self.high - self.low)
        return int(round(v)) if self.integer else float(v)

    def to_unit(self, v):
        if self.log:
            return (np.log(v) - np.log(self.low)) / (np.log(self.high) - np.log(self.low))
        return (v - self.low) / (self.high - self.low)


#: default ranges; change them with `space(...)`
RANGES = {
    "t_on": Param("t_on", 0.5, 16.0, log=True),
    "dx_reduced": Param("dx_reduced", 0.25, 0.8),
    "eps_b": Param("eps_b", 5.0, 100.0, log=True),
    "noise": Param("noise", 0.0, 0.05),
    "screening_length_nm": Param("screening_length_nm", 0.0, 0.03),
}
DEFAULTS = dict(t_on=2.4, dx_reduced=0.5, eps_b=10.0, noise=0.0, screening_length_nm=0.0)


def space(names=("t_on", "dx_reduced", "eps_b"), **ranges):
    """Search space: the named parameters, with optional (low, high) overrides,
    e.g. space(("t_on", "eps_b"), t_on=(1, 8))."""
    out = []
    for n in names:
        if n not in RANGES:
            raise ValueError(f"unknown parameter '{n}'; choose from {list(RANGES)}")
        p = RANGES[n]
        if n in ranges:
            lo, hi = ranges[n]
            p = Param(n, lo, hi, p.log, p.integer)
        out.append(p)
    return out


# ----------------------------------------------------------------------------
# Objective
# ----------------------------------------------------------------------------
def scale_offset(sim, meas, fit_offset=True):
    """Least-squares scale a and offset b with a*sim + b ~ meas.
    Returns (a, b, normalized RMS residual)."""
    s, m = np.ravel(sim), np.ravel(meas)
    if fit_offset:
        A = np.column_stack([s, np.ones_like(s)])
        (a, b), *_ = np.linalg.lstsq(A, m, rcond=None)
    else:
        a, b = float(s @ m / max(s @ s, 1e-30)), 0.0
    res = a * s + b - m
    return float(a), float(b), float(np.sqrt(np.mean(res**2)) / max(m.std(), 1e-30))


class LoopObjective:
    """Mismatch between simulated and measured SS-PFM loops.

    domains      : dict from `sspfm.load_domains` (or the path of the file)
    measured     : `Measured` (or the path of the file)
    thickness_nm : film thickness
    train_idx    : indices of the loops used for fitting (default: all)
    off_ratio    : bias-off time / bias-on time of the experiment
    use_on_field : also fit the on-field loops, if the data has them
    fixed        : values for the parameters that are not fitted
    Remaining keyword arguments (nz, window, radius_nm, profile,
    misfit_strain, a_domains, elastic, backend, batch_size, dx_nm) are passed
    to `sspfm.sspfm_on_domains`.
    """

    def __init__(self, domains, measured, thickness_nm, *, train_idx=None, off_ratio=1.0,
                 use_on_field=True, fit_offset=True, fixed=None, T_C=25.0, **sim_kwargs):
        self.domains = sspfm.load_domains(domains) if isinstance(domains, str) else domains
        dx = sim_kwargs.get("dx_nm") or self.domains.get("dx_nm")
        self.measured = load_measured(measured, dx) if isinstance(measured, str) else measured
        self.thickness_nm = float(thickness_nm)
        n = len(self.measured.points_px)
        self.train_idx = np.arange(n) if train_idx is None else np.asarray(train_idx, int)
        self.off_ratio = float(off_ratio)
        self.use_on_field = bool(use_on_field) and self.measured.response_on is not None
        self.fit_offset = fit_offset
        self.fixed = dict(DEFAULTS)
        self.fixed.update(fixed or {})
        self.T_C = T_C
        self.sim_kwargs = sim_kwargs
        self.n_evaluations = 0

    def simulate(self, params, idx=None):
        """Simulate the loops at measured positions `idx` for a parameter dict."""
        p = dict(self.fixed)
        p.update(params)
        idx = self.train_idx if idx is None else np.asarray(idx, int)
        mat = pbtio3(T_C=self.T_C, eps_b=float(p["eps_b"]))
        dt = stable_dt(mat, self.sim_kwargs.get("elastic", True))
        n_on = max(1, int(round(p["t_on"] / dt)))
        n_off = max(1, int(round(self.off_ratio * n_on)))
        res, _ = sspfm.sspfm_on_domains(
            self.domains, self.measured.points_px[idx], self.thickness_nm,
            bias=self.measured.bias, n_on=n_on, n_off=n_off, n_relax=max(100, 2 * n_on),
            dx_reduced=float(p["dx_reduced"]), noise=float(p["noise"]),
            screening_length_nm=float(p["screening_length_nm"]),
            material=mat, **self.sim_kwargs)
        return res

    def evaluate(self, params, idx=None):
        """Loss and details for a parameter dict at positions `idx`."""
        idx = self.train_idx if idx is None else np.asarray(idx, int)
        out = dict(params=dict(params))
        try:
            res = self.simulate(params, idx)
            ok = np.isfinite(res.pr_off).all() and np.isfinite(res.pr_on).all()
        except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            ok, out["error"] = False, str(exc)
        if not ok:
            out.update(loss=2.0, failed=True)
            return out
        a, b, e_off = scale_offset(res.pr_off, self.measured.response[idx], self.fit_offset)
        out.update(scale=a, offset=b, loss_off=e_off, sim_off=res.pr_off)
        loss = e_off
        if self.use_on_field:
            a2, b2, e_on = scale_offset(res.pr_on, self.measured.response_on[idx], self.fit_offset)
            out.update(scale_on=a2, offset_on=b2, loss_on=e_on, sim_on=res.pr_on)
            loss = 0.5 * (e_off + e_on)
        out.update(loss=float(loss), failed=False)
        return out

    def __call__(self, params):
        self.n_evaluations += 1
        return self.evaluate(params)["loss"]


# ----------------------------------------------------------------------------
# Optimization
# ----------------------------------------------------------------------------
@dataclass
class FitResult:
    best_params: dict
    best_loss: float
    history: list                    # [{params, loss, seconds}, ...] in order
    space: list
    validation_loss: float = None
    best: dict = field(default_factory=dict)          # evaluate() at the best point
    validation: dict = field(default_factory=dict)    # evaluate() on held-out loops
    n_init: int = 0                  # evaluations that belong to the initial design


def fit_parameters(objective, search_space=None, n_init=12, n_iter=40, seed=0,
                   history_path=None, validation_idx=None, verbose=True, start=None):
    """Bayesian optimization of the parameters in `search_space`.

    start : optional dict with a first guess of the parameters. It is
        evaluated first and counts as one point of the initial design.

    history_path : JSON file updated after every evaluation. If it exists the
        run continues from it (the search space must be the same).
    validation_idx : indices of measured loops that were held out of the fit;
        the best parameters are evaluated on them at the end.
    """
    sp = search_space or space()
    names = [p.name for p in sp]
    history = []
    if history_path and os.path.exists(history_path):
        with open(history_path) as fh:
            saved = json.load(fh)
        if saved.get("names") != names:
            raise ValueError(f"{history_path} was written for parameters {saved.get('names')}, "
                             f"not {names}")
        history = saved["history"]
        if verbose:
            print(f"continuing from {len(history)} evaluations in {history_path}")

    def to_params(u):
        return {p.name: p.from_unit(float(ui)) for p, ui in zip(sp, u)}

    def func(u):
        params = to_params(u)
        t0 = time.time()
        loss = objective(params)
        history.append(dict(params=params, loss=loss, seconds=round(time.time() - t0, 1)))
        if history_path:
            with open(history_path, "w") as fh:
                json.dump(dict(names=names, history=history), fh, indent=1)
        if verbose:
            best = min(h["loss"] for h in history)
            txt = ", ".join(f"{k}={v:.4g}" for k, v in params.items())
            print(f"  [{len(history):3d}] loss {loss:.4f} (best {best:.4f})  {txt}  "
                  f"{history[-1]['seconds']:.0f} s", flush=True)
        return loss

    if start is not None and not history:
        for p in sp:
            if not p.low <= start[p.name] <= p.high:
                raise ValueError(f"start value of {p.name} is outside its range "
                                 f"[{p.low:g}, {p.high:g}]")
        func([p.to_unit(start[p.name]) for p in sp])
    X0 = [[p.to_unit(h["params"][p.name]) for p in sp] for h in history]
    y0 = [h["loss"] for h in history]
    minimize_bo(func, len(sp), n_init=n_init, n_iter=n_iter, seed=seed,
                X0=X0 or None, y0=y0 or None)
    i = int(np.argmin([h["loss"] for h in history]))
    res = FitResult(best_params=history[i]["params"], best_loss=history[i]["loss"],
                    history=history, space=sp, n_init=min(int(n_init), len(history)))
    res.best = objective.evaluate(res.best_params)
    if validation_idx is not None and len(validation_idx):
        v = objective.evaluate(res.best_params, validation_idx)
        if not v["failed"]:
            # judge the held-out loops with the scale and offset from the fit
            m = objective.measured.response[np.asarray(validation_idx, int)]
            r = res.best["scale"] * v["sim_off"] + res.best["offset"] - m
            v["loss_fixed_scale"] = float(np.sqrt(np.mean(r**2)) / max(m.std(), 1e-30))
            res.validation_loss = v["loss_fixed_scale"]
        res.validation = v
    return res


def split_indices(n, holdout_fraction=0.25, seed=0):
    """Random split into (train, validation) indices."""
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(holdout_fraction * n))
    if n >= 2 and holdout_fraction > 0:
        k = min(max(k, 1), n - 1)
    return np.sort(idx[k:]), np.sort(idx[:k])


def save_fit(path, result: FitResult, objective=None):
    """Write the best parameters and the full history as JSON."""
    out = dict(best_params=result.best_params, best_loss=result.best_loss,
               validation_loss=result.validation_loss,
               scale=result.best.get("scale"), offset=result.best.get("offset"),
               search_space=[dict(name=p.name, low=p.low, high=p.high, log=p.log)
                             for p in result.space],
               history=result.history)
    if objective is not None:
        out["fixed"] = {k: v for k, v in objective.fixed.items() if k not in result.best_params}
        out["train_idx"] = objective.train_idx.tolist()
        out["off_ratio"] = objective.off_ratio
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


def plot_optimization(path, result: FitResult, truth=None, pair=None):
    """Figure of the optimization process.

    Left:   loss of every evaluation in order (initial design, then the
            points chosen by the optimizer) and the best loss so far.
    Middle: where the optimizer sampled, for two of the parameters, drawn over
            the final surrogate model (the Gaussian-process estimate of the
            loss, with the other parameters at their best values). Numbers
            give the order of the evaluations.
    Right:  loss against each parameter.

    truth : optional dict of known parameter values (twin experiments), drawn
            as a star.
    pair  : names of the two parameters for the middle panel (default: the
            first two of the search space).
    path  : file to save to, or None. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from .bo import GaussianProcess

    sp = result.space
    names = [p.name for p in sp]
    hist = result.history
    loss = np.array([h["loss"] for h in hist])
    n0 = result.n_init
    order = np.arange(1, len(loss) + 1)
    U = np.array([[p.to_unit(h["params"][p.name]) for p in sp] for h in hist])
    best = int(np.argmin(loss))
    two = len(sp) >= 2
    fig, ax = plt.subplots(1, 3 if two else 2, figsize=(17 if two else 11, 4.6))

    a = ax[0]
    a.plot(order[:n0], loss[:n0], "s", color="0.55", ms=6, label="initial design")
    a.plot(order[n0:], loss[n0:], "o", color="C0", ms=6, label="chosen by the optimizer")
    a.plot(order, np.minimum.accumulate(loss), "-", color="C3", label="best so far")
    if n0 < len(loss):
        a.axvline(n0 + 0.5, color="0.7", ls=":")
    a.set_xlabel("evaluation"); a.set_ylabel("loss"); a.set_title("progress of the optimization")
    a.legend(fontsize=8)

    if two:
        pair = pair or names[:2]
        i, j = names.index(pair[0]), names.index(pair[1])
        a = ax[1]
        if len(loss) >= 4:
            gp = GaussianProcess().fit(U, loss)
            g = np.linspace(0, 1, 60)
            G1, G2 = np.meshgrid(g, g, indexing="xy")
            Xg = np.tile(U[best], (G1.size, 1))
            Xg[:, i], Xg[:, j] = G1.ravel(), G2.ravel()
            mu = gp.predict(Xg)[0].reshape(G1.shape)
            vx = np.array([sp[i].from_unit(v) for v in g], float)
            vy = np.array([sp[j].from_unit(v) for v in g], float)
            cs = a.contourf(vx, vy, mu, levels=14, cmap="viridis_r", alpha=0.85)
            fig.colorbar(cs, ax=a, shrink=0.85, label="surrogate estimate of the loss")
        px = [h["params"][names[i]] for h in hist]
        py = [h["params"][names[j]] for h in hist]
        a.plot(px[:n0], py[:n0], "s", color="w", mec="k", ms=7, label="initial design")
        a.plot(px[n0:], py[n0:], "o", color="C0", mec="k", ms=7, label="chosen by the optimizer")
        for k, (x_, y_) in enumerate(zip(px, py)):
            a.annotate(str(k + 1), (x_, y_), textcoords="offset points", xytext=(5, 4), fontsize=7)
        a.plot(px[best], py[best], "*", color="C3", mec="k", ms=17, label="best")
        if truth and names[i] in truth and names[j] in truth:
            a.plot(truth[names[i]], truth[names[j]], "P", color="gold", mec="k", ms=11,
                   label="true value")
        if sp[i].log:
            a.set_xscale("log")
        if sp[j].log:
            a.set_yscale("log")
        a.set_xlabel(names[i]); a.set_ylabel(names[j])
        a.set_title("sampled points and the final surrogate")
        a.legend(fontsize=7, loc="best")

    a = ax[-1]
    for k, p in enumerate(sp):
        v = np.array([h["params"][p.name] for h in hist], float)
        a.plot(U[:, k], loss, "o", ms=5, color=f"C{k + 1}", alpha=0.8,
               label=f"{p.name}  [{p.low:g}, {p.high:g}]{' log' if p.log else ''}")
        a.plot(U[best, k], loss[best], "*", ms=14, color=f"C{k + 1}", mec="k")
    a.set_xlabel("position within the search range (0 = low, 1 = high)")
    a.set_ylabel("loss"); a.set_title("loss against each parameter (star: best)")
    a.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_fit(path, result: FitResult, objective: LoopObjective, validation_idx=None,
             max_loops=8):
    """Figure: convergence, and measured against simulated loops."""
    import matplotlib
    import matplotlib.pyplot as plt

    meas = objective.measured
    panels = [("fit", i, j) for j, i in enumerate(objective.train_idx)]
    if validation_idx is not None and result.validation and not result.validation.get("failed", True):
        panels += [("held out", i, j) for j, i in enumerate(validation_idx)]
    panels = panels[:max_loops]
    ncol = min(4, max(2, len(panels)))
    nrow = 1 + int(np.ceil(len(panels) / ncol))
    fig = plt.figure(figsize=(4.0 * ncol, 3.4 * nrow))
    ax = fig.add_subplot(nrow, 1, 1)
    loss = np.array([h["loss"] for h in result.history])
    ax.plot(np.arange(1, len(loss) + 1), loss, "o", ms=4, color="0.6", label="each evaluation")
    ax.plot(np.arange(1, len(loss) + 1), np.minimum.accumulate(loss), "-", color="C3",
            label="best so far")
    ax.set_xlabel("evaluation"); ax.set_ylabel("loss (normalized RMS residual)")
    txt = ", ".join(f"{k} = {v:.4g}" for k, v in result.best_params.items())
    val = "" if result.validation_loss is None else f"; held-out loss {result.validation_loss:.3f}"
    ax.set_title(f"best: {txt}\nloss {result.best_loss:.3f}{val}", fontsize=10)
    ax.legend(fontsize=8)
    a, b = result.best["scale"], result.best["offset"]
    for k, (kind, i, j) in enumerate(panels):
        ax = fig.add_subplot(nrow, ncol, ncol + k + 1)
        sim = (result.best if kind == "fit" else result.validation)["sim_off"][j]
        ax.plot(meas.bias, meas.response[i], "o", ms=4, color="k", label="measured")
        ax.plot(meas.bias, a * sim + b, "-", color="C0" if kind == "fit" else "C1",
                label="simulated")
        ax.set_title(f"loop {i + 1} ({kind})", fontsize=9)
        ax.set_xlabel("tip bias (V)")
        if k % ncol == 0:
            ax.set_ylabel("off-field response")
        if k == 0:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
