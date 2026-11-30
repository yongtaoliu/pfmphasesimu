"""Simulation of switching-spectroscopy PFM (SS-PFM) hysteresis loops.

A biased tip is represented by a potential profile on the top surface of the
film (bottom electrode grounded, the rest of the surface at zero potential,
i.e. perfectly screened). For every bias of a triangular pulse sequence the
model is advanced with the bias on, then with the bias off, and the local
piezoresponse is read out after each phase (on-field and off-field loops).

Many tip positions are simulated at once as a batch: each position gets its
own copy of the film (or its own window cut from a larger domain map), and
all copies are advanced together. This is what makes a GPU worthwhile.

Sign convention: a positive tip bias gives a field pointing from the tip to
the bottom electrode, which favours polarization DOWN (negative P3).

Piezoresponse proxy
-------------------
The readout is a weighted average of P3 under the tip, normalized so that a
uniform domain with P3 = +P0 gives +1. The lateral weight is a Gaussian of
the tip radius; the depth weight follows the decay of the tip field into the
film. This is a proxy for the measured piezoresponse (which is proportional
to P3 for a fixed permittivity), not a computed surface displacement.
"""
from dataclasses import dataclass, field

import numpy as np

from .backend import to_numpy
from .film import FilmModel


# ----------------------------------------------------------------------------
# Tip
# ----------------------------------------------------------------------------
def _r2_px(model, centers_px):
    """Squared periodic distance (pixels^2) to each tip, shape (B, ny, nx)."""
    c = np.atleast_2d(np.asarray(centers_px, dtype=float))
    x = np.arange(model.nx)[None, None, :]
    y = np.arange(model.ny)[None, :, None]
    dx = (x - c[:, 0, None, None] + model.nx / 2) % model.nx - model.nx / 2
    dy = (y - c[:, 1, None, None] + model.ny / 2) % model.ny - model.ny / 2
    return dx**2 + dy**2


def tip_profile(model, centers_px, radius_nm, profile="lorentz"):
    """Surface potential per unit tip bias, shape (B, ny, nx), numpy array.

    centers_px : (B, 2) array of tip positions (x, y) in grid points.
    profile    : 'lorentz'  f = g^2 / (r^2 + g^2), g = radius (half width at
                             half maximum), the form commonly used in
                             phase-field studies of tip-induced switching;
                 'gaussian' f = exp(-r^2 / 2 g^2);
                 'disk'     f = 1 for r <= g, else 0;
                 'uniform'  f = 1 everywhere (a top electrode).
    """
    r2 = _r2_px(model, centers_px) * model.dx_nm**2
    g2 = float(radius_nm)**2
    if profile == "lorentz":
        return g2 / (r2 + g2)
    if profile == "gaussian":
        return np.exp(-r2 / (2 * g2))
    if profile == "disk":
        return (r2 <= g2).astype(float)
    if profile == "uniform":
        return np.ones_like(r2)
    raise ValueError(f"unknown tip profile '{profile}'")


def readout_weights(model, centers_px, radius_nm, profile="lorentz"):
    """Weights (B, nz, ny, nx) for the piezoresponse proxy; each sums to 1."""
    xp = model.xp
    c = np.atleast_2d(np.asarray(centers_px, dtype=float))
    B = len(c)
    if profile == "uniform":
        w = np.ones((B,) + model.shape)
    else:
        wxy = np.exp(-_r2_px(model, c) * model.dx_nm**2 / (2 * float(radius_nm)**2))
        # depth weight: |E3| under the tip for unit bias and no polarization
        f = xp.asarray(tip_profile(model, c, radius_nm, profile))
        zeroP = xp.zeros((3, B) + model.shape)
        E3 = to_numpy(model.electric_field(model.fft(zeroP), model.fft(f))[2])
        ix = np.round(c[:, 0]).astype(int) % model.nx
        iy = np.round(c[:, 1]).astype(int) % model.ny
        wz = np.abs(E3[np.arange(B), :, iy, ix])                  # (B, nz)
        w = wxy[:, None, :, :] * wz[:, :, None, None]
    w = w / w.sum(axis=(1, 2, 3), keepdims=True)
    return xp.asarray(w)


# ----------------------------------------------------------------------------
# Bias waveform and loop analysis
# ----------------------------------------------------------------------------
def bias_waveform(v_max, n_quarter=8):
    """Triangular sequence 0 -> +Vmax -> -Vmax -> +Vmax.

    Returns the bias values (length 5 * n_quarter) and the index at which the
    final closed cycle (+Vmax -> -Vmax -> +Vmax) starts.
    """
    n = int(n_quarter)
    up = np.linspace(0, v_max, n + 1)[1:]
    down = np.linspace(v_max, -v_max, 2 * n + 1)[1:]
    back = np.linspace(-v_max, v_max, 2 * n + 1)[1:]
    return np.concatenate([up, down, back]), n - 1


def last_cycle_start(bias, tol=1e-9):
    """Index where the last closed cycle of a bias sequence starts.

    A closed cycle ends at the last point and starts at the latest earlier
    point with the same bias reached while moving in the same direction.
    Returns 0 if the sequence contains no closed cycle.
    """
    bias = np.asarray(bias, float)
    n = len(bias)
    if n < 4:
        return 0
    d_end = np.sign(bias[-1] - bias[-2])
    scale = max(np.ptp(bias), 1e-30)
    for j in range(n - 3, 0, -1):
        if abs(bias[j] - bias[-1]) <= tol * scale + 1e-12 and np.sign(bias[j] - bias[j - 1]) == d_end:
            return j
    return 0


def analyze_loop(bias, pr, min_amplitude=0.2):
    """Loop parameters from one closed bias cycle.

    Returns a dict with
        switched   True if the response swings by more than min_amplitude
        v_c_neg    coercive bias on the descending-bias branch
        v_c_pos    coercive bias on the ascending-bias branch
        imprint    (v_c_pos + v_c_neg) / 2
        width      v_c_pos - v_c_neg
        pr_max, pr_min   extreme responses
        area       loop area (work of switching), bias units
    Coercive biases are where the response first crosses the midpoint between
    its extremes on each branch; they are NaN if the loop does not switch.
    """
    bias, pr = np.asarray(bias, float), np.asarray(pr, float)
    out = dict(pr_max=float(pr.max()), pr_min=float(pr.min()),
               area=float(abs(np.sum(0.5 * (pr[1:] + pr[:-1]) * np.diff(bias)))))
    out["switched"] = bool(out["pr_max"] - out["pr_min"] >= min_amplitude)
    s = pr - 0.5 * (out["pr_max"] + out["pr_min"])
    db = np.diff(bias)
    cross = np.sign(s[:-1]) != np.sign(s[1:])

    def crossing(direction):
        idx = np.where(cross & (np.sign(db) == direction))[0]
        if len(idx) == 0:
            return float("nan")
        j = idx[0]
        return float(bias[j] - s[j] * db[j] / (s[j + 1] - s[j]))

    if out["switched"]:
        out["v_c_neg"], out["v_c_pos"] = crossing(-1), crossing(+1)
    else:
        out["v_c_neg"] = out["v_c_pos"] = float("nan")
    out["imprint"] = 0.5 * (out["v_c_pos"] + out["v_c_neg"])
    out["width"] = out["v_c_pos"] - out["v_c_neg"]
    return out


# ----------------------------------------------------------------------------
# Loop simulation
# ----------------------------------------------------------------------------
@dataclass
class SSPFMResult:
    bias: np.ndarray                 # (n_bias,) volts
    pr_on: np.ndarray                # (B, n_bias) response with the bias on
    pr_off: np.ndarray               # (B, n_bias) response after the bias is removed
    pr_initial: np.ndarray           # (B,) response of the relaxed start state
    cycle_start: int                 # index where the closed cycle starts
    centers_px: np.ndarray           # (B, 2) tip positions in the simulated box
    loops: list = field(default_factory=list)      # analyze_loop() of pr_off
    p3_initial: np.ndarray = None    # (B, ny, nx) top-layer P3 before the loop
    p3_final: np.ndarray = None      # (B, ny, nx) top-layer P3 after the loop
    info: dict = field(default_factory=dict)

    def cycle(self, which="off"):
        """Bias and response of the closed cycle: (bias, pr[B, n])."""
        pr = self.pr_off if which == "off" else self.pr_on
        return self.bias[self.cycle_start:], pr[:, self.cycle_start:]


def simulate_sspfm(model: FilmModel, P_init, centers_px, v_max=None, n_quarter=8,
                   n_on=150, n_off=150, n_relax=300, radius_nm=30.0,
                   profile="lorentz", progress=None, bias=None):
    """Simulate SS-PFM loops at one or more tip positions.

    Parameters
    ----------
    model : FilmModel
    P_init : array (3, nz, ny, nx) shared by all tips, or (3, B, nz, ny, nx)
        with one start state per tip. Reduced units (P / P0).
    centers_px : (B, 2) tip positions (x, y) in grid points of the model box.
    v_max : peak tip bias in volts, for the built-in triangular sequence
        0 -> +Vmax -> -Vmax -> +Vmax.
    n_quarter : bias points per quarter cycle (5 * n_quarter pulses in total).
    bias : optional array of pulse biases in volts, in the order applied. If
        given it replaces the built-in sequence (v_max and n_quarter are
        ignored), so a measured SS-PFM waveform can be reproduced exactly.
    n_on, n_off : time steps with the bias on and off for each pulse.
    n_relax : zero-bias time steps before the first pulse.
    radius_nm : tip radius (see `tip_profile`).
    profile : tip profile; 'uniform' gives a macroscopic top-electrode loop.
    progress : optional callable(i, n) called after each pulse.
    """
    xp = model.xp
    centers = np.atleast_2d(np.asarray(centers_px, dtype=float))
    B = len(centers)
    P = xp.asarray(P_init, dtype=float)
    if P.ndim == 4:
        P = xp.stack([P] * B, axis=1)
    if P.shape != (3, B) + model.shape:
        raise ValueError(f"P_init has shape {P.shape}, expected {(3, B) + model.shape} "
                         f"or {(3,) + model.shape}")
    f = xp.asarray(tip_profile(model, centers, radius_nm, profile))
    fk = model.fft(f)
    w = readout_weights(model, centers, radius_nm, profile)

    def readout(P):
        return to_numpy((w * P[2]).sum(axis=(-3, -2, -1)))

    Pk = model.fft(P)
    for _ in range(int(n_relax)):
        P, Pk = model.step(P, Pk)
    pr0 = readout(P)
    p3_initial = to_numpy(P[2][:, -1])
    if bias is not None:
        bias = np.asarray(bias, dtype=float)
        start = last_cycle_start(bias)
    elif v_max is not None:
        bias, start = bias_waveform(v_max, n_quarter)
    else:
        raise ValueError("give either v_max or a bias sequence")
    pr_on, pr_off = [], []
    for i, v in enumerate(bias):
        phik = model.volts_to_reduced(v) * fk
        for _ in range(int(n_on)):
            P, Pk = model.step(P, Pk, phik)
        pr_on.append(readout(P))
        for _ in range(int(n_off)):
            P, Pk = model.step(P, Pk)
        pr_off.append(readout(P))
        if progress:
            progress(i + 1, len(bias))
    pr_on, pr_off = np.array(pr_on).T, np.array(pr_off).T
    res = SSPFMResult(bias=bias, pr_on=pr_on, pr_off=pr_off, pr_initial=pr0,
                      cycle_start=start, centers_px=centers,
                      p3_initial=p3_initial, p3_final=to_numpy(P[2][:, -1]))
    cb, cp = res.cycle("off")
    res.loops = [analyze_loop(cb, p) for p in cp]
    res.info = dict(v_max=float(np.abs(bias).max()), n_quarter=int(n_quarter), n_on=int(n_on),
                    n_off=int(n_off), n_relax=int(n_relax), radius_nm=float(radius_nm),
                    profile=profile, dt=model.dt, shape=model.shape,
                    dx_nm=model.dx_nm, thickness_nm=model.thickness_nm,
                    misfit_strain=model.misfit_strain, volt_unit=model.volt_unit,
                    elastic=model.elastic, backend=model.backend, noise=model.noise,
                    dx_reduced=model.dx, eps_b=model.material.eps_b,
                    screening_length_nm=model.screening_length_nm)
    return res


# ----------------------------------------------------------------------------
# From a converted PFM image
# ----------------------------------------------------------------------------
def load_domains(path):
    """Load the .npz written by `pfmphase convert`."""
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in ("P1", "P2", "P3")}
    out["labels"] = d["labels"] if "labels" in d else None
    for k in ("amplitude", "phase_deg"):       # input PFM images, if stored
        if k in d:
            out[k] = d[k]
    dx = d["dx_nm"] if "dx_nm" in d else np.array([np.nan, np.nan])
    out["dx_nm"] = None if np.isnan(dx).any() else float(np.mean(dx))
    return out


def crop_windows(maps, points_px, window):
    """Cut a window around each point from 2-D maps.

    maps : array (C, ny, nx); points_px : (B, 2) as (x, y); window : (wy, wx).
    Outside the image the nearest edge value is repeated. Returns the windows
    (C, B, wy, wx) and the tip position inside each window, (B, 2).
    """
    wy, wx = window
    hy, hx = wy // 2, wx // 2
    padded = np.pad(maps, ((0, 0), (hy, wy - hy), (hx, wx - hx)), mode="edge")
    pts = np.atleast_2d(np.asarray(points_px, dtype=float))
    out = np.empty((maps.shape[0], len(pts), wy, wx))
    centers = np.empty((len(pts), 2))
    for b, (x, y) in enumerate(pts):
        ix, iy = int(np.floor(x)), int(np.floor(y))
        out[:, b] = padded[:, iy:iy + wy, ix:ix + wx]
        centers[b] = (hx + (x - ix), hy + (y - iy))
    return out, centers


def _result_only(*args, **kwargs):
    """`sspfm_on_domains` without the model, which cannot be sent between processes."""
    return sspfm_on_domains(*args, **kwargs)[0]


def sspfm_on_domains(domains, points_px, thickness_nm, v_max=None, nz=12,
                     window=None, dx_nm=None, misfit_strain=0.0,
                     radius_nm=30.0, profile="lorentz", n_quarter=8, n_on=150,
                     n_off=150, n_relax=300, dx_reduced=0.5, elastic=True,
                     a_domains="dead", backend="numpy", batch_size=None,
                     material=None, progress=None, bias=None, noise=0.0,
                     screening_length_nm=0.0, seed=0, dt=None, workers=1):
    """SS-PFM loops at points of a converted PFM domain map.

    domains : dict from `load_domains` (or a path), maps in units of Ps.
    points_px : (B, 2) tip positions (x, y) in grid points of the domain map.
    window : (wy, wx) size of the box simulated around each tip. None uses
        the whole map for every tip (periodic at the image edges).
    a_domains : how regions labelled as a-domain or unknown are treated.
        'dead'   (default) held at P = 0: regions with no out-of-plane
                 response that do not switch and that block wall motion;
        'frozen' held at the in-plane polarization given by the converter;
        'free'   evolve like the rest of the film. In this model an isolated
                 a-domain is not stable and turns into a c-domain during the
                 initial relaxation.
    batch_size : number of tips advanced together (default: all).
    bias : optional pulse sequence in volts replacing v_max / n_quarter.
    noise, screening_length_nm, seed, dt : passed to `FilmModel`.
    workers : number of processes the tips are divided over (default 1). The
        loops do not depend on it, except with noise > 0, where every process
        draws its own noise. `progress` is not called with several processes.
    Other parameters as in `FilmModel` and `simulate_sspfm`.
    Returns (SSPFMResult, FilmModel).
    """
    if isinstance(domains, str):
        domains = load_domains(domains)
    if a_domains not in ("dead", "frozen", "free"):
        raise ValueError("a_domains must be 'dead', 'frozen' or 'free'")
    dx_nm = dx_nm or domains.get("dx_nm")
    if not dx_nm:
        raise ValueError("grid spacing unknown: pass dx_nm (the domain file was "
                         "written without --scan-size-nm)")
    lab = domains.get("labels")
    amask = (lab >= 2).astype(float) if lab is not None else np.zeros_like(domains["P3"])
    maps = np.stack([domains["P1"], domains["P2"], domains["P3"], amask])
    pts = np.atleast_2d(np.asarray(points_px, dtype=float))
    if window is None:
        ny, nx = maps.shape[1:]
        wins = np.broadcast_to(maps[:, None], (4, len(pts), ny, nx))
        centers = pts
    else:
        wins, centers = crop_windows(maps, pts, window)
        ny, nx = window
    model = FilmModel((nz, ny, nx), dx_nm=dx_nm, thickness_nm=thickness_nm,
                      material=material, misfit_strain=misfit_strain,
                      dx_reduced=dx_reduced, elastic=elastic, backend=backend,
                      noise=noise, seed=seed, screening_length_nm=screening_length_nm, dt=dt)
    bs = batch_size or len(pts)
    n_proc = min(int(workers), len(pts))
    if n_proc > 1:                                     # the tips divided over processes
        from concurrent.futures import ProcessPoolExecutor
        kw = dict(thickness_nm=thickness_nm, v_max=v_max, nz=nz, window=window, dx_nm=dx_nm,
                  misfit_strain=misfit_strain, radius_nm=radius_nm, profile=profile,
                  n_quarter=n_quarter, n_on=n_on, n_off=n_off, n_relax=n_relax,
                  dx_reduced=dx_reduced, elastic=elastic, a_domains=a_domains, backend=backend,
                  batch_size=batch_size, material=material, bias=bias, noise=noise,
                  screening_length_nm=screening_length_nm, dt=dt)
        with ProcessPoolExecutor(n_proc) as pool:
            jobs = [pool.submit(_result_only, domains, pts[i], seed=seed + j, **kw)
                    for j, i in enumerate(np.array_split(np.arange(len(pts)), n_proc))]
            parts = [job.result() for job in jobs]
    else:
        parts = []
        for s in range(0, len(pts), bs):
            sl = slice(s, s + bs)
            mask = wins[3, sl] > 0.5
            hold = a_domains != "free" and mask.any()
            keep = 0.0 if (a_domains == "dead" and hold) else 1.0
            w = [np.where(mask, keep * wins[c, sl], wins[c, sl]) for c in range(3)]
            P0 = model.state_from_maps(*w)
            if hold:
                model.set_frozen(mask[:, None, :, :], P0)
            else:
                model.set_frozen(None)
            parts.append(simulate_sspfm(model, P0, centers[sl], v_max, n_quarter, n_on,
                                        n_off, n_relax, radius_nm, profile, progress,
                                        bias=bias))
    model.set_frozen(None)
    res = parts[0]
    if len(parts) > 1:
        for name in ("pr_on", "pr_off", "pr_initial", "centers_px", "p3_initial", "p3_final"):
            setattr(res, name, np.concatenate([getattr(p, name) for p in parts]))
        res.loops = [l for p in parts for l in p.loops]
    res.info["points_px"] = pts.tolist()
    res.info["window"] = list(window) if window is not None else None
    res.info["a_domains"] = a_domains
    return res, model


def save_result(path, res: SSPFMResult):
    """Save an SSPFMResult as .npz (loop parameters as arrays)."""
    import json
    keys = ("switched", "v_c_neg", "v_c_pos", "imprint", "width", "pr_max", "pr_min", "area")
    loops = {f"loop_{k}": np.array([l[k] for l in res.loops], dtype=float) for k in keys}
    np.savez_compressed(path, bias=res.bias, pr_on=res.pr_on, pr_off=res.pr_off,
                        pr_initial=res.pr_initial, cycle_start=res.cycle_start,
                        centers_px=res.centers_px, p3_initial=res.p3_initial,
                        p3_final=res.p3_final, info=json.dumps(res.info), **loops)


def load_result(path):
    """Load an SSPFMResult saved by `save_result`."""
    import json
    d = np.load(path, allow_pickle=False)
    res = SSPFMResult(bias=d["bias"], pr_on=d["pr_on"], pr_off=d["pr_off"],
                      pr_initial=d["pr_initial"], cycle_start=int(d["cycle_start"]),
                      centers_px=d["centers_px"], p3_initial=d["p3_initial"],
                      p3_final=d["p3_final"], info=json.loads(str(d["info"])))
    cb, cp = res.cycle("off")
    res.loops = [analyze_loop(cb, p) for p in cp]
    return res


def plot_result(path, res: SSPFMResult, domains=None, max_loops=12):
    """Figure: tip positions on the maps and the simulated loops.

    If `domains` holds the input PFM images ("amplitude" and "phase_deg", as
    written by `pfmphase convert`), they are shown next to the polarization
    map, with the tip positions marked on all three.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    pts = np.array(res.info.get("points_px", res.centers_px))
    n = min(len(pts), max_loops)
    cols = plt.cm.tab10(np.arange(n) % 10)
    have_pfm = (domains is not None and domains.get("amplitude") is not None
                and domains.get("phase_deg") is not None)
    if have_pfm:
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95])
        ax_amp, ax_pha, ax_map = (fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
                                  fig.add_subplot(gs[0, 4:6]))
        ax_off, ax_on = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])
    else:
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8),
                               gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
        ax_map, ax_off, ax_on = ax
        ax_amp = ax_pha = None

    def mark(a):
        for i in range(n):
            a.plot(*pts[i], "o", color=cols[i], mec="k", ms=9)
            a.annotate(str(i + 1), pts[i], textcoords="offset points", xytext=(6, 6),
                       fontsize=10, weight="bold",
                       bbox=dict(boxstyle="round,pad=0.1", fc="w", ec="none", alpha=0.7))
        a.set_xlabel("x (grid points)"); a.set_ylabel("y (grid points)")

    if domains is not None:
        ny, nx = domains["P3"].shape
        ext = [-0.5, nx - 0.5, -0.5, ny - 0.5]      # same axes for every map
        im = ax_map.imshow(domains["P3"], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                           extent=ext)
        lab = domains.get("labels")
        if lab is not None and (lab >= 2).any():
            ax_map.contour(lab >= 2, levels=[0.5], colors="k", linewidths=1.8)
        ax_map.set_title("reconstructed P3 (red up, blue down)\n"
                         "white with black outline: a-domains")
        if have_pfm:
            fig.colorbar(im, ax=ax_map, shrink=0.8, label="P3 / Ps")
            im = ax_amp.imshow(domains["amplitude"], origin="lower", cmap="viridis", extent=ext)
            fig.colorbar(im, ax=ax_amp, shrink=0.8, label="amplitude (input units)")
            ax_amp.set_title("PFM amplitude (input)")
            im = ax_pha.imshow(domains["phase_deg"], origin="lower", cmap="twilight",
                               vmin=0, vmax=360, extent=ext)
            fig.colorbar(im, ax=ax_pha, shrink=0.8, label="phase (deg)")
            ax_pha.set_title("PFM phase (input)")
            mark(ax_amp)
            mark(ax_pha)
    else:
        ax_map.imshow(res.p3_initial[0], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
        ax_map.set_title("start state: P3 at the surface")
    mark(ax_map)
    for a, which, title in ((ax_off, "off", "simulated off-field loops (after each pulse)"),
                            (ax_on, "on", "simulated on-field loops (bias applied)")):
        b, p = res.cycle(which)
        for i in range(n):
            a.plot(b, p[i], "-o", ms=3, color=cols[i], label=f"point {i + 1}")
        a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5)
        a.set_xlabel("tip bias (V)"); a.set_ylabel("piezoresponse proxy  ⟨P3⟩/P0")
        a.set_title(title)
    ax_off.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
