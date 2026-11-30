"""Generate synthetic datasets: PFM amplitude and phase maps, the polarization
map reconstructed from them, and a simulated SS-PFM loop at every point of a
regular loop grid.

As in an experiment, the loops are taken on a grid that is coarser than the
image: the image and the simulation map have `grid * upsample` pixels per
side, and one loop is simulated at the centre of every `upsample x upsample`
block. All maps are also stored averaged onto the loop grid, so that every
loop has its own amplitude, phase and P3 pixel.

One dataset is one `.npz` file (G = grid, N = grid * upsample, n = pulses):

    amplitude, phase_deg        (N, N)  synthetic vertical-PFM images
    P3_map                      (N, N)  out-of-plane polarization reconstructed
                                        from the images, in units of Ps
    labels                      (N, N)  0 c-down, 1 c-up, 2/3 a-domain, 4 unknown
    labels_true                 (N, N)  the domain structure the images were made from
    amplitude_grid, phase_deg_grid, P3, P3_true   (G, G)
                                        the same, averaged onto the loop grid
    points_px                   (G, G, 2)  tip position (x, y) of each loop, in
                                        pixels of the (N, N) maps
    bias                        (n,)    pulse biases in volts, in the order
                                        applied: 0 -> +Vmax -> -Vmax -> +Vmax
    cycle_start                 index where the closed cycle starts
    loops_off, loops_on         (G, G, n)  piezoresponse proxy <P3>/P0 after each
                                        pulse and during it, for the tip at
                                        loop-grid point [y, x]
    vc_pos, vc_neg, imprint, width, area, pr_max, pr_min, switched  (G, G)
                                        loop parameters of the closed cycle of
                                        the off-field loops
    done                        (G, G)  True where the loop has been simulated
    eps_b, dx_reduced, screening_length_nm  (G, G)
                                        only with `jitter`: the model parameters
                                        used for each loop
    meta                        JSON string with every setting

Each loop is simulated in a window cut from the map around the tip. The
window must be large compared with the tip radius (about 16 radii at the
default bias): in a small window the far field of the tip sweeps every wall
out of the window during the first pulses, and all later loops look alike.
The loops are simulated in batches and the file is rewritten after each
batch, so an interrupted run continues where it stopped when the same command
is repeated.

By default every loop of a dataset is simulated with the same model
parameters. With `jitter`, the background permittivity, the reduced grid
spacing and the screening length get a small random deviation at each loop:
the dataset keeps one nominal value of each, and every loop is simulated with
its own slightly different values, which are stored with it.

`loops_from_images` does the same for your own amplitude and phase images.

All of it is model output. The images are synthetic and the loops carry the
limitations listed in the README (bias values not quantitative, numerical
wall pinning, a-domains held fixed, no defects).
"""
import dataclasses
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import sspfm
from .convert import convert
from .film import stable_dt
from .materials import pbtio3
from .synthetic import make

#: model parameters that can vary from loop to loop
JITTER_KEYS = ("eps_b", "dx_reduced", "screening_length_nm")


def _block_mean(a, f):
    h, w = a.shape[0] // f, a.shape[1] // f
    return a[:h * f, :w * f].reshape(h, f, w, f).mean(axis=(1, 3))


def per_loop_parameters(shape, nominal, jitter, seed=0):
    """Model parameters of every loop: the nominal value plus Gaussian noise.

    shape   : shape of the loop grid, (gy, gx).
    nominal : dict with the nominal eps_b, dx_reduced and screening_length_nm.
    jitter  : dict with the standard deviation of the noise for any of these,
              in the units of the parameter (missing or 0 = no noise).
    seed    : seed of the noise.

    Deviations beyond three standard deviations are drawn again, so a value is
    never further than that from the nominal one. The screening length cannot
    be negative: it is reflected at zero, so around a nominal value of 0 it is
    the absolute value of the noise. Returns a dict of three arrays of `shape`.
    """
    unknown = set(jitter) - set(JITTER_KEYS)
    if unknown:
        raise ValueError(f"jitter is available for {', '.join(JITTER_KEYS)}; "
                         f"not for {', '.join(sorted(unknown))}")
    rng = np.random.default_rng([int(seed), 20261130])
    out = {}
    for k in JITTER_KEYS:                  # all three are drawn, so the noise of one
        z = rng.standard_normal(shape)     # does not depend on which others are set
        bad = np.abs(z) > 3
        while bad.any():
            z[bad] = rng.standard_normal(int(bad.sum()))
            bad = np.abs(z) > 3
        sd = float(jitter.get(k, 0.0))
        if sd < 0:
            raise ValueError(f"jitter of {k} must not be negative")
        v = float(nominal[k]) + sd * z
        if k == "screening_length_nm":
            v = np.abs(v)
        elif float(nominal[k]) - 3 * sd <= 0:
            raise ValueError(f"jitter of {k} is too large for its nominal value {nominal[k]}")
        out[k] = v
    # all loops share the time step of the nominal parameters, so that a pulse
    # has the same length for every loop; it must stay stable at the lowest eps_b
    kap = lambda e: pbtio3(eps_b=e).kappa + 22.0
    lowest = float(nominal["eps_b"]) - 3 * float(jitter.get("eps_b", 0.0))
    if kap(lowest) > 1.25 * kap(nominal["eps_b"]):
        raise ValueError("jitter of eps_b is too large for the time step of the nominal eps_b "
                         "(keep three standard deviations below about 20 % of eps_b)")
    return out


def _jitter_setup(jitter, jitter_seed, seed, shape, nominal, settings, data, sim):
    """Put the jitter into the settings, the data and the simulation arguments."""
    for k in ("jitter", "jitter_seed"):
        settings.pop(k, None)              # files without jitter keep their old settings
    if not jitter or not any(float(v) for v in jitter.values()):
        return None
    jitter_seed = int(seed if jitter_seed is None else jitter_seed)
    per_loop = per_loop_parameters(shape, nominal, jitter, jitter_seed)
    settings["jitter"] = {k: float(jitter.get(k, 0.0)) for k in JITTER_KEYS}
    settings["jitter_seed"] = jitter_seed
    data.update(per_loop)
    sim["dt"] = stable_dt(sim["material"])
    return per_loop


def generate_dataset(path, seed=0, grid=16, upsample=4, scan_size_nm=1000.0,
                     domain_size=0.12, a_width=0.0, image_noise=0.08, blur_px=2.0,
                     thickness_nm=30.0, nz=4, misfit_strain=0.0, window=32, v_max=26.0,
                     n_quarter=4, n_on=60, n_off=60, n_relax=120, radius_nm=30.0,
                     profile="lorentz", dx_reduced=0.5, eps_b=10.0, screening_length_nm=0.0,
                     noise=0.0, a_domains="dead", backend="numpy", batch_size=64,
                     verbose=True, jitter=None, jitter_seed=None, workers=1):
    """Generate one dataset and write it to `path` (.npz). Returns the path.

    Image:   seed, grid (loop grid points per side), upsample (map pixels per
             loop grid point), scan_size_nm, domain_size (c-domain length
             scale as a fraction of the image), a_width (a-domain stripe width
             in pixels of a 256-pixel image; 0 = none), image_noise, blur_px.
    Film:    thickness_nm, nz, misfit_strain.
    Loops:   window (pixels of the box simulated around each tip; 0 = the
             whole map), v_max, n_quarter (bias points per quarter cycle),
             n_on, n_off, n_relax (time steps), radius_nm, profile.
    Model:   dx_reduced, eps_b, screening_length_nm, noise, a_domains.
    Jitter:  jitter (dict with the standard deviation of a per-loop Gaussian
             noise on eps_b, dx_reduced and screening_length_nm, in the units
             of each, e.g. dict(eps_b=0.2, dx_reduced=0.01); see
             `per_loop_parameters`), jitter_seed (default: seed). The values
             used for each loop are stored as arrays of the same names.
    Run:     backend ('numpy' or 'cupy'), batch_size (tips per batch),
             workers (processes that simulate batches at the same time).
    """
    settings = {k: v for k, v in locals().items() if k not in ("path", "verbose", "batch_size",
                                                               "backend", "workers")}
    G, up = int(grid), int(upsample)
    N = G * up
    amp, pha, truth = make(n=N, seed=seed, blur_px=blur_px, noise=image_noise,
                           a_width=a_width, domain_size=domain_size)
    conv = convert(amp, pha, up_phase_deg=180.0, scan_size_nm=(scan_size_nm, scan_size_nm))
    dx_nm = scan_size_nm / N
    domains = dict(P1=conv["P1"], P2=conv["P2"], P3=conv["P3"], labels=conv["labels"],
                   dx_nm=dx_nm)
    zg = _block_mean(amp * np.exp(1j * np.deg2rad(pha)), up)
    t = np.select([truth == 1, truth == 0], [1.0, -1.0], 0.0)
    bias, start = sspfm.bias_waveform(v_max, n_quarter)
    centre = (np.arange(G) + 0.5) * up - 0.5
    pts = np.stack(np.meshgrid(centre, centre, indexing="xy"), axis=-1)     # [y, x] -> (x, y)
    data = dict(
        amplitude=amp, phase_deg=pha % 360.0, P3_map=conv["P3"], labels=conv["labels"],
        labels_true=truth,
        amplitude_grid=np.abs(zg), phase_deg_grid=np.rad2deg(np.angle(zg)) % 360.0,
        P3=_block_mean(conv["P3"], up), P3_true=_block_mean(t, up),
        points_px=pts, bias=bias, cycle_start=np.array(start),
        loops_off=np.full((G, G, len(bias)), np.nan), loops_on=np.full((G, G, len(bias)), np.nan),
        done=np.zeros((G, G), bool))
    for k in ("vc_pos", "vc_neg", "imprint", "width", "area", "pr_max", "pr_min"):
        data[k] = np.full((G, G), np.nan)
    data["switched"] = np.zeros((G, G), bool)
    meta = dict(settings=settings, dx_nm=dx_nm, loop_spacing_nm=dx_nm * up,
                map_shape=[N, N], package="pfmphase", description=__doc__.split("\n\n")[0])
    sim = dict(thickness_nm=thickness_nm, nz=nz, window=(int(window), int(window)) if window else None,
               misfit_strain=misfit_strain, radius_nm=radius_nm, profile=profile, n_on=n_on,
               n_off=n_off, n_relax=n_relax, dx_reduced=dx_reduced, a_domains=a_domains,
               material=pbtio3(eps_b=eps_b), noise=noise,
               screening_length_nm=screening_length_nm, seed=seed)
    per_loop = _jitter_setup(jitter, jitter_seed, seed, (G, G),
                             dict(eps_b=eps_b, dx_reduced=dx_reduced,
                                  screening_length_nm=screening_length_nm), settings, data, sim)
    return _simulate_loops(path, data, meta, domains, pts, bias, sim, batch_size, backend, verbose,
                           per_loop, workers)


def _run_chunk(domains, pts, bias, sim, per_loop, backend):
    """Loops at the tip positions `pts` (B, 2): off-field and on-field
    responses (B, n) and the loop parameters.

    Without `per_loop` all tips run as one batch. With it (a dict of (B,)
    arrays of model parameters) every tip gets a model of its own.
    """
    if per_loop is None:
        res, _ = sspfm.sspfm_on_domains(domains, pts, bias=bias, backend=backend, **sim)
        return res.pr_off, res.pr_on, res.loops
    off, on, loops = [], [], []
    for i in range(len(pts)):
        kw = dict(sim, dx_reduced=float(per_loop["dx_reduced"][i]),
                  screening_length_nm=float(per_loop["screening_length_nm"][i]),
                  material=dataclasses.replace(sim["material"], eps_b=float(per_loop["eps_b"][i])))
        res, _ = sspfm.sspfm_on_domains(domains, pts[i:i + 1], bias=bias, backend=backend, **kw)
        off.append(res.pr_off[0]); on.append(res.pr_on[0]); loops.append(res.loops[0])
    return np.array(off), np.array(on), loops


def _simulate_loops(path, data, meta, domains, pts, bias, sim, batch_size, backend, verbose,
                    per_loop=None, workers=1):
    """Simulate the loops of a loop grid in batches, saving after each batch
    and continuing from an existing file with the same settings."""
    gy, gx = data["done"].shape
    settings = meta["settings"]
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as f:
            old = {k: f[k] for k in f.files}
        if "meta" in old and json.loads(str(old["meta"])).get("settings") == json.loads(
                json.dumps(settings)):
            for k in data:
                if k in old and old[k].shape == data[k].shape:
                    data[k] = old[k].copy()
            if verbose:
                print(f"continuing {path}: {int(data['done'].sum())}/{gy * gx} loops done")
        elif verbose:
            print(f"{path} exists with different settings: starting again")

    def save():
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **data)
        os.replace(tmp, path)

    if per_loop is not None:                          # the values stored in the file
        per_loop = {k: data[k] for k in per_loop}
    todo = np.argwhere(~data["done"])                 # (row, col) = (y, x)
    chunks = [todo[s:s + int(batch_size)] for s in range(0, len(todo), int(batch_size))]
    t0 = time.time()

    def args(chunk):
        iy, ix = chunk[:, 0], chunk[:, 1]
        own = None if per_loop is None else {k: v[iy, ix] for k, v in per_loop.items()}
        return domains, pts[iy, ix], bias, sim, own, backend

    def store(chunk, result):
        iy, ix = chunk[:, 0], chunk[:, 1]
        data["loops_off"][iy, ix], data["loops_on"][iy, ix], loops = result
        for k, key in (("vc_pos", "v_c_pos"), ("vc_neg", "v_c_neg"), ("imprint", "imprint"),
                       ("width", "width"), ("area", "area"), ("pr_max", "pr_max"),
                       ("pr_min", "pr_min"), ("switched", "switched")):
            data[k][iy, ix] = [l[key] for l in loops]
        data["done"][iy, ix] = True
        save()
        if verbose:
            print(f"  {int(data['done'].sum())}/{gy * gx} loops  ({time.time() - t0:.0f} s)",
                  flush=True)

    n_proc = min(int(workers), len(chunks))
    if n_proc > 1:
        with ProcessPoolExecutor(n_proc) as pool:
            jobs = {pool.submit(_run_chunk, *args(c)): c for c in chunks}
            for job in as_completed(jobs):
                store(jobs[job], job.result())
    else:
        for c in chunks:
            store(c, _run_chunk(*args(c)))
    if not len(todo) and not os.path.exists(path):    # a complete file is left as it is
        save()
    return path


def loops_from_images(path, amplitude, phase, scan_size_nm, up_phase_deg=180.0, grid=8,
                      map_grid=None, crystal_angle_deg=0.0, find_a=True,
                      thickness_nm=30.0, nz=4, misfit_strain=0.0, window=None, v_max=26.0,
                      n_quarter=4, n_on=60, n_off=60, n_relax=None, radius_nm=30.0,
                      profile="lorentz", bias=None, dx_reduced=0.5, eps_b=10.0,
                      screening_length_nm=0.0, noise=0.0, a_domains="dead", seed=0,
                      backend="numpy", batch_size=64, verbose=True, jitter=None,
                      jitter_seed=None, workers=1):
    """Simulate SS-PFM loops on a regular grid of tip positions over a PFM scan.

    The amplitude and phase images are converted into a domain map, and one
    loop is simulated at each point of a loop grid spread evenly over the
    image. The result is written to `path` in the same layout as the
    synthetic datasets (see the module documentation), without the "true"
    arrays; `plot_dataset` works on it. Returns the path.

    Images:  amplitude, phase (2-D arrays of the same shape), scan_size_nm
             (width of the image), up_phase_deg (phase of polarization-up
             domains), map_grid (resample the map to this many points along
             the longer side; None keeps the image resolution),
             crystal_angle_deg, find_a (look for a-domains).
    Loops:   grid (loop-grid points along x; the number along y follows from
             the image shape; or a pair (ny, nx)), window (pixels of the box
             simulated around each tip; None = 16 tip radii), v_max and
             n_quarter or an explicit `bias` sequence in volts, n_on, n_off,
             n_relax (time steps; default 2 * n_on), radius_nm, profile.
    Film:    thickness_nm, nz, misfit_strain.
    Model:   dx_reduced, eps_b, screening_length_nm, noise, a_domains.
    Jitter:  jitter, jitter_seed (default: seed): a small per-loop noise on
             eps_b, dx_reduced and screening_length_nm, as in
             `generate_dataset`.
    Run:     backend, batch_size (tips per batch), workers (processes that
             simulate batches at the same time). The file is rewritten after
             every batch; repeating the call with the same images and
             settings continues an interrupted run.
    """
    import hashlib
    from scipy import ndimage as ndi

    amplitude = np.asarray(amplitude, dtype=float)
    phase = np.asarray(phase, dtype=float)
    if amplitude.ndim != 2 or amplitude.shape != phase.shape:
        raise ValueError("amplitude and phase must be 2-D arrays of the same shape")
    settings = {k: v for k, v in locals().items()
                if k not in ("path", "verbose", "batch_size", "backend", "amplitude", "phase",
                             "bias", "hashlib", "ndi", "workers")}
    settings["bias"] = None if bias is None else [float(b) for b in bias]
    settings["grid"] = list(grid) if isinstance(grid, (tuple, list)) else int(grid)
    settings["image_shape"] = list(amplitude.shape)
    settings["image_md5"] = hashlib.md5(amplitude.tobytes() + phase.tobytes()).hexdigest()

    H, W = amplitude.shape
    scan = (float(scan_size_nm), float(scan_size_nm) * H / W)
    conv = convert(amplitude, phase, up_phase_deg=up_phase_deg, scan_size_nm=scan,
                   grid=map_grid, crystal_angle_deg=crystal_angle_deg, find_a=find_a)
    ny, nx = conv["P3"].shape
    dx_nm = float(np.mean(conv["dx_nm"]))
    domains = dict(P1=conv["P1"], P2=conv["P2"], P3=conv["P3"], labels=conv["labels"],
                   dx_nm=dx_nm)
    if isinstance(grid, (tuple, list)):
        gy, gx = int(grid[0]), int(grid[1])
    else:
        gx = int(grid)
        gy = max(1, int(round(gx * ny / nx)))
    cx = (np.arange(gx) + 0.5) * nx / gx - 0.5
    cy = (np.arange(gy) + 0.5) * ny / gy - 0.5
    pts = np.stack(np.meshgrid(cx, cy, indexing="xy"), axis=-1)             # [y, x] -> (x, y)
    if window is None:                                 # 16 tip radii, an even number of points
        window = max(16, 2 * int(np.ceil(8 * radius_nm / dx_nm)))
    if bias is None:
        bias, start = sspfm.bias_waveform(v_max, n_quarter)
    else:
        bias = np.asarray(bias, dtype=float)
        start = sspfm.last_cycle_start(bias)
    if n_relax is None:
        n_relax = 2 * int(n_on)

    # maps averaged over the area of one loop-grid cell, sampled at the tips
    def at_tips(img):
        cell = (max(1, int(round(img.shape[0] / gy))), max(1, int(round(img.shape[1] / gx))))
        sm = ndi.uniform_filter(img, size=cell, mode="nearest")
        yy = (pts[..., 1] + 0.5) * img.shape[0] / ny - 0.5
        xx = (pts[..., 0] + 0.5) * img.shape[1] / nx - 0.5
        return ndi.map_coordinates(sm, [yy, xx], order=1, mode="nearest")

    pha_rad = conv["pha_rad"]
    z = amplitude * np.exp(1j * pha_rad)
    zg = at_tips(z.real) + 1j * at_tips(z.imag)
    data = dict(
        amplitude=amplitude, phase_deg=np.rad2deg(pha_rad) % 360.0, P3_map=conv["P3"],
        labels=conv["labels"],
        amplitude_grid=np.abs(zg), phase_deg_grid=np.rad2deg(np.angle(zg)) % 360.0,
        P3=at_tips(conv["P3"]), points_px=pts, bias=bias, cycle_start=np.array(start),
        loops_off=np.full((gy, gx, len(bias)), np.nan),
        loops_on=np.full((gy, gx, len(bias)), np.nan), done=np.zeros((gy, gx), bool))
    for k in ("vc_pos", "vc_neg", "imprint", "width", "area", "pr_max", "pr_min"):
        data[k] = np.full((gy, gx), np.nan)
    data["switched"] = np.zeros((gy, gx), bool)
    info = conv["response_info"]
    meta = dict(settings=settings, dx_nm=dx_nm, loop_spacing_nm=[scan[0] / gx, scan[1] / gy],
                map_shape=[ny, nx], window=int(window), package="pfmphase",
                conversion={k: v for k, v in info.items() if not k.startswith("_")},
                area_fractions=conv["area_fractions"],
                description="SS-PFM loops simulated on a loop grid over a PFM scan")
    sim = dict(thickness_nm=thickness_nm, nz=nz, window=(int(window), int(window)),
               misfit_strain=misfit_strain, radius_nm=radius_nm, profile=profile, n_on=n_on,
               n_off=n_off, n_relax=n_relax, dx_reduced=dx_reduced, a_domains=a_domains,
               material=pbtio3(eps_b=eps_b), noise=noise,
               screening_length_nm=screening_length_nm, seed=seed)
    per_loop = _jitter_setup(jitter, jitter_seed, seed, (gy, gx),
                             dict(eps_b=eps_b, dx_reduced=dx_reduced,
                                  screening_length_nm=screening_length_nm), settings, data, sim)
    return _simulate_loops(path, data, meta, domains, pts, bias, sim, batch_size, backend, verbose,
                           per_loop, workers)


def plot_dataset(npz_path, png_path=None):
    """Overview figure of a dataset. Returns the path of the figure."""
    import matplotlib
    import matplotlib.pyplot as plt

    with np.load(npz_path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    png_path = png_path or (npz_path[:-4] if npz_path.endswith(".npz") else npz_path) + ".png"
    gy, gx = d["P3"].shape
    ny, nx = d["P3_map"].shape
    ext = [-0.5, nx - 0.5, -0.5, ny - 0.5]            # all maps in map pixels
    start = int(d["cycle_start"])
    bias = d["bias"][start:]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.6))

    def show(a, img, title, cmap, label, **kw):
        im = a.imshow(img, origin="lower", extent=ext, cmap=cmap, **kw)
        fig.colorbar(im, ax=a, shrink=0.8, label=label)
        a.set_title(title, fontsize=10)
        a.set_xlabel("x (map pixels)"); a.set_ylabel("y (map pixels)")

    show(ax[0, 0], d["amplitude"], "PFM amplitude", "viridis", "input units")
    show(ax[0, 1], d["phase_deg"], "PFM phase", "twilight", "deg", vmin=0, vmax=360)
    sparse = gx * gy <= 1024                          # a dense loop grid would hide the map
    show(ax[0, 2], d["P3_map"], "reconstructed P3\n" + (f"(dots: the {gx}×{gy} loop grid)" if sparse
                                                         else f"({gx}×{gy} loops)"),
         "RdBu_r", "P3 / Ps", vmin=-1, vmax=1)
    if sparse:
        px = d["points_px"].reshape(-1, 2)
        ax[0, 2].plot(px[:, 0], px[:, 1], ".", color="k", ms=2)
    vlim = float(np.abs(d["bias"]).max())
    show(ax[1, 0], d["vc_pos"], "coercive bias Vc+ (ascending branch)", "magma", "V",
         vmin=0, vmax=vlim)
    show(ax[1, 1], d["vc_neg"], "coercive bias Vc− (descending branch)", "magma_r", "V",
         vmin=-vlim, vmax=0)
    show(ax[1, 2], d["imprint"], "imprint (Vc+ + Vc−)/2", "PuOr_r", "V",
         vmin=-vlim / 2, vmax=vlim / 2)
    show(ax[1, 3], d["width"], "loop width Vc+ − Vc−", "viridis", "V", vmin=0, vmax=2 * vlim)
    sw = d["switched"][d["done"]]
    ax[1, 3].set_title(f"loop width Vc+ − Vc−\n(white: no switching; "
                       f"{100 * sw.mean() if len(sw) else 0:.0f}% of loops switch)", fontsize=10)
    # loops: every loop in grey, a few in colour
    a = ax[0, 3]
    lo = d["loops_off"].reshape(-1, len(d["bias"]))[:, start:]
    ok = np.isfinite(lo).all(axis=1)
    for l in lo[ok][::max(1, int(ok.sum()) // 200)]:
        a.plot(bias, l, "-", color="0.75", lw=0.5)
    rng = np.random.default_rng(0)
    pool = np.where(ok & d["switched"].ravel())[0]    # loops that switch, if there are enough
    if len(pool) < 4:
        pool = np.where(ok)[0]
    pick = rng.choice(pool, size=min(4, len(pool)), replace=False) if len(pool) else []
    for j, i in enumerate(pick):
        y, x = divmod(int(i), gx)
        a.plot(bias, lo[i], "-o", ms=3, color=f"C{j}", label=f"loop [y={y}, x={x}]")
        ax[0, 2].plot(*d["points_px"][y, x], "o", color=f"C{j}", mec="k", ms=8)
    a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5)
    a.set_title(f"off-field loops, closed cycle ({int(ok.sum())} of {gy * gx})", fontsize=10)
    a.set_xlabel("tip bias (V)"); a.set_ylabel("piezoresponse proxy ⟨P3⟩/P0")
    if len(pick):
        a.legend(fontsize=7)
    fig.suptitle(os.path.basename(npz_path), y=0.995)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return png_path
