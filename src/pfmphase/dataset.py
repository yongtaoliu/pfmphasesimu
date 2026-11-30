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
    meta                        JSON string with every setting

Each loop is simulated in a window cut from the map around the tip. The
window must be large compared with the tip radius (about 16 radii at the
default bias): in a small window the far field of the tip sweeps every wall
out of the window during the first pulses, and all later loops look alike.
The loops are simulated in batches and the file is rewritten after each
batch, so an interrupted run continues where it stopped when the same command
is repeated.

All of it is model output. The images are synthetic and the loops carry the
limitations listed in the README (bias values not quantitative, numerical
wall pinning, a-domains held fixed, no defects).
"""
import json
import os
import time

import numpy as np

from . import sspfm
from .convert import convert
from .materials import pbtio3
from .synthetic import make


def _block_mean(a, f):
    h, w = a.shape[0] // f, a.shape[1] // f
    return a[:h * f, :w * f].reshape(h, f, w, f).mean(axis=(1, 3))


def generate_dataset(path, seed=0, grid=16, upsample=4, scan_size_nm=1000.0,
                     domain_size=0.12, a_width=0.0, image_noise=0.08, blur_px=2.0,
                     thickness_nm=30.0, nz=4, misfit_strain=0.0, window=32, v_max=26.0,
                     n_quarter=4, n_on=60, n_off=60, n_relax=120, radius_nm=30.0,
                     profile="lorentz", dx_reduced=0.5, eps_b=10.0, screening_length_nm=0.0,
                     noise=0.0, a_domains="dead", backend="numpy", batch_size=64,
                     verbose=True):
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
    Run:     backend ('numpy' or 'cupy'), batch_size (tips per batch).
    """
    settings = {k: v for k, v in locals().items() if k not in ("path", "verbose", "batch_size",
                                                               "backend")}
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

    # resume an interrupted run
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as f:
            old = {k: f[k] for k in f.files}
        if "meta" in old and json.loads(str(old["meta"])).get("settings") == json.loads(
                json.dumps(settings)):
            for k in data:
                if k in old and old[k].shape == data[k].shape:
                    data[k] = old[k].copy()
            if verbose:
                print(f"continuing {path}: {int(data['done'].sum())}/{G * G} loops done")
        elif verbose:
            print(f"{path} exists with different settings: starting again")

    def save():
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **data)
        os.replace(tmp, path)

    todo = np.argwhere(~data["done"])                 # (row, col) = (y, x)
    t0 = time.time()
    mat = pbtio3(eps_b=eps_b)
    win = (int(window), int(window)) if window else None
    for s in range(0, len(todo), int(batch_size)):
        chunk = todo[s:s + int(batch_size)]
        iy, ix = chunk[:, 0], chunk[:, 1]
        res, model = sspfm.sspfm_on_domains(
            domains, pts[iy, ix], thickness_nm, nz=nz, window=win,
            misfit_strain=misfit_strain, radius_nm=radius_nm, profile=profile, n_on=n_on,
            n_off=n_off, n_relax=n_relax, dx_reduced=dx_reduced, a_domains=a_domains,
            backend=backend, material=mat, bias=bias, noise=noise,
            screening_length_nm=screening_length_nm, seed=seed)
        data["loops_off"][iy, ix] = res.pr_off
        data["loops_on"][iy, ix] = res.pr_on
        for k, key in (("vc_pos", "v_c_pos"), ("vc_neg", "v_c_neg"), ("imprint", "imprint"),
                       ("width", "width"), ("area", "area"), ("pr_max", "pr_max"),
                       ("pr_min", "pr_min"), ("switched", "switched")):
            data[k][iy, ix] = [l[key] for l in res.loops]
        data["done"][iy, ix] = True
        save()
        if verbose:
            print(f"  {int(data['done'].sum())}/{G * G} loops  ({time.time() - t0:.0f} s)",
                  flush=True)
    if not len(todo):
        save()
    return path


def plot_dataset(npz_path, png_path=None):
    """Overview figure of a dataset. Returns the path of the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(npz_path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    png_path = png_path or (npz_path[:-4] if npz_path.endswith(".npz") else npz_path) + ".png"
    G, N = d["P3"].shape[0], d["P3_map"].shape[0]
    ext = [-0.5, N - 0.5, -0.5, N - 0.5]              # all maps in map pixels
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
    show(ax[0, 2], d["P3_map"], f"reconstructed P3 (dots: the {G}×{G} loop grid)", "RdBu_r",
         "P3 / Ps", vmin=-1, vmax=1)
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
    ax[1, 3].set_title(f"loop width Vc+ − Vc−  (white: no switching; "
                       f"{100 * sw.mean() if len(sw) else 0:.0f}% of loops switch)", fontsize=10)
    # loops: every loop in grey, a few in colour
    a = ax[0, 3]
    lo = d["loops_off"].reshape(-1, len(d["bias"]))[:, start:]
    ok = np.isfinite(lo).all(axis=1)
    for l in lo[ok][::max(1, int(ok.sum()) // 200)]:
        a.plot(bias, l, "-", color="0.75", lw=0.5)
    rng = np.random.default_rng(0)
    pick = rng.choice(np.where(ok)[0], size=min(4, int(ok.sum())), replace=False) if ok.any() else []
    for j, i in enumerate(pick):
        y, x = divmod(int(i), G)
        a.plot(bias, lo[i], "-o", ms=3, color=f"C{j}", label=f"loop [y={y}, x={x}]")
        ax[0, 2].plot(*d["points_px"][y, x], "o", color=f"C{j}", mec="k", ms=8)
    a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5)
    a.set_title(f"off-field loops, closed cycle ({int(ok.sum())} of {G * G})", fontsize=10)
    a.set_xlabel("tip bias (V)"); a.set_ylabel("piezoresponse proxy ⟨P3⟩/P0")
    if len(pick):
        a.legend(fontsize=7)
    fig.suptitle(os.path.basename(npz_path), y=0.995)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return png_path
