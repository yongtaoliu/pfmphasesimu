#!/usr/bin/env python3
"""
Convert out-of-plane (vertical) PFM amplitude and phase images into a domain
configuration that a phase-field simulation can use as its initial condition.

Input : an .npz file holding two 2-D arrays of the same shape, the amplitude
        and the phase. Keys are found automatically if their names contain
        "amp" and "pha" (or set --amp-key / --phase-key).
Output: <out>.npz  with
            P1, P2, P3   polarization components in units of Ps (or --ps)
            labels       0 = c-down, 1 = c-up, 2 = a-domain with P along x',
                         3 = a-domain with P along y', 4 = unknown
            response     normalized signed piezoresponse (+1 up, -1 down)
            amplitude, phase_deg   the input images, kept for later figures
            dx_nm        grid spacing (x, y) if --scan-size-nm was given
            meta         JSON string with every setting and diagnostic
        <out>_qc.png   figure comparing the input images with the result

Steps
-----
1. Complex response z = A*exp(i*phase). The two c-domain polarities form two
   clusters in the complex plane. A principal-axis fit finds the line through
   them; the midpoint of the clusters is taken as the instrument background
   and removed; the distance along the line, normalized, is the signed
   response r (+1 = up, -1 = down, ~0 = no out-of-plane response).
2. c+ / c- domains: sign of r, with islands below --min-domain-area removed.
3. a-domain candidates: regions where |r| < --a-threshold that are wider than
   a 180-degree wall appears in the image (walls also have |r| ~ 0 but are
   thin lines). The apparent wall width is measured from the image.
4. a-domain axis: the stripe direction is compared with the crystal axes. A
   single elongated stripe gets its direction from its overall shape; where
   stripes cross, the local direction (structure tensor) is used. A stripe
   running along y' is assigned P along x' and vice versa. Regions that are
   not stripe-like or not aligned with a crystal axis are labelled "unknown"
   (P = 0, to be decided by relaxation).
5. Fields are resampled to the simulation grid and the walls smoothed.

What vertical PFM cannot tell you
---------------------------------
* The SIGN of the in-plane polarization in an a-domain. It depends on which
  way the 90-degree wall is tilted through the film thickness, which a top
  view does not show. --a-sign chooses the rule (random per domain, plus,
  minus). The axis map is saved so you can re-assign signs later.
* Which cluster is "up". This depends on the instrument's phase convention.
  Set --up-phase from a region of known polarity.
* a-domains narrower than the tip resolution.

Array convention: arrays are [row, column] = [y, x]. P1 is the component
along +x' and P2 along +y', where x', y' are the crystal axes, rotated by
--crystal-angle from the image x (columns) and y (rows) axes.

Requires numpy, scipy, matplotlib.

Example
-------
    pfmphase convert scan.npz --scan-size-nm 2000 --up-phase 180 \
             --grid 256 --out scan_domains
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

C_DOWN, C_UP, A_X, A_Y, UNKNOWN = 0, 1, 2, 3, 4
LABEL_NAMES = ["c- (down)", "c+ (up)", "a, P || x'", "a, P || y'", "unknown"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_pfm(path, amp_key=None, phase_key=None):
    data = np.load(path, allow_pickle=False)
    keys = list(data.keys())

    def pick(explicit, pattern):
        if explicit:
            if explicit not in keys:
                sys.exit(f"key '{explicit}' not in {path}; available: {keys}")
            return explicit
        hits = [k for k in keys if pattern in k.lower() and data[k].ndim == 2]
        if len(hits) != 1:
            sys.exit(f"could not identify the {pattern}* array in {path} "
                     f"(candidates: {hits}; all keys: {keys}). "
                     f"Use --amp-key / --phase-key.")
        return hits[0]

    ka, kp = pick(amp_key, "amp"), pick(phase_key, "pha")
    amp = np.asarray(data[ka], dtype=float)
    pha = np.asarray(data[kp], dtype=float)
    if amp.ndim != 2 or amp.shape != pha.shape:
        sys.exit(f"amplitude {amp.shape} and phase {pha.shape} must be 2-D "
                 f"arrays of the same shape")
    bad = ~np.isfinite(amp) | ~np.isfinite(pha)
    if bad.any():
        print(f"warning: {bad.sum()} non-finite pixels replaced by the median")
        amp[bad] = np.nanmedian(amp)
        pha[bad] = np.nanmedian(pha)
    return amp, pha, ka, kp


def load_image(path, key=None, value_range=None):
    """Load one 2-D map from a file.

    Numeric files are returned as they are:
        .npy            a 2-D array
        .npz            the array named `key` (or the only 2-D array in the file)
        .txt .csv .dat  a table of numbers
    Image files (.png, .tif, .jpg, ...) are read as grey levels from 0
    (black) to 1 (white). `value_range=(low, high)` maps black to `low` and
    white to `high`, for example (-180, 180) for a phase image or (-1, 1)
    for a P3 image. The image is flipped so that it appears the same way up
    when plotted with the origin at the bottom, as all figures here are.

    Use numeric files when you have them. A colour-mapped picture cannot be
    turned back into data reliably: it is converted to brightness, with a
    warning.
    """
    path = str(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        a = np.load(path, allow_pickle=False)
    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as f:
            names = [k for k in f.files if f[k].ndim == 2]
            if key is None and len(names) != 1:
                raise ValueError(f"{path} holds several 2-D arrays {names}: pass key=")
            a = f[key if key is not None else names[0]]
    elif ext in (".txt", ".csv", ".dat"):
        a = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
    else:
        import matplotlib.image as mpimg
        a = np.asarray(mpimg.imread(path))
        if np.issubdtype(a.dtype, np.integer):
            a = a / float(np.iinfo(a.dtype).max)
        a = a.astype(float)
        if a.ndim == 3:
            rgb = a[..., :3]
            if np.allclose(rgb[..., 0], rgb[..., 1]) and np.allclose(rgb[..., 1], rgb[..., 2]):
                a = rgb[..., 0]
            else:
                warnings.warn(f"{path} is a colour image: using its brightness. A colour-mapped "
                              f"picture does not give the original values back; use numeric "
                              f"data if you can.")
                a = rgb @ np.array([0.299, 0.587, 0.114])
        a = a[::-1]
        if value_range is not None:
            a = value_range[0] + a * (value_range[1] - value_range[0])
    a = np.asarray(a, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D map, got an array of shape {a.shape}")
    return a


def phase_to_rad(pha, unit="auto"):
    if unit == "auto":
        unit = "deg" if np.ptp(pha) > 2 * np.pi * 1.05 else "rad"
    return (np.deg2rad(pha) if unit == "deg" else pha), unit


# ----------------------------------------------------------------------------
# Step 1: signed, normalized piezoresponse
# ----------------------------------------------------------------------------
def _hist_peaks(t, bins=256, rel_height=0.08):
    """Positions of the significant peaks in the histogram of t."""
    lo, hi = np.percentile(t, [0.2, 99.8])
    if hi <= lo:
        return np.array([])
    h, e = np.histogram(t, bins=bins, range=(lo, hi))
    c = 0.5 * (e[:-1] + e[1:])
    hs = ndi.gaussian_filter1d(h.astype(float), 3.0, mode="constant")
    idx, _ = find_peaks(np.r_[0, hs, 0], height=rel_height * hs.max(),
                        prominence=0.04 * hs.max())
    return c[idx - 1]


def signed_response(amp, pha_rad, up_phase_rad=np.pi, remove_background=True):
    """Return r (+1 up, -1 down) and a dict of diagnostics."""
    z = amp * np.exp(1j * pha_rad)
    pts = np.column_stack([z.real.ravel(), z.imag.ravel()])
    info, warn = {}, []

    def through_origin():
        m2 = pts.T @ pts / len(pts)
        w, v = np.linalg.eigh(m2)
        u = v[:, -1]
        t = pts @ u
        pk = _hist_peaks(t)
        if len(pk) >= 2 and pk[0] < 0 < pk[-1]:
            s = 0.5 * (abs(pk[0]) + abs(pk[-1]))
        elif len(pk) >= 1:
            s = np.max(np.abs(pk))
        else:
            s = np.percentile(np.abs(t), 90)
        return u, t / s, 0j, s, len(pk)

    mode = "background-removed"
    if remove_background:
        centre = pts.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((pts - centre).T))
        u = v[:, -1]
        t = (pts - centre) @ u
        pk = _hist_peaks(t)
        if len(pk) >= 2:
            mid, s = 0.5 * (pk[0] + pk[-1]), 0.5 * (pk[-1] - pk[0])
            r = (t - mid) / s
            zero = centre + u * mid
            bg = complex(zero[0], zero[1])
            npk = len(pk)
            # if the origin sits on one of the two clusters, that cluster is
            # probably "zero response" (an a-domain), not the opposite polarity
            t0 = (-centre) @ u
            if npk == 2 and min(abs(t0 - pk[0]), abs(t0 - pk[-1])) < 0.25 * s:
                warn.append("the origin of the complex plane lies on one of "
                            "the two clusters: the image may contain a single "
                            "c polarity plus a-domains. If so, rerun with "
                            "--no-background-removal.")
        else:
            warn.append("only one cluster found (single-polarity image?): "
                        "background removal skipped")
            u, r, bg, s, npk = through_origin()
            mode = "through-origin (fallback)"
    else:
        u, r, bg, s, npk = through_origin()
        mode = "through-origin"

    # orient: the +u end has response phase theta_u
    theta_u = np.arctan2(u[1], u[0])
    c = np.cos(theta_u - up_phase_rad)
    if c < 0:
        r, theta_u = -r, theta_u + np.pi
    if abs(c) < 0.26:
        warn.append("the cluster axis is nearly 90 deg from --up-phase, so the "
                    "choice of which polarity is 'up' is not reliable")
    r = r.reshape(amp.shape)

    # raw phases of the two clusters, for the report
    up_pix, dn_pix = r > 0.5, r < -0.5
    def cphase(mask):
        if mask.sum() < 10:
            return None
        return float(np.rad2deg(np.angle(np.mean(z[mask]))) % 360)
    info.update(mode=mode, n_clusters=int(npk),
                response_phase_up_deg=float(np.rad2deg(theta_u) % 360),
                raw_phase_up_deg=cphase(up_pix), raw_phase_down_deg=cphase(dn_pix),
                background_real=float(bg.real), background_imag=float(bg.imag),
                background_over_signal=float(abs(bg) / s),
                signal_scale=float(s), warnings=warn)
    info["_axis"] = (float(bg.real), float(bg.imag), float(u[0]), float(u[1]), float(s))
    return r, info


# ----------------------------------------------------------------------------
# Steps 2-4: segmentation
# ----------------------------------------------------------------------------
def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def _remove_small(mask, min_area):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.r_[False, sizes >= min_area]
    return keep[lab]


def segment(r, a_threshold=0.5, pre_sigma=1.0, min_a_width=None,
            min_domain_area=30, crystal_angle_deg=0.0, axis_tol_deg=20.0,
            find_a=True):
    """Return the label map and diagnostics."""
    info = {}
    rs = ndi.gaussian_filter(r, pre_sigma) if pre_sigma > 0 else r

    # c-domain polarity, small islands removed
    up = rs > 0
    up = up & _remove_small(up, min_domain_area)
    up = ~(~up & _remove_small(~up, min_domain_area))
    labels = np.where(up, C_UP, C_DOWN).astype(np.uint8)

    # apparent 180-degree wall width, from the slope of r at its zero crossings
    s = rs > 0
    edge = np.zeros_like(s)
    edge[:, 1:] |= s[:, 1:] != s[:, :-1]
    edge[1:, :] |= s[1:, :] != s[:-1, :]
    # keep only genuine walls: both polarities must be present nearby
    # (inside an a-domain r ~ 0 and its sign is just noise)
    edge &= (ndi.maximum_filter(rs, 9) > 0.5) & (ndi.minimum_filter(rs, 9) < -0.5)
    gy, gx = np.gradient(rs)
    g = np.hypot(gx, gy)
    low0 = np.abs(rs) < 0.5
    rim = low0 ^ ndi.binary_erosion(low0)
    if edge.sum() >= 20:
        # r goes -1 -> +1 across a wall: slope at the centre = 2/(sqrt(2 pi) sigma)
        sigma_b = 2.0 / (np.sqrt(2 * np.pi) * max(np.percentile(g[edge], 75), 1e-6))
        info["resolution_from"] = "180-degree walls"
    elif rim.sum() >= 20:
        # no 180-degree walls: use the c/a boundaries, where r goes 1 -> 0
        sigma_b = 1.0 / (np.sqrt(2 * np.pi) * max(np.percentile(g[rim], 75), 1e-6))
        info["resolution_from"] = "c/a boundaries"
    else:
        sigma_b = 2.0
        info["resolution_from"] = "default"
    sigma_b = float(np.clip(sigma_b, 0.5, 0.1 * min(r.shape)))
    info["image_resolution_sigma_px"] = sigma_b
    wall_band = 1.35 * sigma_b          # width of the |r|<0.5 band at a wall
    if min_a_width is None:
        min_a_width = wall_band + 2.0
    info["min_a_width_px"] = float(min_a_width)

    a_mask = np.zeros(r.shape, bool)
    if find_a:
        low = np.abs(rs) < a_threshold
        radius = max(1, int(min_a_width // 2))
        a_mask = ndi.binary_opening(low, structure=_disk(radius))
        a_mask = _remove_small(a_mask, max(min_domain_area, int(min_a_width ** 2)))

    if a_mask.any():
        # local stripe orientation from the structure tensor of the mask
        edt = ndi.distance_transform_edt(a_mask)
        w_est = 2.0 * np.percentile(edt[a_mask], 90)
        rho = max(2.0, 0.6 * w_est)        # just enough to reach a stripe's centre
        f = ndi.gaussian_filter(a_mask.astype(float), 1.0)
        fy, fx = np.gradient(f)
        jxx = ndi.gaussian_filter(fx * fx, rho)
        jyy = ndi.gaussian_filter(fy * fy, rho)
        jxy = ndi.gaussian_filter(fx * fy, rho)
        psi = 0.5 * np.arctan2(2 * jxy, jxx - jyy)      # direction ACROSS the stripe
        coh = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy + 1e-12)
        d = (psi - np.deg2rad(crystal_angle_deg)) % np.pi
        tol = np.deg2rad(axis_tol_deg)
        a_lab = np.full(r.shape, UNKNOWN, np.uint8)
        a_lab[(np.minimum(d, np.pi - d) < tol) & (coh > 0.3)] = A_X
        a_lab[(np.abs(d - np.pi / 2) < tol) & (coh > 0.3)] = A_Y
        # one axis per connected region where possible
        comp, n = ndi.label(a_mask)
        for i in range(1, n + 1):
            m = comp == i
            size = m.sum()
            nx, ny = (a_lab[m] == A_X).sum(), (a_lab[m] == A_Y).sum()
            # (a) a single elongated stripe: take the axis from its overall
            # shape, unless the local directions show a sizeable part running
            # the other way (two stripes that touch or cross)
            yy, xx = np.nonzero(m)
            if size >= 3:
                evals, evecs = np.linalg.eigh(np.cov(np.vstack([xx, yy])))
                if evals[0] > 0 and np.sqrt(evals[1] / evals[0]) >= 2.0:
                    along = np.arctan2(evecs[1, 1], evecs[0, 1])     # stripe direction
                    da = (along - np.deg2rad(crystal_angle_deg)) % np.pi
                    if min(da, np.pi - da) < tol and nx < 0.15 * size:
                        a_lab[m] = A_Y            # runs along x' -> P along y'
                        continue
                    if abs(da - np.pi / 2) < tol and ny < 0.15 * size:
                        a_lab[m] = A_X            # runs along y' -> P along x'
                        continue
            # (b) otherwise: if nearly all pixels agree, use that axis for the
            # whole region; else keep the per-pixel result
            if max(nx, ny) >= 0.7 * size and min(nx, ny) < 0.1 * size:
                a_lab[m] = A_X if nx >= ny else A_Y
        labels[a_mask] = a_lab[a_mask]
        info["a_stripe_width_px"] = float(w_est)
        info["n_a_regions"] = int(n)
    return labels, rs, info


# ----------------------------------------------------------------------------
# Step 5: polarization fields on the simulation grid
# ----------------------------------------------------------------------------
def build_fields(labels, out_shape=None, smooth_sigma=1.0, a_sign="random",
                 ps=1.0, seed=0):
    rng = np.random.default_rng(seed)
    if out_shape is not None and tuple(out_shape) != labels.shape:
        zoom = (out_shape[0] / labels.shape[0], out_shape[1] / labels.shape[1])
        labels = ndi.zoom(labels, zoom, order=0, mode="nearest", grid_mode=True)
    P1 = np.zeros(labels.shape)
    P2 = np.zeros(labels.shape)
    P3 = np.zeros(labels.shape)
    P3[labels == C_UP] = 1.0
    P3[labels == C_DOWN] = -1.0
    for lab, P in ((A_X, P1), (A_Y, P2)):
        comp, n = ndi.label(labels == lab)
        for i in range(1, n + 1):
            sgn = {"plus": 1.0, "minus": -1.0}.get(a_sign) or rng.choice([-1.0, 1.0])
            P[comp == i] = sgn
    if smooth_sigma > 0:
        P1, P2, P3 = (ndi.gaussian_filter(p, smooth_sigma, mode="nearest")
                      for p in (P1, P2, P3))
    unk = labels == UNKNOWN
    if unk.any():      # small seed so the simulation can choose a variant
        for p in (P1, P2, P3):
            p[unk] += 0.01 * rng.standard_normal(unk.sum())
    return ps * P1, ps * P2, ps * P3, labels


# ----------------------------------------------------------------------------
# Quality-control figure
# ----------------------------------------------------------------------------
def qc_figure(path, amp, pha_rad, r, rinfo, labels_native, P1, P2, P3,
              labels_out, scan_nm, crystal_angle_deg):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    ny, nx = amp.shape
    ext = [0, scan_nm[0], 0, scan_nm[1]] if scan_nm else [0, nx, 0, ny]
    unit = "nm" if scan_nm else "px"
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.4))

    im = ax[0, 0].imshow(amp, origin="lower", extent=ext, cmap="viridis")
    ax[0, 0].set_title("input: amplitude"); fig.colorbar(im, ax=ax[0, 0], shrink=0.8)
    im = ax[0, 1].imshow(np.rad2deg(pha_rad) % 360, origin="lower", extent=ext,
                         cmap="twilight", vmin=0, vmax=360)
    ax[0, 1].set_title("input: phase (deg)"); fig.colorbar(im, ax=ax[0, 1], shrink=0.8)

    z = amp * np.exp(1j * pha_rad)
    lim = np.percentile(np.abs(z), 99.5) * 1.15
    a = ax[0, 2]
    a.hist2d(z.real.ravel(), z.imag.ravel(), bins=150,
             range=[[-lim, lim], [-lim, lim]], cmap="Greys", norm="log")
    bx, by, ux, uy, s = rinfo["_axis"]
    a.plot([bx - 1.3 * s * ux, bx + 1.3 * s * ux],
           [by - 1.3 * s * uy, by + 1.3 * s * uy], "-", color="C1", lw=1)
    sg = 1 if np.cos(np.arctan2(uy, ux) - np.deg2rad(rinfo["response_phase_up_deg"])) > 0 else -1
    a.plot(bx + sg * s * ux, by + sg * s * uy, "o", color="C3", label="up cluster")
    a.plot(bx - sg * s * ux, by - sg * s * uy, "o", color="C0", label="down cluster")
    a.plot(bx, by, "x", color="k", ms=9, label="zero response (background)")
    a.plot(0, 0, "+", color="0.4", ms=12, label="origin")
    a.set_aspect("equal"); a.legend(fontsize=8, loc="upper left")
    a.set_title("complex plane  A·exp(iφ)")
    a.set_xlabel("Re"); a.set_ylabel("Im")

    im = ax[1, 0].imshow(r, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1.3, vmax=1.3)
    ax[1, 0].set_title("normalized signed response r"); fig.colorbar(im, ax=ax[1, 0], shrink=0.8)

    cols = ["#2166ac", "#b2182b", "#1b9e77", "#e6ab02", "#666666"]
    cmap, norm = ListedColormap(cols), BoundaryNorm(np.arange(-0.5, 5.5), 5)
    ax[1, 1].imshow(labels_native, origin="lower", extent=ext, cmap=cmap, norm=norm,
                    interpolation="nearest")
    present = [i for i in range(5) if (labels_native == i).any()]
    ax[1, 1].legend(handles=[Patch(color=cols[i], label=LABEL_NAMES[i]) for i in present],
                    fontsize=8, loc="upper right", framealpha=0.9)
    ax[1, 1].set_title("domain labels")

    a = ax[1, 2]
    im = a.imshow(P3, origin="lower", extent=ext, cmap="RdBu_r",
                  vmin=-np.abs(P3).max(), vmax=np.abs(P3).max())
    fig.colorbar(im, ax=a, shrink=0.8)
    # in-plane arrows (rotated from crystal to image axes)
    ca, sa = np.cos(np.deg2rad(crystal_angle_deg)), np.sin(np.deg2rad(crystal_angle_deg))
    px, py = ca * P1 - sa * P2, sa * P1 + ca * P2
    oy, ox = P3.shape
    st = max(1, min(ox, oy) // 40)
    yy, xx = np.mgrid[st // 2:oy:st, st // 2:ox:st]
    sel = np.hypot(px, py)[yy, xx] > 0.3 * max(np.abs(P3).max(), 1e-9)
    if sel.any():
        sx, sy = (ext[1] - ext[0]) / ox, (ext[3] - ext[2]) / oy
        a.quiver((xx[sel] + 0.5) * sx, (yy[sel] + 0.5) * sy, px[yy, xx][sel],
                 py[yy, xx][sel], color="k", pivot="mid", scale=60, width=0.004)
    a.set_title(f"output: P3 (colour), in-plane P (arrows), {ox}×{oy} grid")
    for a in ax.ravel():
        if a is not ax[0, 2]:
            a.set_xlabel(f"x ({unit})"); a.set_ylabel(f"y ({unit})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Top-level conversion
# ----------------------------------------------------------------------------
def convert(amp, pha, *, phase_unit="auto", up_phase_deg=180.0,
            remove_background=True, a_threshold=0.5, pre_sigma=1.0,
            min_a_width=None, min_domain_area=30, crystal_angle_deg=0.0,
            axis_tol_deg=20.0, find_a=True, grid=None, smooth_sigma=1.0,
            a_sign="random", ps=1.0, seed=0, scan_size_nm=None):
    """Convert amplitude/phase arrays. Returns a dict of results."""
    pha_rad, unit = phase_to_rad(pha, phase_unit)
    r, rinfo = signed_response(amp, pha_rad, np.deg2rad(up_phase_deg), remove_background)
    labels, rs, sinfo = segment(r, a_threshold, pre_sigma, min_a_width,
                                min_domain_area, crystal_angle_deg, axis_tol_deg, find_a)
    out_shape = None
    if grid:
        f = grid / max(amp.shape)
        out_shape = (max(1, round(amp.shape[0] * f)), max(1, round(amp.shape[1] * f)))
    P1, P2, P3, labels_out = build_fields(labels, out_shape, smooth_sigma, a_sign, ps, seed)
    dx = None
    if scan_size_nm:
        dx = (scan_size_nm[0] / P3.shape[1], scan_size_nm[1] / P3.shape[0])
    frac = {LABEL_NAMES[i]: float((labels == i).mean()) for i in range(5)}
    return dict(P1=P1, P2=P2, P3=P3, labels=labels_out, labels_native=labels,
                response=r, response_smoothed=rs, pha_rad=pha_rad, phase_unit=unit,
                dx_nm=dx, response_info=rinfo, segment_info=sinfo, area_fractions=frac)


def convert_p3(p3, *, normalize=True, a_threshold=0.5, pre_sigma=1.0, min_a_width=None,
               min_domain_area=30, crystal_angle_deg=0.0, axis_tol_deg=20.0, find_a=True,
               grid=None, smooth_sigma=1.0, a_sign="random", ps=1.0, seed=0,
               scan_size_nm=None):
    """Build a domain map from an out-of-plane polarization (P3) map.

    Use this when you already have a signed P3 map (positive = up, negative =
    down, about zero = no out-of-plane polarization) instead of amplitude and
    phase images. Steps 2 to 5 of `convert` are applied to it: c+/c- domains
    from the sign, regions near zero that are wider than a wall as a-domain
    candidates, their axis from the stripe direction, then resampling.

    normalize : scale the map so that the domains are at about +1 and -1
                (the 95th percentile of |P3| is taken as 1).
    Other parameters as in `convert`. Returns a dict with the same keys
    (without the amplitude/phase diagnostics), usable with `as_domains`.
    """
    r = np.asarray(p3, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"P3 map must be 2-D, got shape {r.shape}")
    if normalize:
        scale = np.percentile(np.abs(r), 95)
        if scale > 0:
            r = r / scale
    labels, rs, sinfo = segment(r, a_threshold, pre_sigma, min_a_width, min_domain_area,
                                crystal_angle_deg, axis_tol_deg, find_a)
    out_shape = None
    if grid:
        f = grid / max(r.shape)
        out_shape = (max(1, round(r.shape[0] * f)), max(1, round(r.shape[1] * f)))
    P1, P2, P3, labels_out = build_fields(labels, out_shape, smooth_sigma, a_sign, ps, seed)
    dx = None
    if scan_size_nm:
        dx = (scan_size_nm[0] / P3.shape[1], scan_size_nm[1] / P3.shape[0])
    frac = {LABEL_NAMES[i]: float((labels == i).mean()) for i in range(5)}
    return dict(P1=P1, P2=P2, P3=P3, labels=labels_out, labels_native=labels, response=r,
                response_smoothed=rs, pha_rad=None, phase_unit=None, dx_nm=dx,
                response_info=None, segment_info=sinfo, area_fractions=frac)


def as_domains(result, amplitude=None):
    """Domain map in the form the simulation functions take.

    result    : the dict returned by `convert`.
    amplitude : optional input amplitude image; if given, the input images
                are carried along so that later figures can show them.
    Returns a dict with P1, P2, P3 (units of Ps), labels, dx_nm and, if
    requested, amplitude and phase_deg. This is the same content that
    `pfmphase convert` writes to <name>_domains.npz.
    """
    dx = result.get("dx_nm")
    out = dict(P1=result["P1"], P2=result["P2"], P3=result["P3"], labels=result["labels"],
               dx_nm=None if dx is None else float(np.mean(dx)))
    if amplitude is not None and result.get("pha_rad") is not None:
        out["amplitude"] = np.asarray(amplitude, dtype=float)
        out["phase_deg"] = np.rad2deg(result["pha_rad"]) % 360.0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="pfmphase convert", description="Convert vertical-PFM amplitude and phase "
                                "images (.npz) into a domain configuration.")
    p.add_argument("input", help=".npz file with amplitude and phase arrays")
    p.add_argument("--out", help="output prefix (default: input name + _domains)")
    p.add_argument("--amp-key"); p.add_argument("--phase-key")
    p.add_argument("--phase-unit", choices=["auto", "deg", "rad"], default="auto")
    p.add_argument("--up-phase", type=float, default=180.0,
                   help="phase (deg) of domains with polarization pointing up, out of the "
                        "surface. The cluster nearest this value is called 'up'. Default 180, "
                        "the usual result for tip-applied drive and d33 > 0, but instrument "
                        "phase offsets vary: check against a region of known polarity.")
    p.add_argument("--no-background-removal", action="store_true",
                   help="take the origin of the complex plane as zero response")
    p.add_argument("--scan-size-nm", type=float, nargs="+", metavar="NM",
                   help="scan size: one value (square) or X Y")
    p.add_argument("--crystal-angle", type=float, default=0.0,
                   help="angle (deg, counter-clockwise) of the crystal [100] axis from image x")
    p.add_argument("--a-threshold", type=float, default=0.5,
                   help="|r| below this is treated as no out-of-plane response (default 0.5)")
    p.add_argument("--min-a-width", type=float,
                   help="minimum a-domain width in pixels (default: measured wall width + 2)")
    p.add_argument("--min-domain-area", type=int, default=30,
                   help="domains smaller than this many pixels are removed (default 30)")
    p.add_argument("--axis-tol", type=float, default=20.0,
                   help="tolerance (deg) for matching a stripe to a crystal axis")
    p.add_argument("--no-a-domains", action="store_true",
                   help="do not look for a-domains; output c+/c- only")
    p.add_argument("--pre-sigma", type=float, default=1.0,
                   help="Gaussian noise filter applied to r before segmentation, pixels")
    p.add_argument("--grid", type=int,
                   help="number of simulation grid points along the longer image side "
                        "(default: keep the image resolution)")
    p.add_argument("--smooth-sigma", type=float, default=1.0,
                   help="wall smoothing of the output fields, in grid points")
    p.add_argument("--a-sign", choices=["random", "plus", "minus"], default="random",
                   help="sign of the in-plane polarization in a-domains (not measurable "
                        "from vertical PFM)")
    p.add_argument("--ps", type=float, default=1.0,
                   help="scale the output by this spontaneous polarization (default 1)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    amp, pha, ka, kp = load_pfm(a.input, a.amp_key, a.phase_key)
    scan = None
    if a.scan_size_nm:
        scan = (a.scan_size_nm[0], a.scan_size_nm[-1])
    res = convert(amp, pha, phase_unit=a.phase_unit, up_phase_deg=a.up_phase,
                  remove_background=not a.no_background_removal,
                  a_threshold=a.a_threshold, pre_sigma=a.pre_sigma,
                  min_a_width=a.min_a_width, min_domain_area=a.min_domain_area,
                  crystal_angle_deg=a.crystal_angle, axis_tol_deg=a.axis_tol,
                  find_a=not a.no_a_domains, grid=a.grid, smooth_sigma=a.smooth_sigma,
                  a_sign=a.a_sign, ps=a.ps, seed=a.seed, scan_size_nm=scan)

    out = a.out or (a.input[:-4] if a.input.endswith(".npz") else a.input) + "_domains"
    ri, si = res["response_info"], res["segment_info"]
    meta = dict(input=a.input, amp_key=ka, phase_key=kp, phase_unit=res["phase_unit"],
                settings={k: v for k, v in vars(a).items() if k != "input"},
                response={k: v for k, v in ri.items() if not k.startswith("_")},
                segmentation=si, area_fractions=res["area_fractions"],
                label_names=LABEL_NAMES)
    np.savez_compressed(out + ".npz", P1=res["P1"], P2=res["P2"], P3=res["P3"],
                        labels=res["labels"], response=res["response"],
                        amplitude=amp, phase_deg=np.rad2deg(res["pha_rad"]) % 360,
                        dx_nm=np.array(res["dx_nm"] if res["dx_nm"] else [np.nan, np.nan]),
                        meta=json.dumps(meta))
    qc_figure(out + "_qc.png", amp, res["pha_rad"], res["response_smoothed"], ri,
              res["labels_native"], res["P1"], res["P2"], res["P3"], res["labels"],
              scan, a.crystal_angle)

    print(f"read '{ka}' and '{kp}' {amp.shape} from {a.input}; phase unit: {res['phase_unit']}")
    print(f"response: {ri['mode']}, {ri['n_clusters']} cluster(s) along the response axis")
    if ri["raw_phase_up_deg"] is not None and ri["raw_phase_down_deg"] is not None:
        sep = abs((ri["raw_phase_up_deg"] - ri["raw_phase_down_deg"] + 180) % 360 - 180)
        print(f"  raw phase: up {ri['raw_phase_up_deg']:.0f} deg, down "
              f"{ri['raw_phase_down_deg']:.0f} deg (separation {sep:.0f} deg; "
              f"background = {100*ri['background_over_signal']:.0f}% of signal)")
    print(f"  apparent image resolution (sigma): {si['image_resolution_sigma_px']:.1f} px; "
          f"a-domains must be at least {si['min_a_width_px']:.1f} px wide")
    print("area fractions: " + ", ".join(f"{k} {100*v:.1f}%"
                                         for k, v in res["area_fractions"].items() if v > 0))
    for w in ri["warnings"]:
        print("warning:", w)
    print(f"wrote {out}.npz and {out}_qc.png")


if __name__ == "__main__":
    main()
