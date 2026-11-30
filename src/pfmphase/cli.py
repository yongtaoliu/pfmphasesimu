"""Command-line interface: pfmphase {synth, convert, sspfm, fit, dataset, bulk2d}."""
import argparse
import sys
import time

import numpy as np


def _parse_points(text):
    pts = []
    for item in text.replace(" ", "").split(";"):
        if item:
            x, y = item.split(",")
            pts.append((float(x), float(y)))
    return np.array(pts)


def _sspfm(argv):
    from . import sspfm as sp
    p = argparse.ArgumentParser(
        prog="pfmphase sspfm",
        description="Simulate SS-PFM loops at points of a converted PFM domain map.")
    p.add_argument("domains", help=".npz written by `pfmphase convert`")
    p.add_argument("--thickness-nm", type=float, required=True, help="film thickness")
    p.add_argument("--vmax", type=float, required=True, help="peak tip bias in volts")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--points", help='tip positions in grid points of the domain map, '
                                    '"x1,y1;x2,y2;..."')
    g.add_argument("--grid-points", type=int, metavar="N",
                   help="use a regular N x N grid of tip positions over the map")
    p.add_argument("--window", type=int, default=32,
                   help="size (grid points) of the square box simulated around each tip; "
                        "0 = use the whole map (default 32)")
    p.add_argument("--nz", type=int, default=12, help="grid points through the thickness")
    p.add_argument("--dx-nm", type=float, help="grid spacing, if not stored in the file")
    p.add_argument("--misfit", type=float, default=0.0, help="substrate misfit strain")
    p.add_argument("--tip-radius-nm", type=float, default=30.0)
    p.add_argument("--profile", choices=["lorentz", "gaussian", "disk", "uniform"],
                   default="lorentz")
    p.add_argument("--n-quarter", type=int, default=8, help="bias points per quarter cycle")
    p.add_argument("--n-on", type=int, default=150, help="time steps with the bias on")
    p.add_argument("--n-off", type=int, default=150, help="time steps with the bias off")
    p.add_argument("--n-relax", type=int, default=300, help="zero-bias steps before the loop")
    p.add_argument("--dx-reduced", type=float, default=0.5,
                   help="grid spacing in intrinsic length units; 0.5 (default) pins domain "
                        "walls to the grid, 0.25 lets them move freely")
    p.add_argument("--a-domains", choices=["dead", "frozen", "free"], default="dead",
                   help="treatment of a-domain and unknown regions (default: dead = held "
                        "at P = 0, non-switching)")
    p.add_argument("--no-elastic", action="store_true", help="switch off the elastic energy")
    p.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    p.add_argument("--batch-size", type=int, help="tips advanced together (default: all)")
    p.add_argument("--out", help="output prefix (default: <domains>_sspfm)")
    a = p.parse_args(argv)

    dom = sp.load_domains(a.domains)
    ny, nx = dom["P3"].shape
    if a.points:
        pts = _parse_points(a.points)
    else:
        n = a.grid_points
        xs = (np.arange(n) + 0.5) * nx / n
        ys = (np.arange(n) + 0.5) * ny / n
        pts = np.array([(x, y) for y in ys for x in xs])
    window = (a.window, a.window) if a.window else None
    t0 = time.time()

    def progress(i, n):
        print(f"\r  pulse {i}/{n}  ({time.time() - t0:.0f} s)", end="", flush=True)

    res, model = sp.sspfm_on_domains(
        dom, pts, a.thickness_nm, a.vmax, nz=a.nz, window=window, dx_nm=a.dx_nm,
        misfit_strain=a.misfit, radius_nm=a.tip_radius_nm, profile=a.profile,
        n_quarter=a.n_quarter, n_on=a.n_on, n_off=a.n_off, n_relax=a.n_relax,
        dx_reduced=a.dx_reduced, elastic=not a.no_elastic, a_domains=a.a_domains,
        backend=a.backend, batch_size=a.batch_size, progress=progress)
    print()
    out = a.out or (a.domains[:-4] if a.domains.endswith(".npz") else a.domains) + "_sspfm"
    sp.save_result(out + ".npz", res)
    sp.plot_result(out + ".png", res, dom)
    print(f"box {model.shape} (z, y, x), {model.dx_nm:.1f} nm in-plane spacing, "
          f"{model.dz_nm:.1f} nm through the thickness; {len(pts)} tip position(s); "
          f"{time.time() - t0:.0f} s")
    print(" point     x      y   switched   Vc-      Vc+    imprint  width")
    for i, (pt, l) in enumerate(zip(pts, res.loops)):
        print(f"  {i + 1:3d}  {pt[0]:6.1f} {pt[1]:6.1f}   {str(l['switched']):5s}  "
              f"{l['v_c_neg']:7.2f} {l['v_c_pos']:7.2f} {l['imprint']:7.2f} {l['width']:7.2f}")
    print(f"wrote {out}.npz and {out}.png")


def _fit(argv):
    from . import fit as ft
    from . import sspfm as sp
    p = argparse.ArgumentParser(
        prog="pfmphase fit",
        description="Fit uniform model parameters to measured SS-PFM loops by Bayesian "
                    "optimization. Fitted by default: t_on (kinetic coefficient), dx_reduced "
                    "(wall width / pinning) and eps_b (background permittivity).")
    p.add_argument("domains", help=".npz written by `pfmphase convert`")
    p.add_argument("measured", help=".npz with bias, response, points_px (see pfmphase.fit)")
    p.add_argument("--thickness-nm", type=float, required=True)
    p.add_argument("--off-ratio", type=float, default=1.0,
                   help="bias-off time divided by bias-on time of the experiment (default 1)")
    p.add_argument("--fit-noise", action="store_true", help="also fit the noise amplitude")
    p.add_argument("--fit-screening", action="store_true",
                   help="also fit the surface screening length")
    p.add_argument("--range", action="append", default=[], metavar="NAME=LOW,HIGH",
                   help="override a search range, e.g. --range t_on=1,8 (repeatable)")
    p.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                   help="hold a parameter at a value instead of fitting it (repeatable)")
    p.add_argument("--n-init", type=int, default=12, help="initial design points (default 12)")
    p.add_argument("--n-iter", type=int, default=40, help="optimization iterations (default 40)")
    p.add_argument("--holdout", type=float, default=0.25,
                   help="fraction of loops held out for validation (default 0.25; 0 = none)")
    p.add_argument("--validate-loops", help='loops to hold out, 1-based, e.g. "2,5" '
                                           "(overrides --holdout)")
    p.add_argument("--no-on-field", action="store_true",
                   help="ignore response_on even if the data has it")
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--nz", type=int, default=12)
    p.add_argument("--dx-nm", type=float)
    p.add_argument("--misfit", type=float, default=0.0)
    p.add_argument("--tip-radius-nm", type=float, default=30.0)
    p.add_argument("--profile", choices=["lorentz", "gaussian", "disk", "uniform"],
                   default="lorentz")
    p.add_argument("--a-domains", choices=["dead", "frozen", "free"], default="dead")
    p.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output prefix (default: <measured>_fit)")
    a = p.parse_args(argv)

    dom = sp.load_domains(a.domains)
    meas = ft.load_measured(a.measured, a.dx_nm or dom.get("dx_nm"))
    n = len(meas.points_px)
    if a.validate_loops:
        val = np.array(sorted(int(v) - 1 for v in a.validate_loops.split(",")))
        train = np.array([i for i in range(n) if i not in set(val.tolist())])
    else:
        train, val = ft.split_indices(n, a.holdout, a.seed)
    fixed = {}
    for item in a.fix:
        k, v = item.split("=")
        fixed[k] = float(v)
    names = [k for k in ("t_on", "dx_reduced", "eps_b") if k not in fixed]
    if a.fit_noise:
        names.append("noise")
    if a.fit_screening:
        names.append("screening_length_nm")
    ranges = {}
    for item in a.range:
        k, v = item.split("=")
        lo, hi = v.split(",")
        ranges[k] = (float(lo), float(hi))
    search = ft.space(names, **ranges)
    obj = ft.LoopObjective(
        dom, meas, a.thickness_nm, train_idx=train, off_ratio=a.off_ratio,
        use_on_field=not a.no_on_field, fixed=fixed, nz=a.nz,
        window=(a.window, a.window) if a.window else None, dx_nm=a.dx_nm,
        misfit_strain=a.misfit, radius_nm=a.tip_radius_nm, profile=a.profile,
        a_domains=a.a_domains, backend=a.backend)
    out = a.out or (a.measured[:-4] if a.measured.endswith(".npz") else a.measured) + "_fit"
    print(f"{n} measured loops: {len(train)} for fitting, {len(val)} held out")
    print("fitting: " + ", ".join(f"{q.name} in [{q.low:g}, {q.high:g}]" for q in search))
    res = ft.fit_parameters(obj, search, n_init=a.n_init, n_iter=a.n_iter, seed=a.seed,
                            history_path=out + "_history.json", validation_idx=val)
    ft.save_fit(out + ".json", res, obj)
    ft.plot_fit(out + ".png", res, obj, val)
    print("best parameters: " + ", ".join(f"{k} = {v:.4g}" for k, v in res.best_params.items()))
    print(f"loss on the fitted loops: {res.best_loss:.3f}"
          + ("" if res.validation_loss is None
             else f"; on the held-out loops: {res.validation_loss:.3f}"))
    print(f"wrote {out}.json, {out}_history.json, {out}.png")


def _dataset(argv):
    from . import dataset as ds
    p = argparse.ArgumentParser(
        prog="pfmphase dataset",
        description="Generate a synthetic dataset: PFM amplitude and phase maps, the "
                    "reconstructed P3 map, and a simulated SS-PFM loop at every point of "
                    "the loop grid. "
                    "Repeating the command continues an interrupted run.")
    p.add_argument("out", help="output .npz file")
    p.add_argument("--seed", type=int, default=0, help="random seed of the domain pattern")
    p.add_argument("--grid", type=int, default=16, help="loop grid points per side (default 16)")
    p.add_argument("--upsample", type=int, default=4,
                   help="map pixels per loop grid point (default 4)")
    p.add_argument("--scan-size-nm", type=float, default=1000.0)
    p.add_argument("--window", type=int, default=32,
                   help="pixels of the box simulated around each tip; 0 = whole map "
                        "(default 32; keep it at about 16 tip radii or more)")
    p.add_argument("--domain-size", type=float, default=0.12,
                   help="c-domain length scale as a fraction of the image (default 0.12)")
    p.add_argument("--a-width", type=float, default=0.0,
                   help="a-domain stripe width in pixels of a 256-pixel image; 0 = none")
    p.add_argument("--thickness-nm", type=float, default=30.0)
    p.add_argument("--nz", type=int, default=4, help="grid points through the thickness")
    p.add_argument("--misfit", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=26.0, help="peak tip bias in volts")
    p.add_argument("--n-quarter", type=int, default=4, help="bias points per quarter cycle")
    p.add_argument("--n-on", type=int, default=60)
    p.add_argument("--n-off", type=int, default=60)
    p.add_argument("--n-relax", type=int, default=120)
    p.add_argument("--tip-radius-nm", type=float, default=30.0)
    p.add_argument("--dx-reduced", type=float, default=0.5)
    p.add_argument("--eps-b", type=float, default=10.0)
    p.add_argument("--screening-length-nm", type=float, default=0.0)
    p.add_argument("--jitter", action="append", default=[], metavar="NAME=STD",
                   help="per-loop Gaussian noise on eps_b, dx_reduced or screening_length_nm: "
                        "its standard deviation in the units of the parameter, e.g. "
                        "--jitter dx_reduced=0.01 (repeatable)")
    p.add_argument("--jitter-seed", type=int, default=None,
                   help="seed of the per-loop noise (default: --seed)")
    p.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    p.add_argument("--batch-size", type=int, default=64, help="tips simulated together")
    p.add_argument("--workers", type=int, default=1,
                   help="processes that simulate batches at the same time (default 1)")
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args(argv)
    jitter = {}
    for item in a.jitter:
        k, v = item.split("=")
        jitter[k] = float(v)
    ds.generate_dataset(
        a.out, seed=a.seed, grid=a.grid, upsample=a.upsample, scan_size_nm=a.scan_size_nm,
        domain_size=a.domain_size, a_width=a.a_width, thickness_nm=a.thickness_nm, nz=a.nz,
        misfit_strain=a.misfit, window=a.window, v_max=a.vmax, n_quarter=a.n_quarter,
        n_on=a.n_on,
        n_off=a.n_off, n_relax=a.n_relax, radius_nm=a.tip_radius_nm, dx_reduced=a.dx_reduced,
        eps_b=a.eps_b, screening_length_nm=a.screening_length_nm, backend=a.backend,
        batch_size=a.batch_size, jitter=jitter or None, jitter_seed=a.jitter_seed,
        workers=a.workers)
    print(f"wrote {a.out}")
    if not a.no_figure:
        print(f"wrote {ds.plot_dataset(a.out)}")


def _bulk2d(argv):
    from .bulk2d import run_bulk_loop
    p = argparse.ArgumentParser(prog="pfmphase bulk2d",
                                description="2-D bulk P-E loop of PbTiO3 (takes minutes).")
    p.add_argument("--out", default="pto_bulk2d", help="output prefix")
    p.add_argument("--n", type=int, default=128, help="grid points per side")
    p.add_argument("--e-max", type=float, default=0.5, help="peak field in units of E0")
    p.add_argument("--n-hold", type=int, default=100, help="time steps per field value")
    a = p.parse_args(argv)
    res = run_bulk_loop(n=a.n, e_max=a.e_max, n_hold=a.n_hold, out_prefix=a.out)
    print("coercive fields (kV/cm):", [f"{e:+.0f}" for e in res["coercive_kV_cm"]])
    print(f"remanent polarization: {res['remanent_C_m2']:.3f} C/m^2")
    print(f"wrote {a.out}_hysteresis.png, {a.out}_hysteresis.csv, {a.out}_domains.png")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    commands = {
        "synth": "write a synthetic vertical-PFM scan (.npz) with a known answer",
        "convert": "convert PFM amplitude and phase images into a domain map",
        "sspfm": "simulate SS-PFM loops on a converted domain map",
        "fit": "fit model parameters to measured SS-PFM loops (Bayesian optimization)",
        "dataset": "generate a synthetic dataset: PFM maps, P3 and loops on a grid",
        "bulk2d": "2-D bulk polarization-switching loop",
    }
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: pfmphase <command> [options]\n\ncommands:")
        for k, v in commands.items():
            print(f"  {k:8s} {v}")
        print("\nRun `pfmphase <command> --help` for the options of a command.")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "synth":
        from .synthetic import main as m
        m(rest)
    elif cmd == "convert":
        from .convert import main as m
        m(rest)
    elif cmd == "sspfm":
        _sspfm(rest)
    elif cmd == "fit":
        _fit(rest)
    elif cmd == "dataset":
        _dataset(rest)
    elif cmd == "bulk2d":
        _bulk2d(rest)
    else:
        print(f"unknown command '{cmd}'; run `pfmphase --help`")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
