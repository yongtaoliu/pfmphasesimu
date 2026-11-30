# pfmphase

Phase-field simulation of ferroelectric polarization switching, starting from
vertical-PFM amplitude and phase images.

The package has six parts:

| Part | Module | What it does |
|---|---|---|
| Converter | `pfmphase.convert` | PFM amplitude + phase (`.npz`) → domain map (c+, c−, a-domains) |
| Film model | `pfmphase.film` | 3-D thin-film phase-field model (Landau, gradient, elastic, electrostatic) |
| SS-PFM | `pfmphase.sspfm` | Local hysteresis loops under a biased tip, batched over tip positions |
| Fitting | `pfmphase.fit`, `pfmphase.bo` | Bayesian optimization of uniform model parameters against measured loops |
| Datasets | `pfmphase.dataset` | Synthetic datasets: PFM maps, P3 and a simulated loop at every point of a loop grid |
| Bulk demo | `pfmphase.bulk2d` | 2-D bulk P–E loop by 180° wall motion |

Material parameters are for PbTiO3 (`pfmphase.materials.pbtio3`). They were
entered from memory of Haun et al. (1987) and Li et al. (2002); check them
against the papers before publishing results.

## Install

```
pip install -e .            # numpy, scipy, matplotlib
pip install -e ".[test]"    # plus pytest
pytest                      # 28 tests, about 30 seconds
```

## Quick start

Command line:

```
pfmphase synth synthetic_pfm.npz                       # or use your own scan
pfmphase convert synthetic_pfm.npz --scan-size-nm 2000 --up-phase 180 --grid 128
pfmphase sspfm synthetic_pfm_domains.npz --thickness-nm 30 --nz 8 --vmax 26 \
         --n-quarter 6 --points "56,40;108,58;12,60;36,44;30,44"
pfmphase fit synthetic_pfm_domains.npz measured_loops.npz --thickness-nm 30
pfmphase dataset dataset_1.npz --seed 1                # PFM maps + a loop at every grid point
```

Python: start with the notebooks in `examples/`. All are saved with their
outputs, so they can be read without running them.

| Notebook | Content |
|---|---|
| `pfmphase_tutorial.ipynb` | the whole package step by step: conversion, the film model, loops, model parameters, fitting with the optimization process, datasets, the bulk loop (about 6 minutes) |
| `pfmphase_center_loop.ipynb` | a ready-to-use workflow: amplitude and phase images, or a P3 image, in; the loop at the centre of the image out; optionally a Bayesian-optimization fit to a measured loop there (about 4 minutes) |
| `pfmphase_map_loops.ipynb` | amplitude and phase maps in; loops on a regular grid of tip positions over the scan out, with maps of coercive bias, imprint and width, and CSV tables (about 4 minutes) |
| `pfmphase_datasets.ipynb` | how the datasets in `examples/datasets/` were generated: the settings, the pipeline step by step, a check of recomputed loops against the stored ones, how to read and extend them, and the 64 × 64-loop version of dataset B with a small per-loop noise on the model parameters (about a minute with the files present) |
| `pfmphase_optimize_parameters.ipynb` | a test of the parameter search: loops taken at random from a dataset are the ground truth, loops are simulated from its images, and Bayesian optimization looks for the `eps_b`, `dx_reduced` and `screening_length_nm` that reproduce them, starting from wrong values (about 10 minutes on 12 or more CPU cores) |

Scripts: `examples/synthetic_demo.py` (conversion and loops) and
`examples/fit_demo.py` (fitting).

Your own data: an `.npz` with two 2-D arrays of the same shape. Keys whose
names contain "amp" and "pha" are found automatically. Run
`pfmphase <command> --help` for all options.

## The converter

1. The complex response A·exp(iφ) forms two clusters, one per c-domain
   polarity. A principal-axis fit finds the line through them, removes the
   instrument background (their midpoint) and gives a normalized signed
   response r (+1 up, −1 down, ~0 no out-of-plane response).
2. c+/c− domains are the sign of r.
3. a-domain candidates are regions with |r| below a threshold that are wider
   than a 180° wall appears in the image.
4. The a-domain axis follows from the stripe direction relative to the crystal
   axes. Regions that are not stripe-like are labelled "unknown".

Output: `<name>_domains.npz` (P1, P2, P3 in units of Ps, `labels`, `dx_nm`,
and the input `amplitude` and `phase_deg`) and `<name>_domains_qc.png` for
checking by eye.

A single elongated stripe gets its axis from its overall shape. Where stripes
of both directions touch or cross, the local direction is used and the
junction itself is usually left "unknown".

Settings you must supply: `--up-phase` (which phase is polarization up; it
depends on the instrument) and `--crystal-angle` (angle of [100] from the
image x axis).

Vertical PFM cannot give the sign of the in-plane polarization in an
a-domain, and misses a-domains narrower than the tip resolution.

Other entry points in `pfmphase.convert`:

* `load_image(path)` reads one map from `.npy`, `.npz`, `.txt`/`.csv` or an
  image file (grey levels; `value_range` says what black and white stand
  for). Use numeric files when you can: a colour-mapped picture cannot be
  turned back into data reliably.
* `convert_p3(p3)` builds the domain map from a signed P3 map instead of
  amplitude and phase.
* `as_domains(result)` packs either result into the dict the simulation
  functions take.

## The film model

`FilmModel((nz, ny, nx), dx_nm, thickness_nm, misfit_strain=...)`

* Periodic in the plane, thickness along z. Arrays are `P[c, ..., z, y, x]`;
  any number of leading batch dimensions is allowed.
* Electrostatics: bottom electrode grounded, prescribed potential on the top
  surface (zero = fully screened surface, constant = top electrode, localized
  = tip).
* Elasticity: in-plane average strain fixed to the misfit strain, top surface
  traction-free, zero displacement at the bottom (rigid substrate).
* Spectral in the plane, linear finite elements through the thickness. The
  forces are the exact gradient of the discrete energy (tested).

### Units and the stretching of the model

The model runs in reduced units (see `pfmphase/materials.py`). The intrinsic
length l0 is about 1 nm and a 180° wall is about 0.5 l0 wide, far below a PFM
pixel. `dx_reduced` sets the grid spacing in units of l0, and one reduced
length unit is mapped onto `dx_nm / dx_reduced` nanometres.

* Electric fields in V/m are preserved, so a tip bias in volts gives the
  right field for the real film thickness.
* Domain-wall energies are too large by the stretching factor
  (`model.length_unit_nm`, for example 31 for 15.6 nm pixels).
* `dx_reduced = 0.5` (default): walls are about two grid points wide and are
  pinned by the grid below a threshold field. This numerical pinning stands
  in for lattice and defect pinning, and keeps written domains stable.
* `dx_reduced = 0.25`: walls move freely; a domain written by the tip shrinks
  away once the bias is removed, and loops come out one-sided.

## SS-PFM loops

`sspfm.sspfm_on_domains(domains, points, thickness_nm, v_max, ...)` or
`pfmphase sspfm`.

* The tip is a potential profile on the top surface (Lorentzian by default,
  half width = tip radius).
* Bias sequence: 0 → +Vmax → −Vmax → +Vmax in `5 * n_quarter` pulses, or any
  sequence you pass as `bias=` (to reproduce a measured waveform). Each pulse
  is `n_on` time steps with the bias on and `n_off` steps with it off.
* Readout after each phase gives on-field and off-field loops. The readout is
  a weighted average of P3 under the tip (a proxy for the piezoresponse, not
  a computed surface displacement).
* A positive tip bias favours polarization down.
* Loop parameters (`result.loops`): coercive biases, imprint, width, area,
  from the last closed cycle of the off-field loop.
* `window=(wy, wx)` simulates a box cut out around each tip, so the cost does
  not depend on the image size. All tip positions run together as one batch.
* `workers=8` divides the tip positions over 8 processes. The loops are the
  same as with one process.
* a-domains (`a_domains=`): `"dead"` (default) holds them at P = 0 as
  non-switching regions; `"frozen"` holds the converter's in-plane
  polarization; `"free"` lets them evolve.

### Surface screening and noise

`screening_length_nm` (default 0 = perfectly screened surface) puts a
charge-free gap of that thickness between the film surface and the plane
where the potential is applied, which leaves a residual depolarizing field.
Values are small: 0.01 nm already gives a field of a few tenths of E0 in a
30 nm film. `noise` adds Langevin noise for thermally assisted nucleation.

### GPU

`backend="cupy"` (or `--backend cupy`) runs the same code on a GPU through
CuPy. This path has not been run: it was written against the numpy-compatible
CuPy API without a GPU to test on. For small boxes (around 20 × 20 × 12) a GPU
only pays off when many tip positions are batched.

## Fitting model parameters to measured loops

`pfmphase fit domains.npz measured.npz --thickness-nm ...` or
`fit.fit_parameters(fit.LoopObjective(...), fit.space(...))`.

Fitted parameters (all uniform over the film; none is an experimental
setting, and no bias scale is fitted):

| Name | Meaning | Default range | Fitted by default |
|---|---|---|---|
| `t_on` | pulse length in reduced time = pulse duration × α0 × L, i.e. the kinetic coefficient L | 0.5–16 (log) | yes |
| `dx_reduced` | wall width in grid points: wall energy and pinning (same knob as the gradient coefficient) | 0.25–0.8 | yes |
| `eps_b` | background permittivity | 5–100 (log) | yes |
| `noise` | Langevin noise amplitude | 0–0.05 | `--fit-noise` |
| `screening_length_nm` | surface screening length | 0–0.03 nm | `--fit-screening` |

Change a range with `--range t_on=1,8`; hold a parameter with `--fix eps_b=10`.
The ranges are starting suggestions, not validated values.

Measured data file (`.npz`):

| Array | Shape | Content |
|---|---|---|
| `bias` | (n,) | pulse biases in volts, in the order applied |
| `response` | (B, n) | off-field response of B loops, any units |
| `points_px` | (B, 2) | tip positions (x, y) in grid points of the domain map (or `points_nm`) |
| `response_on` | (B, n) | optional on-field response |

How it works:

* Each evaluation simulates the loops at the training positions with the
  measured bias sequence, as one batch.
* One global scale and offset map the simulated response onto the measured
  units by least squares (either sign, so the sign convention of the data
  does not matter).
* Loss = RMS residual / standard deviation of the measured data. 1 means no
  better than a flat line; a failed run gets 2.
* The optimizer is a small built-in Gaussian-process / expected-improvement
  routine (`pfmphase.bo`), with no extra dependencies.
* `--off-ratio` is the ratio of your bias-off and bias-on times.
* A fraction of the loops (`--holdout`, default 0.25) is kept out of the fit
  and scored afterwards with the scale and offset from the fit.
* Every evaluation is written to `<out>_history.json`; rerunning the same
  command continues from it.
* `fit.plot_optimization(path, result)` draws the optimization process: the
  loss of each evaluation in order, the sampled points over the final
  surrogate model, and the loss against each parameter.
* `fit.fit_parameters(..., start=dict(...))` evaluates a first guess of the
  parameters before the initial design.

Things to keep in mind:

* `dx_reduced` and `t_on` both change the loop width, so loops from a single
  waveform may not determine them separately. Loops at two pulse durations or
  two bias amplitudes help.
* The loss is not smooth: loops switch or do not switch, so small parameter
  changes can move it in steps. Expect the optimizer to need more evaluations
  than for a smooth function.
* A low `eps_b` needs a smaller time step, so those evaluations take longer.
* A good fit on the training loops proves little. Look at the held-out loss.

## Generating datasets

`pfmphase dataset out.npz --seed 1` or `dataset.generate_dataset(...)` writes
one self-contained dataset. As in an experiment, the loops are taken on a
grid that is coarser than the image: the maps have `grid × upsample` pixels
per side (N), and one loop is simulated at the centre of every
`upsample × upsample` block (G = grid points per side).

| Array | Shape | Content |
|---|---|---|
| `amplitude`, `phase_deg` | (N, N) | synthetic vertical-PFM images |
| `P3_map`, `labels` | (N, N) | polarization (units of Ps) and domain labels reconstructed from the images |
| `labels_true` | (N, N) | the structure the images were made from |
| `amplitude_grid`, `phase_deg_grid`, `P3`, `P3_true` | (G, G) | the same, averaged onto the loop grid |
| `points_px` | (G, G, 2) | tip position (x, y) of each loop, in map pixels |
| `bias`, `cycle_start` | (n,) | pulse biases in volts, 0 → +Vmax → −Vmax → +Vmax, and where the closed cycle starts |
| `loops_off`, `loops_on` | (G, G, n) | piezoresponse proxy for the tip at loop-grid point [y, x] |
| `vc_pos`, `vc_neg`, `imprint`, `width`, `area`, `switched`, ... | (G, G) | loop parameters of the closed cycle |
| `eps_b`, `dx_reduced`, `screening_length_nm` | (G, G) | only with `jitter`: the model parameters used for each loop |
| `meta` | | JSON string with every setting |

* Options set the domain pattern (`--seed`, `--domain-size`, `--a-width`),
  the film, the pulse sequence and the model parameters.
* Each loop is simulated in a window cut from the map around the tip
  (`--window`, default 32 pixels).
* The loops run in batches and the file is rewritten after each batch, so
  repeating the command continues an interrupted run.
* `<out>.png` gives an overview: the maps, coercive-bias and imprint maps,
  and the loops.
* Cost: the default (16 × 16 loops, 32 × 32 × 4 windows, 20 pulses) takes
  about 30 minutes on one CPU core. It grows in proportion to the number of
  loops, the window volume and the number of time steps; this is the job the
  GPU backend is meant for.
* `--workers 8` (or `workers=8`) simulates the batches in 8 processes at the
  same time. The result does not depend on the number of processes.

**Per-loop parameter noise.** By default every loop of a dataset is simulated
with the same model parameters. `jitter` gives `eps_b`, `dx_reduced` and
`screening_length_nm` a small random deviation at each loop, so that the
dataset keeps one nominal value of each but no two loops have exactly the
same parameters:

```
pfmphase dataset b64.npz --seed 2 --a-width 40 --grid 64 --upsample 1 --workers 18 \
         --jitter eps_b=0.5 --jitter dx_reduced=0.01 --jitter screening_length_nm=0.002
```

```python
dataset.generate_dataset("b64.npz", seed=2, a_width=40.0, grid=64, upsample=1, workers=18,
                         jitter=dict(eps_b=0.5, dx_reduced=0.01, screening_length_nm=0.002))
```

* Each number is the standard deviation of a Gaussian noise, in the units of
  the parameter. Deviations beyond three standard deviations are drawn again.
* The screening length cannot be negative, so it is reflected at zero: around
  a nominal value of 0 it is the absolute value of the noise.
* The values used for each loop are stored in the file as arrays `eps_b`,
  `dx_reduced` and `screening_length_nm` on the loop grid.
* The noise is fixed by `jitter_seed` (default: `seed`), so a run can be
  repeated or continued.
* All loops share the time step of the nominal parameters, so a pulse has the
  same length for every loop.
* With jitter every loop needs a model of its own, so the loops are simulated
  one at a time instead of as a batch. The cost per loop is about the same;
  use `workers`.
* `dx_reduced` has by far the largest effect on a loop, `eps_b` the smallest.

`examples/datasets/dataset_B_with_a_domains_64x64.npz` was made with the
settings above: the images of dataset B with a loop at every map pixel.

**Your own images.** `dataset.loops_from_images(path, amplitude, phase,
scan_size_nm=..., grid=8, ...)` does the same for a real scan: it converts
the images and simulates one loop at every point of a loop grid spread over
them. The file has the same layout (without the "true" arrays), it resumes in
the same way, and `plot_dataset` works on it.

Two things decide whether a dataset is informative:

* **The window must be large compared with the tip radius** (about 16 radii
  at the default bias). In a small window the far field of the Lorentzian tip
  sweeps every wall out during the first pulses, and all later loops are the
  same.
* **Domains must be large compared with the wall width** (many pixels
  across). On a map of only 20 × 20 pixels the domains are a few wall widths
  wide and collapse as soon as the tip disturbs them.

The datasets are model output on synthetic images, with all the limitations
listed below.

## What the results do and do not mean

* **Bias values are not quantitative.** Nucleation in the model is intrinsic
  (no defects, no thermal activation) and wall energies are inflated by the
  stretching, so coercive biases come out higher than measured ones. Calibrate
  the bias scale against one measured loop and read the rest as relative.
* **Location dependence comes from the domain structure only.** Defects and
  pinning sites that the PFM image does not show are not in the model.
* **a-domains are not stable in this model.** An isolated a-domain turns into
  a c-domain within the first few hundred steps for misfit strains up to at
  least +0.3 %, also when started as a 45° plate with head-to-tail walls.
  That is why they are held fixed by default.
* **Small boxes.** The Lorentzian tip has long tails; in a small window it
  adds a nearly uniform field, and at high bias the whole window can switch.
  Use a window of about ten tip radii or more, or `profile="gaussian"`.
* **Image edges.** Windows that extend past the image repeat the edge values.
  With `window=None` the whole image is treated as periodic.
* **Time is in reduced units.** The kinetic coefficient is not set, so pulse
  lengths are in time steps, not seconds.

## Bulk demo

`pfmphase bulk2d` reproduces a P–E loop of bulk PbTiO3 by sideways motion of
180° walls (coercive field about 380 kV/cm with the default sweep rate, which
is rate dependent). About four minutes.
