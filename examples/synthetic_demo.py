#!/usr/bin/env python3
"""End-to-end example on a synthetic PFM scan.

1. make a synthetic vertical-PFM scan (amplitude + phase) with a known answer
2. convert it to a domain map on a 128 x 128 grid
3. simulate SS-PFM loops at five contrasting tip positions
4. write the figures and the numerical results

Takes about three minutes on a laptop CPU. With a GPU and CuPy installed,
set BACKEND = "cupy".
"""
import numpy as np

from pfmphase import sspfm
from pfmphase.convert import convert, qc_figure
from pfmphase.synthetic import make

BACKEND = "numpy"
SCAN_NM = 2000.0

# 1-2. synthetic scan -> domain map -------------------------------------------
amplitude, phase, truth = make()
res = convert(amplitude, phase, up_phase_deg=180.0, grid=128,
              scan_size_nm=(SCAN_NM, SCAN_NM))
qc_figure("demo_conversion.png", amplitude, res["pha_rad"], res["response_smoothed"],
          res["response_info"], res["labels_native"], res["P1"], res["P2"], res["P3"],
          res["labels"], (SCAN_NM, SCAN_NM), 0.0)
domains = dict(P1=res["P1"], P2=res["P2"], P3=res["P3"], labels=res["labels"],
               dx_nm=float(np.mean(res["dx_nm"])),
               amplitude=amplitude, phase_deg=np.rad2deg(res["pha_rad"]) % 360)
print("area fractions:", {k: round(v, 3) for k, v in res["area_fractions"].items()})

# 3. SS-PFM loops ----------------------------------------------------------------
points = [(56, 40),    # 1: middle of an up domain
          (108, 58),   # 2: middle of a down domain
          (12, 60),    # 3: on a 180-degree wall
          (40, 44),    # 4: next to an a-domain stripe
          (30, 44)]    # 5: on the a-domain stripe
result, model = sspfm.sspfm_on_domains(
    domains, points,
    thickness_nm=30.0, nz=8,          # film
    v_max=26.0, radius_nm=30.0,       # tip
    window=(32, 32),                  # box simulated around each tip
    n_quarter=6, n_on=150, n_off=150, # pulse sequence
    backend=BACKEND,
    progress=lambda i, n: print(f"\r  pulse {i}/{n}", end="", flush=True))
print()

# 4. output ----------------------------------------------------------------------
sspfm.save_result("demo_sspfm.npz", result)
sspfm.plot_result("demo_sspfm.png", result, domains)
print(" point  switched    Vc-     Vc+   imprint")
for i, loop in enumerate(result.loops, 1):
    print(f"  {i:3d}   {str(loop['switched']):5s}  {loop['v_c_neg']:7.2f} "
          f"{loop['v_c_pos']:7.2f} {loop['imprint']:7.2f}")
print("wrote demo_conversion.png, demo_sspfm.png, demo_sspfm.npz")
