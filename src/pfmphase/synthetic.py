#!/usr/bin/env python3
"""
Generate a synthetic vertical-PFM scan with a known domain structure, for
testing the converter and the simulations.

The ground truth has irregular c+/c- domains plus a few a-domain stripes along
x and y. The "measurement" adds tip blur, an arbitrary phase offset, a complex
background (electrostatic-like offset) and noise.

    pfmphase synth synthetic_pfm.npz
    pfmphase convert synthetic_pfm.npz --scan-size-nm 2000 --up-phase 180

The file also contains the array `truth` (same label codes as the converter).
"""
import sys

import numpy as np
from scipy import ndimage as ndi

C_DOWN, C_UP, A_X, A_Y = 0, 1, 2, 3


def make(n=256, seed=3, blur_px=2.0, phase_offset_deg=160.0, background=0.15,
         background_phase_deg=40.0, noise=0.08, amp_pm=50.0, a_width=20,
         domain_size=14.0 / 256.0):
    """Return (amplitude, phase in degrees, truth labels) of an n x n scan.

    a_width     : width of the a-domain stripes, in pixels of a 256-pixel
                  image (it scales with n; the four stripes are 0.9 to 1.2
                  times this wide). Use 0 for no a-domains.
    domain_size : length scale of the c+/c- pattern as a fraction of the
                  image size. The pattern is periodic.
    blur_px     : tip resolution (Gaussian sigma) in pixels.
    """
    rng = np.random.default_rng(seed)
    c = ndi.gaussian_filter(rng.standard_normal((n, n)), domain_size * n, mode="wrap") > 0
    truth = np.where(c, C_UP, C_DOWN).astype(np.uint8)
    # a-stripes: (centre, relative width, start, end, label), in units of a
    # 256-pixel image. A stripe running along y has its polarization along x,
    # and vice versa.
    f = n / 256.0
    if a_width > 0:
        for centre, rel, lo, hi, lab in ((60, 1.0, 20, 200, A_X), (180, 1.2, 60, 250, A_X),
                                         (100, 1.0, 90, 160, A_Y), (220, 0.9, 30, 140, A_Y)):
            h = 0.5 * rel * a_width
            band = slice(int(round((centre - h) * f)), int(round((centre + h) * f)))
            run = slice(int(round(lo * f)), int(round(hi * f)))
            if lab == A_X:
                truth[run, band] = A_X
            else:
                truth[band, run] = A_Y

    d = np.select([truth == C_UP, truth == C_DOWN], [1.0, -1.0], 0.0)
    d = ndi.gaussian_filter(d, blur_px)
    z = (d * np.exp(1j * np.deg2rad(phase_offset_deg))
         + background * np.exp(1j * np.deg2rad(background_phase_deg))
         + noise * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))))
    amplitude = amp_pm * np.abs(z)
    phase = np.rad2deg(np.angle(z))            # degrees in (-180, 180]
    return amplitude, phase, truth


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0] if argv else "synthetic_pfm.npz"
    amplitude, phase, truth = make()
    np.savez_compressed(out, amplitude=amplitude, phase=phase, truth=truth)
    print(f"wrote {out}: amplitude and phase {amplitude.shape}, phase in degrees")


if __name__ == "__main__":
    main()
