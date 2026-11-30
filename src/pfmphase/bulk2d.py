"""2-D bulk phase-field simulation of polarization switching (P-E loop).

Polarization P = (P1, P2) in the x1-x2 plane of a periodic, macroscopically
stress-free crystal, with a uniform field applied along x2. Semi-implicit
Fourier spectral method. Arrays are indexed [x1, x2].

A defect-free periodic crystal only switches at the intrinsic coercive field
(about 1.2 E0 for PbTiO3), and an isolated reversed nucleus is suppressed by
its own depolarization field. Two narrow stripes parallel to x2 with a
built-in field (+x2 in one, -x2 in the other) therefore act as pre-existing
180-degree domain seeds, so that switching proceeds by sideways wall motion.
Set e_seed = 0 for the intrinsic limit.

The coercive field of the resulting loop depends on the sweep rate
(n_hold) relative to the wall mobility; it is not a material prediction.
"""
import numpy as np

from .materials import pbtio3


def run_bulk_loop(n=128, dx=0.2, e_max=0.5, n_relax=2500, n_field=50, n_hold=100,
                  dt=0.02, noise=0.02, w_seed=0.8, e_seed=2.0, material=None,
                  seed=1, out_prefix=None, verbose=True):
    """Simulate a P-E loop. Fields in units of E0, lengths in l0.

    Returns a dict with E (reduced), P2 (reduced), E_kV_cm, P2_C_m2,
    coercive fields (kV/cm), remanent polarization (C/m^2) and snapshots.
    If out_prefix is given, writes <prefix>_hysteresis.png/.csv and
    <prefix>_domains.png.
    """
    mat = material or pbtio3()
    r = mat.reduced()
    A1, A11, A12, A111, A112 = r["A1"], r["A11"], r["A12"], r["A111"], r["A112"]
    Q11, Q12 = r["Q11"], r["Q12"]
    Q44 = r["Q44"] / 2.0                  # tensor shear: eps12 = Q44 * P1 * P2
    C11, C12, C44 = r["C11"], r["C12"], r["C44"]
    g, kappa = r["g"], r["kappa"]
    E0, P0 = mat.E0, mat.P0
    rng = np.random.default_rng(seed)

    k1 = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    k2 = 2 * np.pi * np.fft.rfftfreq(n, d=dx)
    K1, K2 = np.meshgrid(k1, k2, indexing="ij")
    ksq = K1**2 + K2**2
    ks = np.sqrt(np.where(ksq == 0, 1.0, ksq))
    n1, n2 = K1 / ks, K2 / ks
    a_op = 1.0 + dt * g * ksq
    b_op = dt * kappa * (ksq > 0)
    sm = b_op / (a_op + b_op)
    D11 = C11 * K1**2 + C44 * K2**2
    D22 = C11 * K2**2 + C44 * K1**2
    D12 = (C12 + C44) * K1 * K2
    det = D11 * D22 - D12**2
    det[0, 0] = 1.0
    G11, G22, G12 = D22 / det, D11 / det, -D12 / det
    G11[0, 0] = G22[0, 0] = G12[0, 0] = 0.0

    x = np.arange(n) * dx
    X1 = np.meshgrid(x, x, indexing="ij")[0]
    L = n * dx

    def stripe(xc):
        d = np.abs((X1 - xc + L / 2) % L - L / 2)
        return 0.5 * (1 - np.tanh((d - w_seed) / dx))
    Ed2 = e_seed * (stripe(0.25 * L) - stripe(0.75 * L))

    fft = np.fft.rfft2

    def ifft(a):
        return np.fft.irfft2(a, s=(n, n))

    def elastic(P1, P2):
        e11 = Q11 * P1**2 + Q12 * P2**2
        e22 = Q11 * P2**2 + Q12 * P1**2
        e33 = Q12 * (P1**2 + P2**2)
        e12 = Q44 * P1 * P2
        s11 = C11 * e11 + C12 * (e22 + e33)
        s22 = C11 * e22 + C12 * (e11 + e33)
        s12 = 2 * C44 * e12
        s11k, s22k, s12k = fft(s11), fft(s22), fft(s12)
        t1, t2 = K1 * s11k + K2 * s12k, K1 * s12k + K2 * s22k
        u1 = -1j * (G11 * t1 + G12 * t2)
        u2 = -1j * (G12 * t1 + G22 * t2)
        x11 = ifft(1j * K1 * u1) + e11.mean() - e11
        x22 = ifft(1j * K2 * u2) + e22.mean() - e22
        x33 = e33.mean() - e33
        x12 = ifft(0.5j * (K2 * u1 + K1 * u2)) + e12.mean() - e12
        g11 = C11 * x11 + C12 * (x22 + x33)
        g22 = C11 * x22 + C12 * (x11 + x33)
        g33 = C11 * x33 + C12 * (x11 + x22)
        g12 = 2 * C44 * x12
        return (2 * P1 * (Q11 * g11 + Q12 * (g22 + g33)) + 2 * Q44 * P2 * g12,
                2 * P2 * (Q11 * g22 + Q12 * (g11 + g33)) + 2 * Q44 * P1 * g12)

    def landau(P1, P2):
        return (-(2 * A1 * P1 + 4 * A11 * P1**3 + 2 * A12 * P1 * P2**2 + 6 * A111 * P1**5
                  + A112 * (4 * P1**3 * P2**2 + 2 * P1 * P2**4)),
                -(2 * A1 * P2 + 4 * A11 * P2**3 + 2 * A12 * P2 * P1**2 + 6 * A111 * P2**5
                  + A112 * (4 * P2**3 * P1**2 + 2 * P2 * P1**4)))

    def step(P1, P2, e_ext):
        l1, l2 = landau(P1, P2)
        m1, m2 = elastic(P1, P2)
        sq = noise * np.sqrt(dt)
        r1 = P1 + dt * (l1 + m1) + sq * rng.standard_normal(P1.shape)
        r2 = P2 + dt * (l2 + m2 + Ed2 + e_ext) + sq * rng.standard_normal(P2.shape)
        r1k, r2k = fft(r1), fft(r2)
        nd = n1 * r1k + n2 * r2k
        return ifft((r1k - sm * n1 * nd) / a_op), ifft((r2k - sm * n2 * nd) / a_op)

    P1 = 0.01 * rng.standard_normal((n, n))
    P2 = 0.01 * rng.standard_normal((n, n))
    for _ in range(n_relax):
        P1, P2 = step(P1, P2, 0.0)
    snaps = [(P1.copy(), P2.copy(), "E = 0 (start)")]
    sched = np.concatenate([np.linspace(0, e_max, n_field + 1),
                            np.linspace(e_max, -e_max, 2 * n_field + 1)[1:],
                            np.linspace(-e_max, e_max, 2 * n_field + 1)[1:]])
    want = {n_field: "+E_max", 2 * n_field: "E = 0 (remanent)", 3 * n_field: "-E_max"}
    Eh, Ph = [], []
    prev = P2.mean()
    for i, e in enumerate(sched):
        for _ in range(n_hold):
            P1, P2 = step(P1, P2, e)
        Eh.append(e)
        Ph.append(P2.mean())
        if i in want:
            snaps.append((P1.copy(), P2.copy(), want[i]))
        if n_field < i < 3 * n_field and prev > 0 >= P2.mean():
            snaps.append((P1.copy(), P2.copy(), f"switching, E = {e * E0 / 1e5:.0f} kV/cm"))
        prev = P2.mean()
        if verbose and i % 50 == 0:
            print(f"  field step {i}/{len(sched)}  E* = {e:+.3f}  <P2*> = {P2.mean():+.3f}")
    Eh, Ph = np.array(Eh), np.array(Ph)
    El, Pl = Eh[n_field:], Ph[n_field:]
    zc = np.where(np.sign(Pl[:-1]) != np.sign(Pl[1:]))[0]
    Ec = [float((El[j] - Pl[j] * (El[j + 1] - El[j]) / (Pl[j + 1] - Pl[j])) * E0 / 1e5) for j in zc]
    Pr = float(np.interp(0.0, El[:2 * n_field + 1][::-1], Pl[:2 * n_field + 1][::-1]) * P0)
    res = dict(E=Eh, P2=Ph, E_kV_cm=Eh * E0 / 1e5, P2_C_m2=Ph * P0, n_field=n_field,
               coercive_kV_cm=Ec, remanent_C_m2=Pr, snapshots=snaps,
               box_nm=n * dx * mat.l0 * 1e9)
    if out_prefix:
        _plots(res, out_prefix, n, dx, mat)
    return res


def _plots(res, prefix, n, dx, mat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nf = res["n_field"]
    np.savetxt(prefix + "_hysteresis.csv",
               np.column_stack([res["E_kV_cm"], res["P2_C_m2"], res["E"], res["P2"]]),
               delimiter=",", header="E_kV_per_cm,P2_C_per_m2,E_reduced,P2_reduced", comments="")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(res["E_kV_cm"][:nf + 1], res["P2_C_m2"][:nf + 1], "--", color="0.5", label="initial poling")
    ax.plot(res["E_kV_cm"][nf:], res["P2_C_m2"][nf:], "-", color="C3", lw=1.8, label="loop")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Applied field E$_2$ (kV/cm)"); ax.set_ylabel(r"$\langle P_2\rangle$ (C/m$^2$)")
    ax.set_title(f"{mat.name} P-E loop (2-D bulk phase field)")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(prefix + "_hysteresis.png", dpi=150); plt.close(fig)

    snaps = res["snapshots"]
    fig, axes = plt.subplots(1, len(snaps), figsize=(3.6 * len(snaps), 3.9))
    Lnm = res["box_nm"]
    for ax, (p1, p2, title) in zip(np.atleast_1d(axes), snaps):
        ang = np.arctan2(p2, p1)
        mag = np.clip(np.hypot(p1, p2), 0, 1)
        rgb = matplotlib.colors.hsv_to_rgb(
            np.stack([(ang + np.pi) / (2 * np.pi), np.ones_like(mag), mag], axis=-1))
        ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=[0, Lnm, 0, Lnm])
        s = max(1, n // 16)
        xs = (np.arange(0, n, s) + s / 2) * dx * mat.l0 * 1e9
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        ax.quiver(X, Y, p1[s // 2::s, s // 2::s], p2[s // 2::s, s // 2::s],
                  color="w", scale=22, width=0.006)
        ax.set_title(title, fontsize=10); ax.set_xlabel("x1 (nm)"); ax.set_ylabel("x2 (nm)")
    fig.suptitle("Domain structure (colour = polarization direction)", y=0.99)
    fig.tight_layout(); fig.savefig(prefix + "_domains.png", dpi=150); plt.close(fig)
