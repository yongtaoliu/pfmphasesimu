"""3-D phase-field model of a ferroelectric thin film on a substrate.

Geometry
--------
The film is periodic in the plane (x, y) and has thickness h along z, with
z = 0 the film/bottom-electrode interface and z = h the top surface.

Arrays are indexed [..., z, y, x]. The polarization is stored as one array
P[c, ..., z, y, x] with c = 0, 1, 2 for P1 (along x), P2 (along y) and
P3 (along z, out of the film). Any number of leading batch dimensions
("...") is allowed, so many independent films can be advanced at once.

Physics
-------
    dP/dt = -dF/dP,   F = Landau + gradient + elastic + electrostatic

* Landau: 6th-order polynomial with three polarization components.
* Gradient: isotropic coefficient g; zero-gradient (free) surfaces.
* Electrostatic: Poisson equation with the bottom electrode grounded and a
  prescribed potential on the top surface (0 = perfectly screened surface,
  a constant = top electrode, a localized profile = biased tip).
* Elastic: electrostrictive eigenstrain; mechanical equilibrium with the
  in-plane average strain fixed to the misfit strain, a traction-free top
  surface, and zero displacement at the bottom (rigid substrate).

Numerics
--------
Fourier (spectral) in the plane, linear finite elements along z with the
polarization at element centres and the potential and displacements at the
nodes. Both the potential and the displacement are exact minimizers of the
discrete energy, so the forces are the exact gradient of that energy (this is
checked in the test-suite). Time stepping is explicit for the Landau, elastic
and electrostatic forces and implicit for the gradient term.

Units: everything inside the model is in the reduced units described in
`pfmphase.materials`. One reduced length unit is mapped onto
`dx_nm / dx_reduced` nanometres, see `FilmModel`.
"""
import numpy as np

from .backend import get_backend, to_numpy
from .materials import pbtio3


class _Tridiag:
    """Tridiagonal solver along axis -3, factorized once, for all (ky, kx)."""

    def __init__(self, xp, lower, diag, upper):
        n = diag.shape[0]
        minv, cp = [None] * n, [None] * n
        minv[0] = 1.0 / diag[0]
        cp[0] = upper[0] * minv[0]
        for i in range(1, n):
            minv[i] = 1.0 / (diag[i] - lower[i] * cp[i - 1])
            cp[i] = upper[i] * minv[i]
        self.n, self.xp = n, xp
        self.minv = [xp.asarray(m) for m in minv]
        self.cp = [xp.asarray(c) for c in cp]
        self.lower = [xp.asarray(lower[i]) for i in range(n)]

    def solve(self, d):
        n, y = self.n, [None] * self.n
        y[0] = d[..., 0, :, :] * self.minv[0]
        for i in range(1, n):
            y[i] = (d[..., i, :, :] - self.lower[i] * y[i - 1]) * self.minv[i]
        for i in range(n - 2, -1, -1):
            y[i] = y[i] - self.cp[i] * y[i + 1]
        return self.xp.stack(y, axis=-3)


def stable_dt(material, elastic=True):
    """Default reduced time step: the explicit stability limit of the
    electrostatic, Landau and elastic terms, with a safety margin."""
    return 1.4 / (material.kappa + 16.0 + (6.0 if elastic else 0.0))


class FilmModel:
    """Thin-film phase-field model.

    Parameters
    ----------
    shape : (nz, ny, nx)
        Grid points through the thickness and in the plane. nz >= 2.
    dx_nm : float
        Physical in-plane grid spacing in nanometres (the PFM pixel size
        after resampling).
    thickness_nm : float
        Film thickness in nanometres.
    material : Material, optional
        Defaults to PbTiO3 at 25 C.
    misfit_strain : float
        In-plane strain imposed by the substrate, relative to the cubic
        reference state (negative = compressive).
    dx_reduced : float
        In-plane grid spacing in units of the model's intrinsic length l0
        (about 1 nm for PbTiO3). Because dx_nm is usually far larger than
        dx_reduced * l0, the model is stretched: one reduced length unit
        represents dx_nm / dx_reduced nm. Electric fields (V/m) are preserved
        by the stretching; domain-wall energies are not (they are too large
        by the stretching factor).
        The domain wall is about 0.5 l0 wide, so this parameter also sets how
        well the wall is resolved:
          0.5  (default) about two grid points per wall. Walls are pinned by
               the grid below a threshold field, which stands in for the
               lattice and defect pinning of a real film and keeps written
               domains stable after the bias is removed.
          0.25 about four grid points per wall. Walls move freely, and a
               domain written by the tip shrinks away at zero bias.
    dt : float, optional
        Reduced time step. Default: chosen from the stability limit.
    elastic : bool
        Include the elastic energy (default True).
    backend : 'numpy' or 'cupy'
    noise : float
        Amplitude of Langevin noise added each step (default 0).
    screening_length_nm : float
        Effective screening length of the top surface. 0 (default) means the
        surface is perfectly screened: its potential is exactly the applied
        one. A positive value puts a charge-free gap of this thickness
        (relative permittivity 1) between the film surface and the plane
        where the potential is applied, which leaves a residual depolarizing
        field. Typical effective values are a small fraction of an angstrom;
        0.01 nm already gives a field of a few tenths of E0 in a 30 nm film.
    """

    def __init__(self, shape, dx_nm, thickness_nm, material=None,
                 misfit_strain=0.0, dx_reduced=0.5, dt=None, elastic=True,
                 backend="numpy", noise=0.0, seed=0, screening_length_nm=0.0):
        nz, ny, nx = (int(s) for s in shape)
        if nz < 2:
            raise ValueError("nz must be at least 2")
        self.xp = xp = get_backend(backend)
        self.backend = backend
        self.material = mat = material or pbtio3()
        self.r = r = mat.reduced()
        self.shape = (nz, ny, nx)
        self.nz, self.ny, self.nx = nz, ny, nx
        self.dx_nm, self.thickness_nm = float(dx_nm), float(thickness_nm)
        self.dz_nm = self.thickness_nm / nz
        self.dx = float(dx_reduced)
        self.dz = self.dx * self.dz_nm / self.dx_nm
        self.length_unit_nm = self.dx_nm / self.dx
        #: volts per reduced unit of potential
        self.volt_unit = mat.E0 * self.length_unit_nm * 1e-9
        self.misfit_strain = float(misfit_strain)
        self.elastic = bool(elastic)
        self.noise = float(noise)
        self._rng = np.random.default_rng(seed)
        self._frozen = self._frozen_P = None
        if dt is None:
            dt = stable_dt(mat, elastic)
        self.dt = float(dt)

        # ---- wave vectors (half spectrum along x) -------------------------
        kx = 2 * np.pi * np.fft.rfftfreq(nx, d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=self.dx)
        KY, KX = np.meshgrid(ky, kx, indexing="ij")
        k2 = KX**2 + KY**2
        # wave vectors for first derivatives: Nyquist modes zeroed
        KXd, KYd = KX.copy(), KY.copy()
        if nx % 2 == 0:
            KXd[:, -1] = 0.0
        if ny % 2 == 0:
            KYd[ny // 2, :] = 0.0
        kd2 = KXd**2 + KYd**2
        self._ikx = xp.asarray(1j * KXd)
        self._iky = xp.asarray(1j * KYd)
        self._k2 = xp.asarray(k2)
        dz = self.dz

        # ---- implicit gradient operator (1 - dt g lap), free surfaces -----
        g = r["g"]
        diag = np.empty((nz,) + k2.shape)
        diag[:] = 1.0 + self.dt * g * (k2 + 2.0 / dz**2)
        diag[0] -= self.dt * g / dz**2
        diag[-1] -= self.dt * g / dz**2
        off = np.full((nz,) + k2.shape, -self.dt * g / dz**2)
        self._grad = _Tridiag(xp, off, diag, off)

        # ---- electrostatics ----------------------------------------------
        # potential at the nodes; node 0 (bottom electrode) is grounded.
        # Perfect screening: the top node is prescribed, nz-1 unknowns.
        # Finite screening length: the top node is unknown too (nz unknowns)
        # and couples to the applied potential through the gap.
        self.screening_length_nm = float(screening_length_nm)
        self._gap = self.screening_length_nm > 0
        nun = nz if self._gap else nz - 1
        a = np.empty((nun,) + k2.shape)
        a[:] = kd2 / 2.0 + 2.0 / dz**2
        c = np.empty((nun,) + k2.shape)
        c[:] = kd2 / 4.0 - 1.0 / dz**2
        if self._gap:
            d = self.screening_length_nm / self.length_unit_nm     # reduced gap
            kk = np.sqrt(k2)
            small = kk * d < 1e-6
            kd_ = np.clip(kk * d, 1e-6, 50.0)
            kcoth = np.where(small, 1.0 / d, kk / np.tanh(kd_))     # k coth(k d)
            kcsch = np.where(small, 1.0 / d, kk / np.sinh(kd_))     # k / sinh(k d)
            beta = 1.0 / (mat.eps_b * dz)                           # eps_gap = 1
            a[-1] = kd2 / 4.0 + 1.0 / dz**2 + beta * kcoth
            self._gap_src = xp.asarray(beta * kcsch)
            self._gap_kcoth, self._gap_kcsch = xp.asarray(kcoth), xp.asarray(kcsch)
            # weights for sums over the half spectrum (Parseval)
            w = np.full(k2.shape, 2.0)
            w[:, 0] = 1.0
            if nx % 2 == 0:
                w[:, -1] = 1.0
            self._kweight = xp.asarray(w)
        self._pois = _Tridiag(xp, c, a, c)
        self._pois_c = xp.asarray(c[0])

        # ---- elasticity: block-tridiagonal factorization ------------------
        if self.elastic:
            self._init_elastic(KXd, KYd)

    # ------------------------------------------------------------------ FFT
    def fft(self, a):
        return self.xp.fft.rfft2(a, axes=(-2, -1))

    def ifft(self, a):
        return self.xp.fft.irfft2(a, s=(self.ny, self.nx), axes=(-2, -1))

    # ------------------------------------------------------------ unit help
    def volts_to_reduced(self, volts):
        return volts / self.volt_unit

    def field_kV_per_cm(self, e_reduced):
        return e_reduced * self.material.E0 / 1e5

    def uniform_state(self, p3=1.0, batch=()):
        """Single-domain state with P3 = p3 (reduced units)."""
        P = self.xp.zeros((3,) + tuple(batch) + self.shape)
        P[2] = p3
        return P

    def state_from_maps(self, P1, P2, P3):
        """Extrude 2-D maps [(batch,) y, x] through the film thickness."""
        xp = self.xp
        maps = [xp.asarray(m, dtype=float) for m in (P1, P2, P3)]
        P = xp.stack(maps, axis=0)                       # (3, ..., y, x)
        P = xp.stack([P] * self.nz, axis=-3)             # (3, ..., z, y, x)
        return P

    # ----------------------------------------------------------- Landau
    def landau_force(self, P):
        r = self.r
        s = P * P
        s1, s2, s3 = s[0], s[1], s[2]

        def comp(p, sa, sb, sc):
            return -(2 * r["A1"] * p + 4 * r["A11"] * p * sa
                     + 2 * r["A12"] * p * (sb + sc) + 6 * r["A111"] * p * sa * sa
                     + r["A112"] * (4 * p * sa * (sb + sc) + 2 * p * (sb * sb + sc * sc))
                     + 2 * r["A123"] * p * sb * sc)
        return self.xp.stack([comp(P[0], s1, s2, s3), comp(P[1], s2, s1, s3),
                              comp(P[2], s3, s1, s2)], axis=0)

    def landau_energy_density(self, P):
        r = self.r
        s1, s2, s3 = P[0]**2, P[1]**2, P[2]**2
        return (r["A1"] * (s1 + s2 + s3) + r["A11"] * (s1**2 + s2**2 + s3**2)
                + r["A12"] * (s1 * s2 + s2 * s3 + s1 * s3)
                + r["A111"] * (s1**3 + s2**3 + s3**3)
                + r["A112"] * (s1**2 * (s2 + s3) + s2**2 * (s1 + s3) + s3**2 * (s1 + s2))
                + r["A123"] * s1 * s2 * s3)

    # ----------------------------------------------------------- gradient
    def laplacian(self, P, Pk=None):
        xp = self.xp
        if Pk is None:
            Pk = self.fft(P)
        lap = self.ifft(-self._k2 * Pk)
        d = xp.diff(P, axis=-3)
        zeros = xp.zeros_like(d[..., :1, :, :])
        lap = lap + (xp.concatenate([d, zeros], axis=-3)
                     - xp.concatenate([zeros, d], axis=-3)) / self.dz**2
        return lap

    # ------------------------------------------------------ electrostatics
    def potential_k(self, Pk, phi_top_k=None):
        """Node potentials in k-space, shape (..., nz+1, ny, nkx)."""
        xp, dz = self.xp, self.dz
        p1, p2, p3 = Pk[0], Pk[1], Pk[2]
        lo = (Ellipsis, slice(None, -1), slice(None), slice(None))
        hi = (Ellipsis, slice(1, None), slice(None), slice(None))
        rhs = self.r["kappa"] * (
            -0.5 * (self._ikx * (p1[lo] + p1[hi]) + self._iky * (p2[lo] + p2[hi]))
            + (p3[lo] - p3[hi]) / dz)
        if self._gap:
            # equation of the top node: film element below + gap above
            last = (Ellipsis, slice(-1, None), slice(None), slice(None))
            top_rhs = self.r["kappa"] * (
                -0.5 * (self._ikx * p1[last] + self._iky * p2[last]) + p3[last] / dz)
            if phi_top_k is not None:
                top_rhs = top_rhs + self._gap_src * phi_top_k[..., None, :, :]
            phi = self._pois.solve(xp.concatenate([rhs, top_rhs], axis=-3))
            return xp.concatenate([xp.zeros_like(phi[..., :1, :, :]), phi], axis=-3)
        if phi_top_k is not None:
            top = phi_top_k[..., None, :, :]
            # move the known top potential to the right-hand side of the
            # last interior equation
            corr = xp.zeros((self.nz - 1, 1, 1))
            corr[-1] = 1.0
            rhs = rhs - corr * (self._pois_c * top)
        phi = self._pois.solve(rhs)
        zero = xp.zeros_like(phi[..., :1, :, :])
        if phi_top_k is None:
            top = zero
        else:
            top = xp.broadcast_to(top, zero.shape)
        return xp.concatenate([zero, phi, top], axis=-3)

    def electric_field(self, Pk, phi_top_k=None, phi=None):
        """Electric field at the cell centres, shape (3, ..., nz, ny, nx)."""
        xp = self.xp
        if phi is None:
            phi = self.potential_k(Pk, phi_top_k)
        lo, hi = phi[..., :-1, :, :], phi[..., 1:, :, :]
        mid = 0.5 * (lo + hi)
        Ek = xp.stack([-self._ikx * mid, -self._iky * mid, -(hi - lo) / self.dz], axis=0)
        return self.ifft(Ek)

    # ----------------------------------------------------------- elasticity
    def _init_elastic(self, KXd, KYd):
        xp, r, dz, nz = self.xp, self.r, self.dz, self.nz
        C = np.zeros((6, 6))
        C[:3, :3] = r["C12"]
        C[0, 0] = C[1, 1] = C[2, 2] = r["C11"]
        C[3, 3] = C[4, 4] = C[5, 5] = r["C44"]
        ny, nkx = KXd.shape
        # strain (Voigt: 11, 22, 33, 23, 13, 12; engineering shear) from the
        # displacement of the two nodes of an element: eps = Ba u_lo + Bb u_hi
        M = np.zeros((ny, nkx, 6, 3), complex)
        M[..., 0, 0] = 1j * KXd
        M[..., 1, 1] = 1j * KYd
        M[..., 3, 2] = 1j * KYd
        M[..., 4, 2] = 1j * KXd
        M[..., 5, 0] = 1j * KYd
        M[..., 5, 1] = 1j * KXd
        N = np.zeros((6, 3))
        N[2, 2] = N[3, 1] = N[4, 0] = 1.0
        Ba, Bb = 0.5 * M - N / dz, 0.5 * M + N / dz

        def K(X, Y):
            return np.einsum("yxia,ij,yxjb->yxab", X.conj(), C, Y)
        Kaa, Kab, Kba, Kbb = K(Ba, Ba), K(Ba, Bb), K(Bb, Ba), K(Bb, Bb)
        # nodes 1..nz are unknown (node 0 is fixed to the rigid substrate)
        Ainv, W = [None] * nz, [None] * nz
        for i in range(nz):
            A = Kbb + Kaa if i < nz - 1 else Kbb.copy()
            if i > 0:
                W[i] = Kba @ Ainv[i - 1]
                A = A - W[i] @ Kab
            Ainv[i] = np.linalg.inv(A)
        self._el_Ainv = [xp.asarray(a) for a in Ainv]
        self._el_W = [None] + [xp.asarray(w) for w in W[1:]]
        self._el_U = xp.asarray(Kab)
        self._C = (r["C11"], r["C12"], r["C44"])
        self._ebar = self.misfit_strain / self.material.P0**2

    def _eigenstrain(self, P):
        r = self.r
        s1, s2, s3 = P[0]**2, P[1]**2, P[2]**2
        Q11, Q12, Q44 = r["Q11"], r["Q12"], r["Q44"]
        return [Q11 * s1 + Q12 * (s2 + s3), Q11 * s2 + Q12 * (s1 + s3),
                Q11 * s3 + Q12 * (s1 + s2),
                Q44 * P[1] * P[2], Q44 * P[0] * P[2], Q44 * P[0] * P[1]]

    def _stress(self, x):
        C11, C12, C44 = self._C
        return [C11 * x[0] + C12 * (x[1] + x[2]), C11 * x[1] + C12 * (x[0] + x[2]),
                C11 * x[2] + C12 * (x[0] + x[1]), C44 * x[3], C44 * x[4], C44 * x[5]]

    def elastic_state(self, P):
        """Elastic strain (total - eigen) and stress at the cell centres.

        Returns two lists of six arrays (Voigt order 11, 22, 33, 23, 13, 12;
        strains are engineering shear strains).
        """
        xp, dz, nz = self.xp, self.dz, self.nz
        e = self._eigenstrain(P)
        # eigenstrain relative to the imposed in-plane strain
        e_eff = [e[0] - self._ebar, e[1] - self._ebar, e[2], e[3], e[4], e[5]]
        s = self.fft(xp.stack(self._stress(e_eff), axis=0))       # (6, ..., z, y, kx)
        ikx, iky = self._ikx, self._iky
        # element contributions to the nodal force: r = B^H s
        m = xp.stack([-ikx * s[0] - iky * s[5], -iky * s[1] - ikx * s[5],
                      -iky * s[3] - ikx * s[4]], axis=-1)           # (..., z, y, kx, 3)
        n = xp.stack([s[4], s[3], s[2]], axis=-1)
        ra, rb = 0.5 * m - n / dz, 0.5 * m + n / dz
        b = [rb[..., i, :, :, :] + (ra[..., i + 1, :, :, :] if i < nz - 1 else 0.0)
             for i in range(nz)]
        # block Thomas algorithm
        mul = lambda A, v: xp.einsum("yxab,...yxb->...yxa", A, v)
        for i in range(1, nz):
            b[i] = b[i] - mul(self._el_W[i], b[i - 1])
        u = [None] * nz
        u[nz - 1] = mul(self._el_Ainv[nz - 1], b[nz - 1])
        for i in range(nz - 2, -1, -1):
            u[i] = mul(self._el_Ainv[i], b[i] - mul(self._el_U, u[i + 1]))
        u = xp.stack(u, axis=-4)                                    # nodes 1..nz
        lo = xp.concatenate([xp.zeros_like(u[..., :1, :, :, :]), u[..., :-1, :, :, :]], axis=-4)
        ub, du = 0.5 * (lo + u), (u - lo) / dz
        u1, u2, u3 = ub[..., 0], ub[..., 1], ub[..., 2]
        strain_k = xp.stack([ikx * u1, iky * u2, du[..., 2],
                             iky * u3 + du[..., 1], ikx * u3 + du[..., 0],
                             iky * u1 + ikx * u2], axis=0)
        eps = self.ifft(strain_k)
        x = [eps[i] - e_eff[i] for i in range(6)]
        return x, self._stress(x)

    def elastic_force(self, P, return_energy=False):
        r = self.r
        Q11, Q12, Q44 = r["Q11"], r["Q12"], r["Q44"]
        x, sg = self.elastic_state(P)
        F = self.xp.stack([
            2 * P[0] * (Q11 * sg[0] + Q12 * (sg[1] + sg[2])) + Q44 * (P[1] * sg[5] + P[2] * sg[4]),
            2 * P[1] * (Q11 * sg[1] + Q12 * (sg[0] + sg[2])) + Q44 * (P[0] * sg[5] + P[2] * sg[3]),
            2 * P[2] * (Q11 * sg[2] + Q12 * (sg[0] + sg[1])) + Q44 * (P[0] * sg[4] + P[1] * sg[3]),
        ], axis=0)
        if return_energy:
            return F, 0.5 * sum(a * b for a, b in zip(x, sg))
        return F

    # ----------------------------------------------------------- dynamics
    def set_frozen(self, mask=None, P_fixed=None):
        """Hold the polarization fixed where `mask` is True.

        mask    : boolean array broadcastable to (..., nz, ny, nx), or None
                  to remove the constraint.
        P_fixed : array broadcastable to (3, ..., nz, ny, nx) with the values
                  to hold (default 0).
        Frozen regions still enter the elastic and electrostatic problems.
        """
        if mask is None:
            self._frozen = self._frozen_P = None
            return
        xp = self.xp
        self._frozen = xp.asarray(mask, dtype=bool)
        self._frozen_P = xp.asarray(0.0 if P_fixed is None else P_fixed, dtype=float)

    def _phi_top_k(self, phi_top):
        if phi_top is None:
            return None
        return self.fft(self.xp.asarray(phi_top, dtype=float))

    def local_force(self, P, Pk, phi_top_k=None):
        """All forces except the gradient term."""
        F = self.landau_force(P) + self.electric_field(Pk, phi_top_k)
        if self.elastic:
            F = F + self.elastic_force(P)
        return F

    def total_force(self, P, phi_top=None):
        """-dF/dP including the gradient term (used for testing)."""
        Pk = self.fft(P)
        return (self.local_force(P, Pk, self._phi_top_k(phi_top))
                + self.r["g"] * self.laplacian(P, Pk))

    def energy(self, P, phi_top=None):
        """Total free energy (electric enthalpy for the electrostatic part),
        summed over leading batch dimensions, in reduced units."""
        xp = self.xp
        Pk = self.fft(P)
        dens = self.landau_energy_density(P)
        dens = dens - 0.5 * self.r["g"] * (P * self.laplacian(P, Pk)).sum(axis=0)
        phik = self._phi_top_k(phi_top)
        phi = self.potential_k(Pk, phik)
        E = self.electric_field(Pk, phi=phi)
        dens = dens - 0.5 * (E * E).sum(axis=0) / self.r["kappa"] - (E * P).sum(axis=0)
        if self.elastic:
            dens = dens + self.elastic_force(P, return_energy=True)[1]
        total = float(to_numpy(dens.sum())) * self.dx * self.dx * self.dz
        if self._gap:       # field energy stored in the gap
            ps = phi[..., -1, :, :]
            pt = xp.zeros_like(ps) if phik is None else xp.broadcast_to(phik, ps.shape)
            q = (self._gap_kcoth * (abs(ps)**2 + abs(pt)**2)
                 - 2.0 * self._gap_kcsch * (ps.conj() * pt).real)
            total -= (0.5 / (self.material.eps_b * self.r["kappa"]) * self.dx**2
                      / (self.ny * self.nx) * float(to_numpy((self._kweight * q).sum())))
        return total

    def step(self, P, Pk=None, phi_top_k=None):
        """Advance one time step. Returns (P, Pk)."""
        if Pk is None:
            Pk = self.fft(P)
        R = P + self.dt * self.local_force(P, Pk, phi_top_k)
        if self.noise > 0:
            R = R + self.noise * np.sqrt(self.dt) * self.xp.asarray(
                self._rng.standard_normal(R.shape))
        Pk = self._grad.solve(self.fft(R))
        if self._frozen is None:
            return self.ifft(Pk), Pk
        P = self.xp.where(self._frozen, self._frozen_P, self.ifft(Pk))
        return P, self.fft(P)

    def run(self, P, n_steps, phi_top=None):
        """Advance n_steps with a fixed top-surface potential (reduced units)."""
        phik = self._phi_top_k(phi_top)
        Pk = self.fft(P)
        for _ in range(int(n_steps)):
            P, Pk = self.step(P, Pk, phik)
        return P
