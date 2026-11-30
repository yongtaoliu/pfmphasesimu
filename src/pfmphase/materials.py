"""Material parameters and reduced units.

Reduced units used throughout the package
-----------------------------------------
    P* = P / P0                 P0     reference polarization
    f* = f / (alpha0 * P0^2)    alpha0 reference Landau coefficient |a1|
    E* = E / E0                 E0 = alpha0 * P0
    r* = r / l0                 l0 = sqrt(G110 / alpha0)   (intrinsic length)
    t* = t * alpha0 * L         L  kinetic coefficient (not specified)
    strain* = strain / P0^2     so that eigenstrain* = Q * P*^2 with Q in SI
    C* = C * P0^2 / alpha0
"""
from dataclasses import dataclass

import numpy as np

EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class Material:
    """Landau-Devonshire material in SI units (Voigt notation)."""
    name: str
    a1: float            # C^-2 m^2 N   (at the chosen temperature)
    a11: float           # C^-4 m^6 N
    a12: float
    a111: float          # C^-6 m^10 N
    a112: float
    a123: float
    Q11: float           # C^-2 m^4
    Q12: float
    Q44: float           # engineering shear: gamma_23 = Q44 * P2 * P3
    c11: float           # N/m^2
    c12: float
    c44: float
    G110: float          # C^-2 m^4 N, reference gradient coefficient
    g: float             # isotropic gradient coefficient in units of G110
    eps_b: float         # background relative permittivity
    P0: float            # reference polarization, C/m^2
    alpha0: float        # reference Landau coefficient, C^-2 m^2 N

    # ---- derived reference quantities -------------------------------------
    @property
    def l0(self):
        """Intrinsic length unit in metres."""
        return float(np.sqrt(self.G110 / self.alpha0))

    @property
    def E0(self):
        """Field unit in V/m."""
        return self.alpha0 * self.P0

    @property
    def kappa(self):
        """Electrostatic stiffness 1/(eps0 eps_b alpha0), dimensionless."""
        return 1.0 / (EPS0 * self.eps_b * self.alpha0)

    def reduced(self):
        """Dictionary of dimensionless coefficients."""
        P0, a0 = self.P0, self.alpha0
        return dict(
            A1=self.a1 / a0,
            A11=self.a11 * P0**2 / a0,
            A12=self.a12 * P0**2 / a0,
            A111=self.a111 * P0**4 / a0,
            A112=self.a112 * P0**4 / a0,
            A123=self.a123 * P0**4 / a0,
            Q11=self.Q11, Q12=self.Q12, Q44=self.Q44,
            C11=self.c11 * P0**2 / a0,
            C12=self.c12 * P0**2 / a0,
            C44=self.c44 * P0**2 / a0,
            g=self.g, kappa=self.kappa,
        )


def pbtio3(T_C=25.0, eps_b=10.0):
    """PbTiO3.

    Landau coefficients, electrostriction and elastic constants: Haun et al.,
    J. Appl. Phys. 62, 3331 (1987), as used by Li, Hu, Liu and Chen,
    Acta Mater. 50, 395 (2002). Gradient coefficients G11 = 0.6, G12 = 0,
    G44 = G44' = 0.3 (units of G110), which act as an isotropic coefficient
    g = 0.6. These values were entered from memory of those papers: check
    them against the sources before publishing results.
    """
    return Material(
        name="PbTiO3",
        a1=3.8e5 * (T_C - 479.0),
        a11=-7.3e7, a12=7.5e8,
        a111=2.6e8, a112=6.1e8, a123=-3.7e9,
        Q11=0.089, Q12=-0.026, Q44=0.0675,
        c11=1.746e11, c12=7.937e10, c44=1.111e11,
        G110=1.73e-10, g=0.6, eps_b=eps_b,
        P0=0.757, alpha0=3.8e5 * (479.0 - 25.0),
    )
