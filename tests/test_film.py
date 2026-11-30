import numpy as np
import pytest

from pfmphase import FilmModel


@pytest.fixture
def model():
    return FilmModel((6, 8, 10), dx_nm=10, thickness_nm=40, misfit_strain=-0.005,
                     dx_reduced=0.25)


def test_uniform_c_domain_strain(model):
    """Clamped in the plane, stress-free out of plane: analytic strain."""
    r, p = model.r, 0.9
    x, sg = model.elastic_state(model.uniform_state(p))
    e11 = r["Q12"] * p**2
    expected_x33 = -2 * r["C12"] / r["C11"] * (model._ebar - e11)
    assert np.abs(sg[2]).max() < 1e-10                  # sigma_33 = 0
    assert np.allclose(x[2], expected_x33)
    assert np.allclose(x[0], model._ebar - e11)


def test_uniform_bias_and_screening(model):
    P = model.uniform_state(0.9)
    Pk = model.fft(P)
    assert np.abs(model.electric_field(Pk)).max() < 1e-12     # no depolarizing field
    phi = np.full((model.ny, model.nx), 0.7)
    E = model.electric_field(Pk, model.fft(phi))
    assert np.allclose(E[2], -0.7 / (model.nz * model.dz))
    assert np.abs(E[:2]).max() < 1e-12


def test_force_is_energy_gradient(model):
    """The force must equal -dF/dP of the discrete energy."""
    rng = np.random.default_rng(0)
    P = 0.5 * rng.standard_normal((3,) + model.shape)
    phi = 0.5 * rng.standard_normal((model.ny, model.nx))
    F = model.total_force(P, phi)
    dV, h = model.dx**2 * model.dz, 1e-5
    for _ in range(8):
        idx = (rng.integers(3), rng.integers(model.nz), rng.integers(model.ny),
               rng.integers(model.nx))
        Pp, Pm = P.copy(), P.copy()
        Pp[idx] += h
        Pm[idx] -= h
        num = -(model.energy(Pp, phi) - model.energy(Pm, phi)) / (2 * h) / dV
        assert abs(num - F[idx]) < 1e-5 * max(1.0, abs(F[idx]))


def test_batch_matches_single(model):
    rng = np.random.default_rng(1)
    P = 0.5 * rng.standard_normal((3,) + model.shape)
    phi = 0.5 * rng.standard_normal((model.ny, model.nx))
    Pb = np.stack([P, 0.3 * P], axis=1)
    Fb = model.total_force(Pb, np.stack([phi, phi]))
    assert np.allclose(Fb[:, 0], model.total_force(P, phi))


def test_energy_decreases(model):
    rng = np.random.default_rng(2)
    P = 0.3 * rng.standard_normal((3,) + model.shape)
    e = [model.energy(P)]
    for _ in range(5):
        P = model.run(P, 20)
        e.append(model.energy(P))
    assert np.isfinite(P).all()
    assert all(b < a for a, b in zip(e, e[1:]))


def test_frozen_region_is_held(model):
    mask = np.zeros(model.shape, bool)
    mask[:, 2:5, 3:6] = True
    P = model.uniform_state(0.9)
    P[:, mask] = 0.0
    model.set_frozen(mask, 0.0)
    Q = model.run(P, 30)
    assert np.abs(Q[:, mask]).max() == 0.0
    assert Q[2][~mask].min() > 0.3


def test_screening_length_depolarizing_field():
    """Uniform P3 behind a finite screening length: analytic field."""
    m = FilmModel((6, 8, 10), dx_nm=10, thickness_nm=40, dx_reduced=0.25,
                  screening_length_nm=0.02)
    p = 0.9
    E = m.electric_field(m.fft(m.uniform_state(p)))
    d, h = 0.02 / m.length_unit_nm, m.nz * m.dz
    assert np.allclose(E[2], -m.r["kappa"] * p / (1 + h / (m.material.eps_b * d)))


def test_force_is_energy_gradient_with_screening():
    m = FilmModel((5, 6, 8), dx_nm=10, thickness_nm=40, dx_reduced=0.25,
                  screening_length_nm=0.02)
    rng = np.random.default_rng(3)
    P = 0.5 * rng.standard_normal((3,) + m.shape)
    phi = 0.5 * rng.standard_normal((m.ny, m.nx))
    F = m.total_force(P, phi)
    dV, h = m.dx**2 * m.dz, 1e-5
    for _ in range(6):
        idx = (rng.integers(3), rng.integers(m.nz), rng.integers(m.ny), rng.integers(m.nx))
        Pp, Pm = P.copy(), P.copy()
        Pp[idx] += h
        Pm[idx] -= h
        num = -(m.energy(Pp, phi) - m.energy(Pm, phi)) / (2 * h) / dV
        assert abs(num - F[idx]) < 1e-5 * max(1.0, abs(F[idx]))
