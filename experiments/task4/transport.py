"""Conservative radial diffusion, drift and depletion with fixed reservoirs."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import eigh_tridiagonal, solveh_banded

from .physics import BODIES


@dataclass(frozen=True)
class Environment:
    name: str
    size_m: float
    speed_m_s: float
    mfp_over_size: float
    at_surface: bool = False
    gravitating: bool = False

    @property
    def diffusivity(self):
        return self.speed_m_s * self.mfp_over_size * self.size_m / 3


ENVIRONMENTS = (
    Environment('Space', 1e9, 30_000, 0.03),
    Environment('Earth surface', 1e3, 200, 0.01, True, True),
    Environment('Earth core', 1e5, 200, 0.005, False, True),
)


def reservoir_problem(environment, cells_per_scale):
    """Return dimensionless space discretization for y=n/n_eq."""
    start = -6 if environment.at_surface else 0
    faces = np.linspace(start, 6, (6-start)*cells_per_scale+1)
    centers = (faces[1:] + faces[:-1])/2
    dx = 1/cells_per_scale
    earth = BODIES[0]
    offset = earth.radius_m/environment.size_m if environment.at_surface else 0
    r = faces + offset
    normalization = offset**2 if environment.at_surface else 1
    area = r*r/normalization
    volumes = dx*(r[:-1]**2 + r[:-1]*r[1:] + r[1:]**2)/(3*normalization)

    def equilibrium(x):
        if not environment.gravitating:
            return np.ones_like(x)
        phi = earth.potential((x+offset)*environment.size_m)
        outer_phi = float(earth.potential((6+offset)*environment.size_m))
        # A Maxwellian with RMS speed v has one-dimensional variance v^2/3.
        return np.exp(-(phi-outer_phi)/(environment.speed_m_s**2/3))

    masses = volumes*equilibrium(centers)
    links = area*equilibrium(faces)/dx
    links[[0, -1]] *= 2  # Half-cell to the Dirichlet face; origin has zero area.
    inside = abs(centers) < 1
    return masses, links, inside, normalization


def solve_depletion(environment, damkohler, cells_per_scale=16, gravity=True):
    """Equilibrate a first-order sink, then switch it off and track replenishment."""
    if not gravity:
        environment = Environment(environment.name, environment.size_m, environment.speed_m_s,
                                  environment.mfp_over_size, environment.at_surface)
    mass, links, inside, norm_area = reservoir_problem(environment, cells_per_scale)
    source = np.zeros_like(mass)
    source[0], source[-1] = links[0], links[-1]
    diffusion_diag = links[:-1] + links[1:]
    off_diag = -links[1:-1]
    bands = np.zeros((2, mass.size))
    bands[0] = diffusion_diag + damkohler*mass*inside
    bands[1, :-1] = off_diag
    steady = solveh_banded(bands, source, lower=True)
    scale_time = environment.size_m**2 / environment.diffusivity

    root_mass = np.sqrt(mass)
    eigenvalues, vectors = eigh_tridiagonal(diffusion_diag/mass, off_diag/(root_mass[:-1]*root_mass[1:]))
    amplitudes = vectors.T @ (root_mass*(1-steady))
    if eigenvalues[0] <= 0:
        raise ArithmeticError('Diffusion operator must damp every mode with an open reservoir')
    times = np.r_[0, np.geomspace(1e-4, max(200, 8/eigenvalues[0]), 241)]
    decay = np.exp(-eigenvalues[:, None]*times) * amplitudes[:, None]
    weights = root_mass*inside / np.sum(mass[inside])
    mean_series = 1 - (weights @ vectors) @ decay
    target = 1 - 0.1*(1-mean_series[0])
    t90 = float(np.interp(target, mean_series, times)*scale_time)
    influx = links[0]*(1-steady[0]) + links[-1]*(1-steady[-1])
    lost = damkohler*np.sum(mass[inside]*steady[inside])
    bands[0] = diffusion_diag
    constant_response = solveh_banded(bands, mass*inside, lower=True)
    critical_da = 1/np.max(constant_response)
    flux_scale = 4*math.pi*environment.size_m*environment.diffusivity*norm_area
    metrics = dict(environment=environment.name, gravity=environment.gravitating, damkohler=damkohler,
                   size_m=environment.size_m, rms_speed_m_s=environment.speed_m_s,
                   mfp_m=environment.size_m*environment.mfp_over_size, diffusivity_m2_s=environment.diffusivity,
                   gravity_drift_at_outer_face_m_s=(environment.diffusivity * 3 * 6.67430e-11 * BODIES[0].mass_kg
                       / (environment.speed_m_s**2 * (BODIES[0].radius_m+6*environment.size_m)**2)
                       if environment.gravitating and environment.at_surface else
                       environment.diffusivity * 3 * 6.67430e-11 * BODIES[0].mass_kg * 6*environment.size_m
                       / (environment.speed_m_s**2 * BODIES[0].radius_m**3) if environment.gravitating else 0),
                   sink_rate_s_inv=damkohler/scale_time, t90_s=t90,
                   mean_steady_fraction=float(mean_series[0]), min_steady_fraction=float(steady.min()),
                   influx_per_outer_density_m3_s=float(influx*flux_scale),
                   charge_balance_error=float(abs(influx/lost-1)), critical_uniform_sink_da=float(critical_da),
                   critical_total_sink_per_outer_density_m3_s=float(critical_da*np.sum(mass[inside])*flux_scale))
    rows = [dict(environment=environment.name, gravity=environment.gravitating, damkohler=damkohler,
                 time_s=float(t*scale_time), mean_fraction=float(value)) for t, value in zip(times, mean_series)]
    return metrics, rows


def exact_center_fraction(damkohler, outer_radius_over_size=6):
    x = math.sqrt(damkohler)
    shell_fraction = 1/outer_radius_over_size
    return 1/((1-shell_fraction)*math.cosh(x) + shell_fraction*math.sinh(x)/x)
