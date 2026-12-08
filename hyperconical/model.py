"""The acceleration laws that the corpus is scored against.

All of them take a radius in kpc and a baryonic acceleration in code units and return the
predicted total acceleration in the same units.

Hyperconical gravity, in the form this work derives (Sect. 2 of the manuscript):

    eps_H0^2(gamma_min) = (4/3) sin^2 gamma_min - 5/6
    xi_s^2              = 1/s^3 + (eps_H0^2/2) (v_H/v_N)^2
    sin^2 gamma_sys     = sin^2 gamma_min + |1 - xi_s^2|/(1 + xi_s^2) (1 - sin^2 gamma_min)
    g                   = sqrt( g_bar (g_bar + (2c/t_0) cos gamma_sys / gamma_sys) )

The published parametrisation of Monjo & Banik (2025) is the case gamma_min = pi/3, where
eps_H0^2 = 1/6 and the floor of sin^2 gamma_sys is sin^2 gamma_U = 3/4.
"""
import math

import numpy as np

from . import constants as C
from . import parameters as P


def vacuum_offset(gamma_min):
    """eps_H^2(0), the vacuum value of the expansiveness at a given saturation angle.

    It is sin^2 gamma_min / sin^2 gamma_U - u_0 + 1/6 with u_0 = 1. The 1/6 comes from the
    offset -rho_vac/6 of the vacuum term, and at gamma_min = gamma_U = pi/3 it returns the
    1/6 that the published work carries.
    """
    return (4.0 / 3.0) * math.sin(gamma_min)**2 - 5.0 / 6.0


def _acceleration_from_angle(g_bar, sin2_gamma_sys):
    """g = sqrt(g_bar (g_bar + (2c/t_0) q)) with q = cos gamma_sys / gamma_sys."""
    gamma = np.arcsin(np.sqrt(np.clip(sin2_gamma_sys, 0.0, 1.0)))
    q = np.cos(gamma) / np.maximum(gamma, 1e-12)
    return np.sqrt(np.maximum(g_bar * (g_bar + 2.0 * C.C_KMS / P.COSMIC_AGE * q), 0.0))


def hyperconical(radius, g_bar, dilution, gamma_min):
    """The chain above, for a scalar or an array of dilution ratios.

    With an array of ratios the result has one row per ratio, which is how the grid search
    evaluates the whole grid at once.
    """
    radius = np.asarray(radius, float)
    g_bar = np.asarray(g_bar, float)
    dilution = np.asarray(dilution, float)
    scalar = dilution.ndim == 0

    hubble_ratio = radius / (g_bar * P.COSMIC_AGE**2)        # (v_H/v_N)^2
    xi2 = (1.0 / np.atleast_1d(dilution)**3)[:, None] + vacuum_offset(gamma_min) / 2.0 * hubble_ratio
    denominator = 1.0 + xi2
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(denominator > 0,
                       np.abs(1.0 - xi2) / np.where(denominator > 0, denominator, 1.0),
                       np.nan)
    sin2_min = math.sin(gamma_min)**2
    sin2 = sin2_min + np.clip(phi, 0.0, None) * (1.0 - sin2_min)
    out = _acceleration_from_angle(g_bar[None, :], sin2)
    return out[0] if scalar else out


def published(radius, g_bar, dilution):
    """The parametrisation of Monjo & Banik (2025): eps_H^2(0) = 1/6, floor sin^2 gamma_U.

        xi_s^2 = 1/s^3 + (v_H/v_N)^2 / 12,   sin^2 gamma_sys = 3/4 + (1/4) |1-xi^2|/(1+xi^2)
    """
    radius = np.asarray(radius, float)
    g_bar = np.asarray(g_bar, float)
    dilution = np.asarray(dilution, float)
    scalar = dilution.ndim == 0

    hubble_ratio = radius / (g_bar * P.COSMIC_AGE**2)
    xi2 = (1.0 / np.atleast_1d(dilution)**3)[:, None] + hubble_ratio / 12.0
    phi = np.abs(1.0 - xi2) / (1.0 + xi2)
    sin2 = C.SIN2_GAMMA_U + (1.0 - C.SIN2_GAMMA_U) * phi
    out = _acceleration_from_angle(g_bar[None, :], sin2)
    return out[0] if scalar else out


def milgromian(g_bar, scale):
    """The interpolation function of McGaugh, Lelli & Schombert (2016).

        g = g_bar / (1 - exp(-sqrt(g_bar/a_0)))
    """
    g_bar = np.asarray(g_bar, float)
    scale = np.asarray(scale, float)
    scalar = scale.ndim == 0
    x = np.sqrt(g_bar[None, :] / np.atleast_1d(scale)[:, None])
    out = g_bar[None, :] / (1.0 - np.exp(-x))
    return out[0] if scalar else out


def nfw_shape(x):
    """ln(1+x) - x/(1+x)."""
    return np.log1p(x) - x / (1.0 + x)


def nfw_halo(radius, scale_density, scale_radius):
    """Acceleration of an NFW halo with free scale density and scale radius."""
    radius = np.asarray(radius, float)
    x = radius / scale_radius
    return (4.0 * math.pi * scale_density * scale_radius**3 * nfw_shape(x)
            * C.G_CODE / radius**2)


# ---------------------------------------------------------------- constrained halo
_CRITICAL_DENSITY = 3.0 / (P.COSMIC_AGE**2 * 8.0 * math.pi * C.G_CODE)   # Msun/kpc^3


def stellar_mass_of_halo(halo_mass):
    """The stellar-to-halo relation of Moster, Naab & White (2013) at z = 0."""
    x = halo_mass / P.halo("moster_characteristic_mass")
    return halo_mass * 2.0 * P.halo("moster_normalisation") / (
        x**(-P.halo("moster_low_mass_slope")) + x**P.halo("moster_high_mass_slope"))


def halo_of_stellar_mass(stellar_mass):
    """Inverts the relation above; it is increasing over the range of the corpus."""
    low, high = 1e9, 1e16
    for _ in range(80):
        middle = math.sqrt(low * high)
        if stellar_mass_of_halo(middle) < stellar_mass:
            low = middle
        else:
            high = middle
    return math.sqrt(low * high)


def concentration(halo_mass, pivot):
    """c_200 of Dutton & Maccio (2014) at z = 0."""
    return 10.0**(P.halo("concentration_intercept")
                  + P.halo("concentration_slope") * math.log10(halo_mass / pivot))


def constrained_halo(baryonic_mass, stellar_mass=None):
    """An NFW halo with no free parameter, fixed by the mass of the system.

    Above the cluster threshold the baryons are cluster gas and the stellar-to-halo relation
    does not apply, so M_200 comes from the cosmic baryon fraction instead.
    """
    if baryonic_mass > P.halo("cluster_regime_threshold"):
        m200 = baryonic_mass / P.BARYON_FRACTION
    else:
        m200 = halo_of_stellar_mass(stellar_mass or baryonic_mass)
    r200 = (m200 / (200.0 * _CRITICAL_DENSITY * 4.0 * math.pi / 3.0))**(1.0 / 3.0)
    c = concentration(m200, P.halo("concentration_pivot_mass"))
    scale_radius = r200 / c
    scale_density = m200 / (4.0 * math.pi * scale_radius**3 * nfw_shape(c))
    return scale_density, scale_radius, m200, c


# ---------------------------------------------------------------- NFW with a two-halo term
_H0_SI = P.HUBBLE_HALO_MODELS * 1e3 / (C.KPC_M * 1e3)
_RHO_CRIT = 3 * _H0_SI**2 / (8 * math.pi * C.G_SI) * C.KPC_M**3 / C.MSUN_KG   # Msun/kpc^3
_RHO_MATTER_MPC = P.MATTER_DENSITY * _RHO_CRIT * 1000.0**3                   # Msun/Mpc^3
_HUBBLE_REDUCED = P.HUBBLE_HALO_MODELS / 100.0


def _radius_200(halo_mass):
    return (halo_mass / (4 * math.pi / 3 * 200 * _RHO_CRIT))**(1 / 3)


def _galaxy_bias(halo_mass):
    """The piecewise bias function of Brouwer et al. (2021)."""
    log_mass = math.log10(halo_mass)
    bias = None
    for breakpoint, value, slope in P.halo("galaxy_bias_breakpoints"):
        if log_mass < breakpoint:
            return bias if bias is not None else value
        bias = value + slope * (log_mass - breakpoint)
    return bias


def nfw_two_halo(radius, halo_mass, amplitude):
    """Halo part of the model of Brouwer et al. (2021): one halo, truncated, plus two halos.

        M_2h(r) = 4 pi b_g(M_h) rho_m xi_0 (r^1.2 - r_200^1.2)/1.2    for r > r_200
    """
    radius = np.asarray(radius, float)
    r200 = _radius_200(halo_mass)
    c = concentration(halo_mass, P.halo("concentration_pivot_mass") / _HUBBLE_REDUCED)
    x = radius / (r200 / c)
    one_halo = np.minimum(halo_mass * nfw_shape(x) / nfw_shape(c), halo_mass)
    two_halo = np.zeros_like(radius)
    outside = radius > r200
    if np.any(outside):
        exponent = P.halo("two_halo_exponent")
        two_halo[outside] = (4 * math.pi * _galaxy_bias(halo_mass) * _RHO_MATTER_MPC
                             * amplitude / exponent
                             * ((radius[outside] / 1000.0)**exponent
                                - (r200 / 1000.0)**exponent))
    return (C.G_SI * (one_halo + two_halo) * C.MSUN_KG
            / (radius * C.KPC_M)**2 / C.SI_PER_CODE)
