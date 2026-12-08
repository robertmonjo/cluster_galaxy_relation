"""The s/r_m chain, where the vicinity is an enclosed mass and not a point mass.

Beyond the radius at which a cluster profile is resolved, the baryonic mass actually
enclosed within a matter radius r_m is diluted over a sphere of radius r_g = s r_m, so
that the vicinity density is

    rho_vic(r) = M_b(< r_m) / ((4/3) pi r_g^3),      s = r_g / r_m,

and the expansiveness carries it as eps_H^2 = eps_H^2(0) + rho_vic/rho_vac. Three choices of
how the two radii follow the field point are fitted:

    r_m = r                     the vicinity of the model, s a pure dilution;
    r_m = r_g = s r             no dilution, the vicinity sphere rescaled;
    r_m = min(r, r_vic)         a vicinity of fixed size beyond r_vic, as in
                                Monjo (2025), which is what Table 2 reports.

The cap is what breaks the degeneracy between s and r_m: with r_m constant everywhere the
density is a constant and the two collapse into one effective parameter.

This module works in SI throughout, because the X-COP profiles are published that way.
"""
import math

import numpy as np

from . import constants as C
from . import parameters as P

#: The cosmic age in seconds.
COSMIC_AGE_S = P.COSMIC_AGE * C.KPC_M / 1.0e3

#: Speed of light in m/s.
C_SI = C.C_KMS * 1.0e3

#: Vacuum density of the hyperconical metric, 3/(8 pi G t_0^2), in kg/m^3.
VACUUM_DENSITY = 3.0 / (8.0 * math.pi * C.G_SI * COSMIC_AGE_S**2)


def vacuum_offset(gamma_min):
    """eps_H^2(0), as in :func:`model.vacuum_offset`."""
    return (4.0 / 3.0) * math.sin(gamma_min)**2 - 5.0 / 6.0


def radii_free(radius, dilution):
    """r_m = r, r_g = s r: the vicinity of the model, where s only dilutes."""
    matter = np.maximum(np.clip(radius, P.MATTER_RADIUS_FLOOR, np.inf), 1e-3)
    return matter, np.maximum(dilution * matter, 1e-3)


def radii_undiluted(radius, dilution):
    """r_m = r_g = s r: the vicinity sphere rescaled, with r_g/r_m = 1 and no dilution."""
    both = np.maximum(dilution * np.clip(radius, P.MATTER_RADIUS_FLOOR, np.inf), 1e-3)
    return both, both


def radii_capped(radius, dilution, vicinity_radius):
    """r_m = min(r, r_vic), r_g = s r_m: the parametrisation of Monjo (2025)."""
    matter = np.maximum(np.clip(radius, P.MATTER_RADIUS_FLOOR, vicinity_radius), 1e-3)
    return matter, np.maximum(dilution * matter, 1e-3)


def anomaly(radius, g_bar, matter_radius, dilution_radius, gamma_min):
    """q = cos gamma_sys / gamma_sys with the vicinity density of the enclosed mass.

    The enclosed baryonic mass is read off the measured g_bar, M_b(r) = g_bar r^2 / G, and
    interpolated in log-log to the matter radius.
    """
    radius = np.asarray(radius, float)
    enclosed = g_bar * (radius * C.KPC_M)**2 / C.G_SI
    log_r, log_m = np.log(radius), np.log(np.maximum(enclosed, 1e20))
    matter_mass = np.exp(np.interp(np.log(matter_radius), log_r, log_m,
                                   left=log_m[0], right=log_m[-1]))
    density = matter_mass / (4.0 / 3.0 * math.pi * (dilution_radius * C.KPC_M)**3)

    sin2_min = math.sin(gamma_min)**2
    offset = vacuum_offset(gamma_min)
    expansiveness = np.maximum(offset + density / VACUUM_DENSITY, max(offset, 1e-6))
    escape2 = 2.0 * g_bar * (radius * C.KPC_M)
    hubble2 = (radius * C.KPC_M)**2 / COSMIC_AGE_S**2
    phi = np.abs(escape2 - hubble2 * expansiveness) / (hubble2 * expansiveness + escape2 + 1e-300)
    gamma = np.arcsin(np.sqrt(np.clip(sin2_min + (1.0 - sin2_min) * phi, 0.0, 1.0)))
    return np.cos(gamma) / np.maximum(gamma, 1e-12)


def acceleration(radius, g_bar, radii, gamma_min):
    """g = sqrt(g_bar (g_bar + (2c/t_0) q)); ``radii`` is a pair from one of the choices above."""
    matter_radius, dilution_radius = radii
    q = anomaly(radius, g_bar, matter_radius, dilution_radius, gamma_min)
    return np.sqrt(np.maximum(g_bar * (g_bar + 2.0 * (C_SI / COSMIC_AGE_S) * q), 0.0))


def milgromian(g_bar, scale):
    """The interpolation function in SI, for the comparison rows of Table 2."""
    x = np.sqrt(np.maximum(g_bar, 1e-300) / scale)
    return g_bar / np.maximum(1.0 - np.exp(-x), 1e-12)


def reduced_chi2(g_obs, predicted, sigma, systematic, free_parameters):
    """The common statistic, with the systematic in quadrature and nu = N - k."""
    residual = np.log10(g_obs) - np.log10(np.maximum(predicted, 1e-30))
    denominator = np.sqrt(np.asarray(sigma, float)**2 + systematic * systematic)
    return (float(np.sum((residual / denominator)**2))
            / max(len(np.atleast_1d(g_obs)) - free_parameters, 1))


def baryonic_radius(radius, g_bar):
    """(G M_b t_0^2)^(1/3) in kpc, the scale the total measured baryonic mass sets."""
    mass = g_bar[-1] * (radius[-1] * C.KPC_M)**2 / C.G_SI
    return (C.G_SI * mass * COSMIC_AGE_S**2)**(1.0 / 3.0) / C.KPC_M
