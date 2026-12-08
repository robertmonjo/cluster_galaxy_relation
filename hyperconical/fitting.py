"""The common statistic, the grid searches and the resampling.

Every model is scored on the same quantity,

    chi^2 = sum_i [ (log10 g_obs,i - log10 g_model,i) / sigma_i ]^2,
    sigma_i^2 = sigma_stat,i^2 + sigma_sys^2,      chi^2_nu = chi^2 / (N - k),

with sigma_stat the point-to-point error of the sample in dex, sigma_sys the systematic the
sample carries beyond it, N the points of the system and k the free parameters of that fit.
Adding the systematic in quadrature leaves the degrees of freedom unchanged.

Minimisation is by exhaustive grid. The absolute value in the chain makes chi^2(s) bimodal,
with one minimum on each side of xi_s^2 = 1, so a descent method converges to whichever
basin its starting point lies in.
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar

from . import constants as C
from . import model as M
from . import parameters as P

#: A chi^2 that marks a grid node where the model does not return a positive acceleration.
REJECTED = 1e12

#: One generator for the whole run, drawn on by every bootstrap in turn. The tables are
#: therefore reproducible from a single pass in the order of :func:`data.corpus`, which is
#: the order ``run_all`` uses; a partial run reproduces the published widths only if it
#: covers the same samples in the same order.
RESAMPLER = np.random.default_rng(P.BOOTSTRAP_SEED)


def total_sigma(sigma, n_points, systematic):
    """Statistical and systematic uncertainty in quadrature, broadcast to every point."""
    w = np.broadcast_to(np.asarray(sigma, float), (n_points,))
    return np.sqrt(w * w + systematic * systematic)


def _chi2_over_grid(g_obs, predicted, sigma, systematic):
    """chi^2 of each row of ``predicted``, rejecting rows that are not positive throughout."""
    log_obs = np.log10(np.asarray(g_obs, float))[None, :]
    bad = (~np.isfinite(predicted)) | (predicted <= 0)
    denominator = total_sigma(sigma, predicted.shape[-1], systematic)
    safe = np.where(bad, 1e-30, predicted)
    chi2 = np.nansum(((log_obs - np.log10(safe)) / denominator)**2, axis=-1)
    chi2[np.any(bad, axis=1)] = REJECTED
    return chi2


def chi2_hyperconical(radius, g_bar, g_obs, sigma, gamma_min, systematic=0.0, grid=None):
    """chi^2 at every node of the dilution grid, at a fixed saturation angle."""
    grid = P.DILUTION_GRID if grid is None else np.asarray(grid, float)
    return _chi2_over_grid(g_obs, M.hyperconical(radius, g_bar, grid, gamma_min),
                           sigma, systematic)


def chi2_published(radius, g_bar, g_obs, sigma, systematic=0.0, grid=None):
    """chi^2 at every node of the dilution grid for the published parametrisation."""
    grid = P.DILUTION_GRID if grid is None else np.asarray(grid, float)
    return _chi2_over_grid(g_obs, M.published(radius, g_bar, grid), sigma, systematic)


def chi2_milgromian(g_bar, g_obs, sigma, scale, systematic=0.0):
    """chi^2 at every acceleration scale given."""
    scale = np.atleast_1d(np.asarray(scale, float))
    return _chi2_over_grid(g_obs, M.milgromian(g_bar, scale), sigma, systematic)


def chi2_nfw(radius, g_bar, g_obs, sigma, systematic=0.0):
    """Lowest chi^2 over the free NFW grid, with the scale density and radius that reach it."""
    radius = np.asarray(radius, float)
    g_bar = np.asarray(g_bar, float)
    log_obs = np.log10(np.asarray(g_obs, float))
    denominator = total_sigma(sigma, len(radius), systematic)
    best = (np.inf, np.nan, np.nan)
    for scale_radius in P.NFW_RADIUS_GRID:
        shape = M.nfw_shape(radius / scale_radius)
        unit_halo = 4.0 * math.pi * scale_radius**3 * shape * C.G_CODE / radius**2
        for scale_density in P.NFW_DENSITY_GRID:
            predicted = g_bar + scale_density * unit_halo
            if np.any(predicted <= 0):
                continue
            chi2 = float(np.sum(((log_obs - np.log10(predicted)) / denominator)**2))
            if chi2 < best[0]:
                best = (chi2, scale_density, scale_radius)
    return best


def chi2_constrained_halo(radius, g_bar, g_obs, sigma, stellar_mass=None, systematic=0.0):
    """chi^2 of the halo that has no free parameter, and the halo it predicts."""
    radius = np.asarray(radius, float)
    g_bar = np.asarray(g_bar, float)
    denominator = total_sigma(sigma, len(radius), systematic)
    baryonic_mass = float(np.max(g_bar * radius**2 / C.G_CODE))
    scale_density, scale_radius, m200, c = M.constrained_halo(baryonic_mass, stellar_mass)
    predicted = g_bar + M.nfw_halo(radius, scale_density, scale_radius)
    chi2 = float(np.sum(((np.log10(np.asarray(g_obs, float)) - np.log10(predicted))
                         / denominator)**2))
    return chi2, m200, c, baryonic_mass


def chi2_two_halo(radius, g_bar, g_obs, sigma, halo_mass, amplitude, systematic=0.0):
    """chi^2 of the NFW with a two-halo term at a given halo mass."""
    radius = np.asarray(radius, float)
    predicted = np.asarray(g_bar, float) + M.nfw_two_halo(radius, halo_mass, amplitude)
    denominator = total_sigma(sigma, len(radius), systematic)
    return float(np.sum(((np.log10(np.asarray(g_obs, float)) - np.log10(predicted))
                         / denominator)**2))


def fit_two_halo(radius, g_bar, g_obs, sigma, amplitude, systematic=0.0):
    """One free parameter, the halo mass, with the two-halo amplitude frozen."""
    low, high = P.halo("halo_mass_bounds")
    objective = lambda log_mass: chi2_two_halo(radius, g_bar, g_obs, sigma,
                                               10**log_mass, amplitude, systematic)
    result = minimize_scalar(objective, bounds=(low, high), method="bounded")
    return result.fun, 10**result.x


def seed_halo_mass(baryonic_mass, stellar_mass):
    """Starting halo mass: the stellar-to-halo relation, or the baryon fraction on clusters."""
    if baryonic_mass > P.halo("cluster_regime_threshold") or stellar_mass is None:
        return baryonic_mass / P.BARYON_FRACTION
    return M.halo_of_stellar_mass(stellar_mass)


def fit_two_halo_amplitude(systems):
    """The single global fit of xi_0 over every system, before any halo mass is fitted.

    ``systems`` is a list of (systematic, radius, g_bar, g_obs, sigma, seed_halo_mass).
    The amplitude is fitted once and then frozen, as the work it is taken from does, so
    that each system is left with one free parameter.
    """
    low, high = P.halo("two_halo_amplitude_bounds")
    objective = lambda amplitude: sum(
        chi2_two_halo(r, gb, go, sg, mh, amplitude, sys_)
        for sys_, r, gb, go, sg, mh in systems)
    return float(minimize_scalar(objective, bounds=(low, high), method="bounded").x)


# ---------------------------------------------------------------- the five variants
def fit_system(radius, g_bar, g_obs, sigma, systematic=0.0):
    """Parameters and chi^2_nu of every model that Table 3 scores, for one system."""
    n = len(radius)
    out = {}

    chi2 = chi2_hyperconical(radius, g_bar, g_obs, sigma, C.GAMMA_MIN_HIGH, systematic)
    i = int(np.nanargmin(chi2))
    out["one_parameter"] = dict(dilution=P.DILUTION_GRID[i], chi2=chi2[i] / max(n - 1, 1))

    surface = np.array([chi2_hyperconical(radius, g_bar, g_obs, sigma, g, systematic)
                        for g in P.ANGLE_GRID])
    i, j = np.unravel_index(np.nanargmin(surface), surface.shape)
    out["two_parameter"] = dict(dilution=P.DILUTION_GRID[j],
                                gamma_min=P.ANGLE_GRID[i] / math.pi,
                                chi2=surface[i, j] / max(n - 2, 1),
                                edge=(i in (0, len(P.ANGLE_GRID) - 1)))

    chi2 = chi2_published(radius, g_bar, g_obs, sigma, systematic)
    i = int(np.nanargmin(chi2))
    out["published"] = dict(dilution=P.DILUTION_GRID[i], chi2=chi2[i] / max(n - 1, 1))

    chi2 = chi2_milgromian(g_bar, g_obs, sigma, P.MILGROMIAN_SCALE, systematic)
    out["milgromian"] = dict(scale=P.MILGROMIAN_SCALE_SI, chi2=float(chi2[0]) / max(n, 1))

    chi2 = chi2_milgromian(g_bar, g_obs, sigma, P.SCALE_GRID, systematic)
    i = int(np.nanargmin(chi2))
    out["milgromian_free"] = dict(scale=P.SCALE_GRID[i] * C.SI_PER_CODE,
                                  chi2=chi2[i] / max(n - 1, 1))

    return out


def basins(radius, g_bar, g_obs, sigma, gamma_min, systematic=0.0, threshold=1.0):
    """The minima of the two basins of s at a given angle.

    Both are returned when they lie within ``threshold`` in chi^2, because they are then
    indistinguishable and the table has to show them together; otherwise only the better.
    """
    chi2 = chi2_hyperconical(radius, g_bar, g_obs, sigma, gamma_min, systematic)
    found = []
    for mask in (P.DILUTION_GRID < 1, P.DILUTION_GRID >= 1):
        i = int(np.nanargmin(np.where(mask, chi2, np.inf)))
        found.append((chi2[i], P.DILUTION_GRID[i]))
    found.sort()
    if found[1][0] - found[0][0] < threshold:
        return [found[0][1], found[1][1]]
    return [found[0][1]]


def resample(radius, g_bar, g_obs, sigma, stellar_mass, amplitude, systematic=0.0):
    """Bootstrap of the points of a single system, every model at once.

    Used only where a sample holds one system, so that no cell is left without an interval.
    The central value of every cell is always the fit to the real data; the resampling sets
    the width alone.
    """
    radius, g_bar, g_obs = (np.asarray(x, float) for x in (radius, g_bar, g_obs))
    sigma = np.broadcast_to(np.asarray(sigma, float), radius.shape)
    n = len(radius)
    angle_grid = P.ANGLE_GRID[::P.BOOTSTRAP_ANGLE_STRIDE]
    keys = ("one_parameter", "dilution_one", "two_parameter", "dilution_two", "gamma_min",
            "constrained", "two_halo", "milgromian", "milgromian_free", "scale")
    out = {k: [] for k in keys}

    for _ in range(P.BOOTSTRAP_RESAMPLES):
        k = RESAMPLER.integers(0, n, n)
        r, gb, go, sg = radius[k], g_bar[k], g_obs[k], sigma[k]
        try:
            chi2 = chi2_hyperconical(r, gb, go, sg, C.GAMMA_MIN_HIGH, systematic)
            i = int(np.nanargmin(chi2))
            out["one_parameter"].append(chi2[i] / max(n - 1, 1))
            out["dilution_one"].append(P.DILUTION_GRID[i])

            surface = np.array([chi2_hyperconical(r, gb, go, sg, g, systematic)
                                for g in angle_grid])
            i, j = np.unravel_index(np.nanargmin(surface), surface.shape)
            out["two_parameter"].append(surface[i, j] / max(n - 2, 1))
            out["dilution_two"].append(P.DILUTION_GRID[j])
            out["gamma_min"].append(angle_grid[i] / math.pi)

            out["constrained"].append(
                chi2_constrained_halo(r, gb, go, sg, stellar_mass, systematic)[0] / n)
            out["two_halo"].append(
                fit_two_halo(r, gb, go, sg, amplitude, systematic)[0] / max(n - 1, 1))

            chi2 = chi2_milgromian(gb, go, sg, P.MILGROMIAN_SCALE, systematic)
            out["milgromian"].append(float(chi2[0]) / n)
            chi2 = chi2_milgromian(gb, go, sg, P.SCALE_GRID, systematic)
            i = int(np.nanargmin(chi2))
            out["milgromian_free"].append(chi2[i] / max(n - 1, 1))
            out["scale"].append(P.SCALE_GRID[i] * C.SI_PER_CODE / 1e-10)
        except Exception:
            # A resample can leave a system with too few distinct radii for one of the
            # halo searches. Such a draw is dropped and the interval comes from the rest.
            continue
    return {k: np.array(v) for k, v in out.items()}
