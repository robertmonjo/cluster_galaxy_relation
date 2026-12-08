"""Figure 1: predicted against measured acceleration, one panel per sample.

Each point is one measurement. The horizontal bar is the observational sigma of the common
statistic; the vertical bar is the envelope of the model over the 68 per cent region of its
fitted parameters, Delta chi^2 <= 1 at one free parameter and <= 2.30 at two, so Milgromian
dynamics at the canonical scale carries none. The diagonal is exact agreement.

X-COP is drawn with the chain of Table 2 and not with the point-mass chain of the other
samples, because it is the only sample whose radial coverage resolves how the vicinity
density is evaluated. Its two hyperconical curves are the one- and two-parameter rows of
that table, so the panel and the table cannot drift apart.
"""
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt                                      # noqa: E402
import matplotlib.ticker as ticker                                   # noqa: E402
import numpy as np                                                   # noqa: E402

from . import constants as C                                         # noqa: E402
from . import data as D                                              # noqa: E402
from . import fitting as F                                           # noqa: E402
from . import model as M                                             # noqa: E402
from . import parameters as P                                        # noqa: E402
from . import vicinity as V                                          # noqa: E402

FIGURES = P.ROOT / "figures"

#: key, short label, colour, legend entry
MODELS = (
    ("milgromian", "MOND", "#56B4E9", r"MOND, $a_0$ canonical ($k{=}0$)"),
    ("two_halo", "NFW", "#2e8b57", r"NFW$+2$h, $M_h$ free ($k{=}1$)"),
    ("one_parameter", "HMG1", "#c39bd3", r"$s$-HMG, $\gamma_{\min}{=}\pi/3$ ($k{=}1$)"),
    ("two_parameter", "HMG2", "#6c3483", r"$s\gamma_{\min}$-HMG ($k{=}2$)"),
)

#: A floor on the vertical range where the automatic one leaves a single decade tick.
FLOOR = {"UDGs": 5e-13}


def _envelope(curves):
    """Best fit and the envelope of the admitted variants; the first entry is the best."""
    stack = np.asarray(curves, float)
    return stack[0], stack.min(axis=0), stack.max(axis=0)


def _two_halo_band(radius, g_bar, g_obs, sigma, amplitude, systematic):
    """The NFW+2h curve and its band over the halo masses within Delta chi^2 <= 1."""
    best, halo_mass = F.fit_two_halo(radius, g_bar, g_obs, sigma, amplitude, systematic)
    centre = math.log10(halo_mass)
    grid = np.linspace(centre - 1.2, centre + 1.2, 49)
    chi2 = np.array([F.chi2_two_halo(radius, g_bar, g_obs, sigma, 10**x, amplitude,
                                     systematic) for x in grid])
    inside = np.where(chi2 <= best + C.DELTA_CHI2_ONE)[0]
    return [g_bar + M.nfw_two_halo(radius, 10**x, amplitude)
            for x in (centre, grid[inside.min()], grid[inside.max()])]


def _fit_point_mass(radius, g_bar, g_obs, sigma, amplitude, systematic):
    """The four models of one system in the point-mass chain, each with its band."""
    out = {}

    chi2 = F.chi2_hyperconical(radius, g_bar, g_obs, sigma, C.GAMMA_MIN_HIGH, systematic)
    best = int(np.nanargmin(chi2))
    inside = np.where(chi2 <= chi2[best] + C.DELTA_CHI2_ONE)[0]
    out["one_parameter"] = _envelope(
        [M.hyperconical(radius, g_bar, P.DILUTION_GRID[i], C.GAMMA_MIN_HIGH)
         for i in (best, inside.min(), inside.max())])

    surface = np.array([F.chi2_hyperconical(radius, g_bar, g_obs, sigma, g, systematic)
                        for g in P.ANGLE_GRID])
    gi, si = np.unravel_index(np.nanargmin(surface), surface.shape)
    angle_index, dilution_index = np.where(surface <= surface[gi, si] + C.DELTA_CHI2_TWO)
    corners = [(gi, si)]
    for pick in (dilution_index.argmin(), dilution_index.argmax(),
                 angle_index.argmin(), angle_index.argmax()):
        corners.append((angle_index[pick], dilution_index[pick]))
    out["two_parameter"] = _envelope(
        [M.hyperconical(radius, g_bar, P.DILUTION_GRID[j], P.ANGLE_GRID[i])
         for i, j in corners])

    out["two_halo"] = _envelope(
        _two_halo_band(radius, g_bar, g_obs, sigma, amplitude, systematic))

    milgromian = M.milgromian(g_bar * C.SI_PER_CODE, P.MILGROMIAN_SCALE_SI) / C.SI_PER_CODE
    out["milgromian"] = (milgromian, milgromian, milgromian)
    return out


def _fit_capped_vicinity(radius, g_bar, g_obs, sigma, amplitude, systematic):
    """The four models of one X-COP cluster, in the chain of Table 2. All in SI.

    The two hyperconical curves are the one- and two-parameter rows of that table: the
    vicinity radius free at gamma_min = pi/3, and then the angle free as well.
    """
    out = {}
    n = len(radius)

    chi2 = np.array([V.reduced_chi2(
        g_obs, V.acceleration(radius, g_bar, V.radii_capped(radius, 1.0, rv),
                              C.GAMMA_MIN_HIGH), sigma, systematic, 1)
        for rv in P.VICINITY_RADIUS_GRID])
    best = int(np.nanargmin(chi2))
    scale = max(n - 1, 1)                      # reduced_chi2 already divides by nu
    inside = np.where(chi2 * scale <= chi2[best] * scale + C.DELTA_CHI2_ONE)[0]
    out["one_parameter"] = _envelope(
        [V.acceleration(radius, g_bar,
                        V.radii_capped(radius, 1.0, P.VICINITY_RADIUS_GRID[i]),
                        C.GAMMA_MIN_HIGH)
         for i in (best, inside.min(), inside.max())])

    surface = np.array([[V.reduced_chi2(
        g_obs, V.acceleration(radius, g_bar, V.radii_capped(radius, 1.0, rv), g),
        sigma, systematic, 2)
        for rv in P.VICINITY_RADIUS_GRID] for g in P.VICINITY_ANGLE_GRID])
    gi, ri = np.unravel_index(np.nanargmin(surface), surface.shape)
    scale = max(n - 2, 1)
    angle_index, radius_index = np.where(
        surface * scale <= surface[gi, ri] * scale + C.DELTA_CHI2_TWO)
    corners = [(gi, ri)]
    for pick in (radius_index.argmin(), radius_index.argmax(),
                 angle_index.argmin(), angle_index.argmax()):
        corners.append((angle_index[pick], radius_index[pick]))
    out["two_parameter"] = _envelope(
        [V.acceleration(radius, g_bar,
                        V.radii_capped(radius, 1.0, P.VICINITY_RADIUS_GRID[j]),
                        P.VICINITY_ANGLE_GRID[i])
         for i, j in corners])

    g_bar_code = g_bar / C.SI_PER_CODE
    g_obs_code = g_obs / C.SI_PER_CODE
    out["two_halo"] = _envelope(
        [c * C.SI_PER_CODE for c in _two_halo_band(radius, g_bar_code, g_obs_code,
                                                   sigma, amplitude, systematic)])

    milgromian = V.milgromian(g_bar, P.MILGROMIAN_SCALE_SI)
    out["milgromian"] = (milgromian, milgromian, milgromian)
    return out


def _gather(rows, scale):
    """Join the systems of a sample and convert to SI."""
    out = {}
    for key, _, _, _ in MODELS:
        for j, tag in enumerate(("", "_low", "_high")):
            out[key + tag] = np.concatenate([r[1][key][j] for r in rows]) * scale
    out["g_bar"] = np.concatenate([r[0][0] for r in rows]) * scale
    out["g_obs"] = np.concatenate([r[0][1] for r in rows]) * scale
    out["sigma"] = np.concatenate([r[0][2] for r in rows])
    return out


def _root_mean_square(observed, predicted):
    """Spread of the residual in dex, the distance to the diagonal."""
    d = np.log10(np.maximum(predicted, 1e-300)) - np.log10(np.maximum(observed, 1e-300))
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d**2))) if d.size else float("nan")


def _dress(axes, low, high):
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(low, high)
    axes.set_ylim(low, high)
    axes.set_aspect("equal", adjustable="box")
    axes.tick_params(labelsize=7)
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_locator(ticker.LogLocator(numticks=4))
        axis.set_minor_formatter(ticker.NullFormatter())
    axes.grid(alpha=0.22, lw=0.4)


def _diagonal(axes, low, high, first=False):
    g = np.logspace(math.log10(low), math.log10(high), 100)
    axes.plot(g, g, color="0.55", lw=1.0, zorder=1,
              label="perfect agreement" if first else None)
    for factor, alpha in ((10**0.2, 0.55), (10**0.4, 0.35)):
        for k in (factor, 1.0 / factor):
            axes.plot(g, g * k, color="0.75", lw=0.7, ls=(0, (2, 2.5)), alpha=alpha,
                      zorder=1)


def collect(amplitude):
    """Every sample fitted system by system, ready to plot."""
    out = []
    for label, systems in D.corpus():
        systematic = P.systematic(label)
        rows = []
        for _, radius, g_bar, g_obs, sigma in systems:
            radius = np.asarray(radius, float)
            g_bar = np.asarray(g_bar, float)
            g_obs = np.asarray(g_obs, float)
            sigma = np.broadcast_to(np.asarray(sigma, float), radius.shape).copy()
            rows.append(((g_bar, g_obs, sigma),
                         _fit_point_mass(radius, g_bar, g_obs, sigma, amplitude,
                                         systematic)))
        out.append((label, len(systems), _gather(rows, C.SI_PER_CODE)))

    systematic = P.systematic("X-COP")
    rows = []
    for _, radius, g_bar, g_obs, sigma in D.load_xcop():
        rows.append(((g_bar, g_obs, sigma),
                     _fit_capped_vicinity(radius, g_bar, g_obs, sigma, amplitude,
                                          systematic)))
    out.append(("X-COP", len(rows), _gather(rows, 1.0)))
    return out


def overview(amplitude=None):
    """Draw and write ``figures/overview_pred.png``."""
    if amplitude is None:
        from . import tables
        amplitude, _ = tables.fit_amplitude()
    data = collect(amplitude)

    columns, rows_of_panels = 4, 3
    fig, ax = plt.subplots(rows_of_panels, columns,
                           figsize=(2.95 * columns, 3.35 * rows_of_panels), squeeze=False)
    for i in range(len(data), rows_of_panels * columns):
        ax[i // columns][i % columns].axis("off")

    for i, (name, n_systems, panel) in enumerate(data):
        axes = ax[i // columns][i % columns]
        # The limits are set by the content and not by the data alone: a model that runs
        # away has to be visible. On the ultra-diffuse galaxies Milgromian dynamics
        # predicts an order of magnitude above the observations, and that is the result.
        values = np.concatenate([panel["g_obs"]]
                                + [panel[k + t] for k, _, _, _ in MODELS
                                   for t in ("_low", "_high")])
        values = values[np.isfinite(values) & (values > 0)]
        low = min(values.min() / 1.42, FLOOR.get(name, np.inf))
        high = values.max() * 1.42
        _diagonal(axes, low, high, first=(i == 0))

        g_obs, sigma = panel["g_obs"], panel["sigma"]
        x_error = [g_obs * (1 - 10.0**(-sigma)), g_obs * (10.0**sigma - 1)]
        roomy = len(g_obs) <= 300
        for key, _, colour, legend in MODELS:
            y, low_y, high_y = panel[key], panel[key + "_low"], panel[key + "_high"]
            axes.errorbar(g_obs, y, xerr=x_error, yerr=[y - low_y, high_y - y], fmt="o",
                          ms=5.0 if roomy else 3.4, mew=0, color=colour, ecolor=colour,
                          elinewidth=0.55, capsize=0, alpha=0.72, zorder=4,
                          label=legend if i == 0 else None)
        _dress(axes, low, high)
        axes.set_title("%s   %d syst., %d pts" % (name, n_systems, len(g_obs)),
                       fontsize=8.5)
        axes.text(0.045, 0.955,
                  "rms [dex]\n" + "\n".join("%-4s %.2f" % (short, _root_mean_square(
                      g_obs, panel[key])) for key, short, _, _ in MODELS),
                  transform=axes.transAxes, fontsize=7, va="top", family="monospace",
                  linespacing=1.2, zorder=10,
                  bbox=dict(fc="white", ec="0.75", lw=0.5, alpha=0.95, pad=2.0))

    handles, labels = ax[0][0].get_legend_handles_labels()
    legend_axes = ax[rows_of_panels - 1][columns - 1]
    legend_axes.legend(handles, labels, loc="center", fontsize=9, frameon=False,
                       markerscale=3.0, handlelength=2.2)
    legend_axes.text(0.5, 0.13,
                     r"horizontal: $\sigma$ of the observation" "\n"
                     "vertical: 68% region of the model parameters\n"
                     r"($\Delta\chi^2\leq1$ for $k=1$, $\leq2.30$ for $k=2$;" "\n"
                     "MOND at canonical $a_0$ has none: $k=0$)\n"
                     r"dashed lines: $\pm0.2$ and $\pm0.4$ dex",
                     transform=legend_axes.transAxes, ha="center", va="top",
                     fontsize=8, color="0.3")
    fig.supxlabel(r"$g_{\rm obs}\ \ [\mathrm{m\,s^{-2}}]$", fontsize=12, y=0.018)
    fig.supylabel(r"$g_{\rm pred}\ \ [\mathrm{m\,s^{-2}}]$", fontsize=12, x=0.008)
    fig.subplots_adjust(left=0.052, right=0.995, top=0.978, bottom=0.052,
                        wspace=0.04, hspace=0.20)

    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "overview_pred.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
