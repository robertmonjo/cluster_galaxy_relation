"""The three tables of the manuscript, written as LaTeX rows ready to be included.

Each function writes one file under ``tables/`` and returns the rows it wrote, so that the
tests can compare them with the published ones without running LaTeX.
"""
import math

import numpy as np

from . import constants as C
from . import data as D
from . import fitting as F
from . import formatting as fmt
from . import model as M
from . import parameters as P
from . import vicinity as V

TABLES = P.ROOT / "tables"
BACKSLASH = chr(92)
ROW_END = BACKSLASH * 2

#: Tracer and reference of each sample, for Table 1.
TRACER = {
    "SPARC": (r"H\,\textsc{i}/H$\alpha$ curves", r"\citet{Lelli2016SPARC}"),
    "Gastaldello": ("X-ray hydrostatic groups", r"\citet{Gastaldello2007}"),
    "HIFLUGCS": ("X-ray hydrostatic clusters", r"\citet{Reiprich2002,MonjoBanik2025}"),
    "CLASH": (r"lensing $+$ X-ray $+$ BCG stars", r"\citet{Tian2020,Umetsu2016}"),
    "KiDS-1000": ("stacked weak lensing", r"\citet{Brouwer2021}"),
    "gal-gal WL": ("stacked weak lensing", r"\citet{Mistele2024}"),
    "UDGs": (r"H\,\textsc{i} outer points", r"\citet{ManceraPina2022}"),
    "MIGHTEE": (r"H\,\textsc{i} resolved kinematics", r"\citet{Ponomareva2021,Wang2016}"),
    "Milky Way": ("radial kinematics", r"\citet{Eilers2019,Wang2026}"),
    "X-COP": (r"X-ray hydrostatic clusters$^{a}$", r"\citet{Eckert2022}"),
}

#: The models Table 3 scores against each other, from fewest free parameters to most.
SCORED = ("one_parameter", "two_parameter", "two_halo", "milgromian")

#: Where Table 3 names a sample more precisely than Table 1, because there the reader needs
#: to know what one fit covers.
DISPLAY = {"KiDS-1000": "KiDS-1000 per bin", "Milky Way": "Milky Way radial"}


def _write(name, rows):
    TABLES.mkdir(exist_ok=True)
    (TABLES / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return rows


# ---------------------------------------------------------------- Table 1
def table_samples():
    """How many systems and how many points each sample contributes.

    Systems is the number of independent fits: a galaxy, a group, a cluster, or a bin of a
    stacked sample. The ultra-diffuse galaxies and MIGHTEE count as one system each,
    because their galaxies are fitted jointly with a single dilution ratio.
    """
    samples = D.corpus() + [("X-COP", D.load_xcop())]
    rows, total_systems, total_points = [], 0, 0
    for label, systems in samples:
        n = len(systems)
        points = int(sum(len(np.atleast_1d(s[1])) for s in systems))
        total_systems += n
        total_points += points
        tracer, reference = TRACER[label]
        rows.append(r"%s & %s & $%d$ & $%d$ & %s %s"
                    % (label, tracer, n, points, reference, ROW_END))
    rows.append(r"\midrule")
    rows.append(r"Total & - & $%d$ & $%d$ & - %s" % (total_systems, total_points, ROW_END))
    return _write("table_samples.tex", rows)


# ---------------------------------------------------------------- Table 2
#: The rows of Table 2, in the order the manuscript shows them: a nested chain in which
#: each row frees one more parameter, then the three comparison models.
VICINITY_ROWS = (
    ("no_parameter", r"$s=1$, $\gamma_{\min}=\pi/3$", 0, "---"),
    ("vicinity_radius", r"$s=1$$^{a}$", 1, r"$r_{\rm vic}$"),
    ("vicinity_angle", r"$s=1$, $\gamma_{\min}$ free", 2, r"$r_{\rm vic},\ \gamma_{\min}$"),
    ("all_free", r"all free", 3, r"$s,\ r_{\rm vic},\ \gamma_{\min}$"),
    ("milgromian", r"MOND, $a_0$ canonical", 0, "---"),
    ("milgromian_free", r"$a$-MOND", 1, "$a/a_0$"),
    ("two_halo", r"NFW$+$2h", 1, "$M_h$"),
)

VICINITY_HEADINGS = (
    (0, r"$s/r_m$-HMG, $\rho_{\rm vic}=M_b(<r_m)/(\frac{4}{3}\pi r_g^3)$, "
        r"$r_m=\min(r,r_{\rm vic})$, $r_g=s\,r_m$"),
    (4, r"comparison models"),
)


def _vicinity_variants(radius, g_bar, g_obs, sigma, systematic, amplitude):
    """chi^2_nu of every row of Table 2 for one cluster, and where the angle landed."""
    angle_high = C.GAMMA_MIN_HIGH
    chi2 = {}

    chi2["no_parameter"] = V.reduced_chi2(
        g_obs, V.acceleration(radius, g_bar, V.radii_capped(radius, 1.0, np.inf), angle_high),
        sigma, systematic, 0)

    chi2["vicinity_radius"] = min(
        V.reduced_chi2(g_obs,
                       V.acceleration(radius, g_bar, V.radii_capped(radius, 1.0, rv), angle_high),
                       sigma, systematic, 1)
        for rv in P.VICINITY_RADIUS_GRID)

    best_two = min(
        (V.reduced_chi2(g_obs,
                        V.acceleration(radius, g_bar, V.radii_capped(radius, 1.0, rv), g),
                        sigma, systematic, 2), rv, g, 1.0)
        for rv in P.VICINITY_RADIUS_GRID for g in P.VICINITY_ANGLE_GRID)
    chi2["vicinity_angle"] = best_two[0]

    best_three = min(
        (V.reduced_chi2(g_obs,
                        V.acceleration(radius, g_bar, V.radii_capped(radius, s, rv), g),
                        sigma, systematic, 3), rv, g, s)
        for rv in P.VICINITY_RADIUS_GRID[::2]
        for g in P.VICINITY_ANGLE_GRID_TABLE[::2]
        for s in P.VICINITY_DILUTION_GRID[::4])
    chi2["all_free"] = best_three[0]

    chi2["milgromian"] = V.reduced_chi2(
        g_obs, V.milgromian(g_bar, P.MILGROMIAN_SCALE_SI), sigma, systematic, 0)
    chi2["milgromian_free"] = min(
        V.reduced_chi2(g_obs, V.milgromian(g_bar, f * P.MILGROMIAN_SCALE_SI),
                       sigma, systematic, 1)
        for f in P.VICINITY_SCALE_GRID)

    g_bar_code = g_bar / C.SI_PER_CODE
    g_obs_code = g_obs / C.SI_PER_CODE
    _, halo_mass = F.fit_two_halo(radius, g_bar_code, g_obs_code, sigma, amplitude)
    chi2["two_halo"] = V.reduced_chi2(
        g_obs, (g_bar_code + M.nfw_two_halo(radius, halo_mass, amplitude)) * C.SI_PER_CODE,
        sigma, systematic, 1)
    return chi2, best_two, best_three


def table_vicinity(amplitude):
    """Table 2: the nested chain fitted to the five X-COP clusters with published bins."""
    clusters = D.load_xcop()
    systematic = P.systematic("X-COP")
    gathered = {key: [] for key, _, _, _ in VICINITY_ROWS}
    at_edge = {"vicinity_angle": 0, "all_free": 0}

    for _, radius, g_bar, g_obs, sigma in clusters:
        chi2, best_two, best_three = _vicinity_variants(radius, g_bar, g_obs, sigma,
                                                        systematic, amplitude)
        for key in gathered:
            gathered[key].append(chi2[key])
        at_edge["vicinity_angle"] += int(abs(best_two[2] - C.GAMMA_MIN_LOW) < 1e-6)
        at_edge["all_free"] += int(abs(best_three[2] - C.GAMMA_MIN_LOW) < 1e-6)

    headings = dict(VICINITY_HEADINGS)
    rows = []
    for i, (key, label, k, parameters) in enumerate(VICINITY_ROWS):
        if i in headings:
            rows.append(r"\multicolumn{4}{l}{\emph{%s}} %s" % (headings[i], ROW_END))
        dagger = r"$^{\dagger}$" if at_edge.get(key) else ""
        rows.append(r"\quad %s & $%d$ & %s & $%s$%s %s"
                    % (label, k, parameters,
                       fmt.interval(np.array(gathered[key])), dagger, ROW_END))
    return _write("table_vicinity.tex", rows)


# ---------------------------------------------------------------- Table 3
def _two_basins(values, pick=None):
    """The two basins of s stacked, or one figure where only one is populated."""
    values = np.asarray(values, float)
    step = lambda x: float(x) * (P.DILUTION_GRID[1] / P.DILUTION_GRID[0] - 1.0)
    if pick is not None:
        parts = []
        for p in sorted(pick if isinstance(pick, (list, tuple)) else [pick]):
            half = values[values < 1] if p < 1 else values[values >= 1]
            parts.append(fmt.parenthesised(half, centre=p, floor=step(p)) if half.size
                         else fmt.parenthesised(p, error=step(p)))
    else:
        halves = [h for h in (values[values < 1], values[values >= 1]) if h.size]
        parts = [fmt.parenthesised(h, floor=step(np.median(h))) for h in halves]
    if len(parts) == 1:
        return "$%s$" % parts[0]
    return r"\twoval{$%s$}{$%s$}" % (parts[0], parts[1])


def _leads(per_system):
    """How many systems each model fits best; a tie goes to the model with fewer parameters."""
    counts = dict.fromkeys(SCORED, 0)
    for system in per_system:
        best, winner = None, None
        for key in SCORED:                      # SCORED runs from fewest parameters to most
            value = system[key]
            if value is None or value != value:
                continue
            if best is None or value < best - 1e-12:
                best, winner = value, key
        if winner:
            counts[winner] += 1
    return counts


def table_fits(amplitude, two_halo_fits):
    """Table 3: every sample against every model on the same statistic."""
    stellar = D.stellar_masses()
    edge_marker = r"{\rm edge}^{\dagger}"
    angle_step = float(P.ANGLE_GRID[1] - P.ANGLE_GRID[0]) / math.pi
    flat_angle = P.ANGLE_GRID[2] / math.pi      # the marker trips on the first two nodes

    rows = []
    for label, systems in D.corpus():
        systematic = P.systematic(label)
        fits = [F.fit_system(r, gb, go, np.asarray(sg), systematic)
                for _, r, gb, go, sg in systems]
        halo = two_halo_fits[label]

        if len(systems) == 1:
            name, radius, g_bar, g_obs, sigma = systems[0]
            boot = F.resample(radius, g_bar, g_obs, sigma, stellar.get(name),
                              amplitude, systematic)
            fit = fits[0]
            pick_one = F.basins(radius, g_bar, g_obs, sigma, C.GAMMA_MIN_HIGH, systematic)
            pick_two = F.basins(radius, g_bar, g_obs, sigma,
                                fit["two_parameter"]["gamma_min"] * math.pi, systematic)
            cell = dict(
                dilution_one=_two_basins(boot["dilution_one"], pick=pick_one),
                one_parameter=fmt.interval(boot["one_parameter"],
                                           centre=fit["one_parameter"]["chi2"]),
                dilution_two=_two_basins(boot["dilution_two"], pick=pick_two),
                gamma_min=(edge_marker if fit["two_parameter"]["gamma_min"] < flat_angle
                           else fmt.parenthesised(boot["gamma_min"],
                                                  centre=fit["two_parameter"]["gamma_min"],
                                                  floor=angle_step)),
                two_parameter=fmt.interval(boot["two_parameter"],
                                           centre=fit["two_parameter"]["chi2"]),
                milgromian=fmt.interval(boot["milgromian"], centre=fit["milgromian"]["chi2"]),
                two_halo=fmt.interval(boot["two_halo"], centre=halo[0][0]))
            medians = dict(one_parameter=[fit["one_parameter"]["chi2"]],
                           two_parameter=[fit["two_parameter"]["chi2"]],
                           milgromian=[fit["milgromian"]["chi2"]])
        else:
            angles = np.array([f["two_parameter"]["gamma_min"] for f in fits])
            cell = dict(
                dilution_one=_two_basins(np.array([f["one_parameter"]["dilution"] for f in fits])),
                one_parameter=fmt.interval([f["one_parameter"]["chi2"] for f in fits]),
                dilution_two=_two_basins(np.array([f["two_parameter"]["dilution"] for f in fits])),
                gamma_min=(edge_marker if np.median(angles) < flat_angle
                           else fmt.parenthesised(angles, floor=angle_step)),
                two_parameter=fmt.interval([f["two_parameter"]["chi2"] for f in fits]),
                milgromian=fmt.interval([f["milgromian"]["chi2"] for f in fits]),
                two_halo=fmt.interval([h[0] for h in halo]))
            medians = dict(one_parameter=[f["one_parameter"]["chi2"] for f in fits],
                           two_parameter=[f["two_parameter"]["chi2"] for f in fits],
                           milgromian=[f["milgromian"]["chi2"] for f in fits])

        medians["two_halo"] = [h[0] for h in halo]
        cell["halo_mass"] = fmt.parenthesised(np.array([h[1] for h in halo]) / 1e12)
        rows.append(dict(
            label=label, n=len(systems), cell=cell,
            median={k: float(np.median(v)) for k, v in medians.items()},
            per_system=[dict(one_parameter=fits[i]["one_parameter"]["chi2"],
                             two_parameter=fits[i]["two_parameter"]["chi2"],
                             two_halo=halo[i][0],
                             milgromian=fits[i]["milgromian"]["chi2"])
                        for i in range(len(systems))]))

    leads = [_leads(r["per_system"]) for r in rows]
    best = [min(SCORED, key=lambda k: r["median"][k]) for r in rows]
    out = []
    for row, lead, winner in zip(rows, leads, best):
        marked = {k: r"$%s$\,[%d]" % (row["cell"][k], lead[k]) for k in SCORED}
        marked[winner] = r"$\mathbf{%s}$\,[%d]" % (row["cell"][winner], lead[winner])
        out.append("%s [%d] & %s & %s & %s & $%s$ & %s & $%s$ & %s & %s %s %s"
                   % (DISPLAY.get(row["label"], row["label"]),
                      row["n"], row["cell"]["dilution_one"],
                      marked["one_parameter"], row["cell"]["dilution_two"],
                      row["cell"]["gamma_min"], marked["two_parameter"],
                      row["cell"]["halo_mass"], marked["two_halo"], marked["milgromian"],
                      ROW_END, r"\addlinespace[5pt]"))

    worst = {k: max(r["median"][k] for r in rows) for k in SCORED}
    totals = {k: sum(l[k] for l in leads) for k in SCORED}
    overall = min(SCORED, key=lambda k: worst[k])
    summary = {}
    for k in SCORED:
        text = "%.2f" % worst[k] if worst[k] < 10 else "%.1f" % worst[k]
        summary[k] = (r"$\mathbf{%s}$\, / [%d]" % (text, totals[k]) if k == overall
                      else r"$%s$\, / [%d]" % (text, totals[k]))
    out.append(r"\midrule")
    out.append("Maximum / [sum leads]& --- & %s & --- & --- & %s & --- & %s & %s %s"
               % (summary["one_parameter"], summary["two_parameter"],
                  summary["two_halo"], summary["milgromian"], ROW_END))
    _write("table_fits.tex", out)
    return out, rows


# ---------------------------------------------------------------- the two-halo amplitude
def fit_amplitude():
    """The single global fit of xi_0, and then one halo mass per system.

    The amplitude is fitted once over every system of the corpus and frozen, as the work it
    is taken from fits it once over its four bins, so that each system is left with k = 1.
    """
    stellar = D.stellar_masses()
    entries = []
    for label, systems in D.corpus():
        systematic = P.systematic(label)
        for name, radius, g_bar, g_obs, sigma in systems:
            radius = np.asarray(radius, float)
            g_bar = np.asarray(g_bar, float)
            sigma = np.broadcast_to(np.asarray(sigma, float), radius.shape)
            baryonic = float(np.max(g_bar * radius**2 / C.G_CODE))
            entries.append((label, name, systematic, radius, g_bar,
                            np.asarray(g_obs, float), sigma,
                            F.seed_halo_mass(baryonic, stellar.get(name))))
    amplitude = F.fit_two_halo_amplitude(
        [(e[2], e[3], e[4], e[5], e[6], e[7]) for e in entries])
    per_sample = {}
    for label, name, systematic, radius, g_bar, g_obs, sigma, _ in entries:
        chi2, halo_mass = F.fit_two_halo(radius, g_bar, g_obs, sigma, amplitude, systematic)
        per_sample.setdefault(label, []).append((chi2 / max(len(radius) - 1, 1), halo_mass))
    return amplitude, per_sample
