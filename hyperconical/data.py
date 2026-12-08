"""Readers for the eleven samples.

Every reader returns a list of systems, one entry per independent fit, in the form

    (name, radius_kpc, g_bar, g_obs, sigma_dex)

with the accelerations in code units, (km/s)^2/kpc, and the uncertainty in dex on
log10 g_obs. A sample whose galaxies are fitted jointly with a single dilution ratio,
such as the ultra-diffuse ones, returns a single entry holding all of its points.

The provenance and licence of each input file are in the README.
"""
import csv

import numpy as np

from . import constants as C
from . import parameters as P

DATA = P.ROOT / "data"


def _nfw_shape(x):
    """ln(1+x) - x/(1+x), the enclosed-mass shape of an NFW profile."""
    return np.log1p(x) - x / (1.0 + x)


# ---------------------------------------------------------------- SPARC
def _sparc_usable():
    """The galaxies of Lelli et al. (2019) that the radial acceleration relation uses.

    Curves of quality 3 and the most face-on ones are already out of that list, and so is
    the inclination cut at thirty degrees: the lowest inclination in the file is exactly
    thirty, so imposing it again with a strict inequality would drop four galaxies the
    source keeps.
    """
    keep = set()
    with (DATA / "sparc_quality_lelli2019.txt").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("\t")
            if line.startswith("#") or len(parts) < 5 or parts[0].strip() in ("Name", ""):
                continue
            keep.add(parts[0].strip())
    return keep


_SPARC_COLUMNS = [(19, 25), (26, 32), (33, 38), (39, 45), (46, 52), (53, 59)]


def _read_sparc_rows():
    """Radius, observed speed, its error, and the gas, disc and bulge speeds."""
    names, rows = [], []
    with (DATA / "sparc_lelli2016.mrt").open(encoding="utf-8") as fh:
        for line in fh:
            if len(line) < 59:
                continue
            try:
                rows.append([float(line[a:b]) for a, b in _SPARC_COLUMNS])
            except ValueError:
                continue
            names.append(line[0:11].strip())
    return np.array(names), np.array(rows).T


def load_sparc():
    """Rotation curves of Lelli, McGaugh & Schombert (2016)."""
    upsilon_disc = P.sample("SPARC", "mass_to_light_disc")
    upsilon_bulge = P.sample("SPARC", "mass_to_light_bulge")
    sigma = P.sample("SPARC", "point_uncertainty")
    minimum = P.sample("SPARC", "minimum_radii")

    names, (radius, v_obs, _, v_gas, v_disc, v_bulge) = _read_sparc_rows()
    v_bar2 = v_gas * np.abs(v_gas) + upsilon_disc * v_disc**2 + upsilon_bulge * v_bulge**2
    keep = _sparc_usable()
    out = []
    for galaxy in np.unique(names):
        if galaxy not in keep:
            continue
        m = (names == galaxy) & (radius > 0) & (v_obs > 0) & (v_bar2 > 0)
        if m.sum() < minimum:
            continue
        r = radius[m]
        out.append((galaxy, r, v_bar2[m] / r, v_obs[m]**2 / r, sigma))
    return out


def sparc_stellar_masses():
    """Stellar mass of each galaxy, from the disc and bulge speeds at the outermost radius."""
    upsilon_disc = P.sample("SPARC", "mass_to_light_disc")
    upsilon_bulge = P.sample("SPARC", "mass_to_light_bulge")
    names, (radius, _, _, _, v_disc, v_bulge) = _read_sparc_rows()
    v_star2 = upsilon_disc * v_disc**2 + upsilon_bulge * v_bulge**2
    best = {}
    for name, r, v2 in zip(names, radius, v_star2):
        if r > 0 and v2 > 0 and best.get(name, (0.0, 0.0))[0] < r:
            best[name] = (r, v2 * r / C.G_CODE)
    return {name: mass for name, (_, mass) in best.items()}


# ---------------------------------------------------------------- X-ray groups
def load_gastaldello():
    """Hydrostatic groups of Gastaldello et al. (2007), reconstructed from their NFW fits."""
    sigma = P.sample("Gastaldello", "point_uncertainty")
    n_radii = P.sample("Gastaldello", "radii_per_group")
    inner_fraction = P.sample("Gastaldello", "inner_radius_fraction")
    inner_floor = P.sample("Gastaldello", "inner_radius_floor")
    baryon_cut = P.sample("Gastaldello", "baryon_fraction_cut")

    out = []
    with (DATA / "gastaldello2007.csv").open(encoding="utf-8") as fh:
        for record in csv.DictReader(line for line in fh if not line.startswith("#")):
            r_s = float(record["r_s_kpc"])
            concentration = float(record["c"])
            r_delta = float(record["r_Delta_kpc"])
            m_delta = float(record["M_Delta_1e13"]) * 1e13
            m_gas = float(record["M_gas_1e13"]) * 1e13
            try:
                m_star = float(record.get("M_star_1e11") or "nan") * 1e11
            except ValueError:
                m_star = float("nan")
            if not np.isfinite(m_star):
                m_star = 0.0
            r = np.geomspace(max(inner_fraction * r_s, inner_floor), r_delta, n_radii)
            m_tot = m_delta * _nfw_shape(r / r_s) / _nfw_shape(concentration)
            m_bar = (m_gas / m_delta) * m_tot + m_star
            ok = (m_bar < baryon_cut * m_tot) & (m_bar > 0)
            if ok.sum() < 3:
                continue
            r_ok = r[ok]
            out.append((record["name"], r_ok,
                        C.G_CODE * m_bar[ok] / r_ok**2,
                        C.G_CODE * m_tot[ok] / r_ok**2, sigma))
    return out


def load_hiflugcs():
    """Hydrostatic clusters of Reiprich & Boehringer (2002) as compiled by Monjo & Banik (2025)."""
    rows = {}
    with (DATA / "clusterRAR.dat").open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            rows.setdefault(parts[0], []).append([float(x) for x in parts[2:7]])
    out = []
    for name, values in rows.items():
        a = np.array(values)
        if len(a) < 4:
            continue
        r = a[:, 0]
        out.append((name, r, 10**a[:, 1] / C.SI_PER_CODE, 10**a[:, 2] / C.SI_PER_CODE,
                    (a[:, 3] + a[:, 4]) / 2.0))
    return out


def load_xcop():
    """The five X-COP clusters of Eckert et al. (2022) with published bins.

    Returns the measured pairs as the other readers do. The baryons are the published
    GBAR, gas plus brightest cluster galaxy, and the observation the published GOBS.
    """
    rows = {}
    order = []
    with (DATA / "xcop_gbar_gobs_5.txt").open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if parts[0] not in rows:
                rows[parts[0]] = []
                order.append(parts[0])
            rows[parts[0]].append([float(x) for x in parts[1:]])
    out = []
    for name in order:
        a = np.array(rows[name])
        o = np.argsort(a[:, 0])
        r, g_bar, g_obs = a[o, 0], a[o, 1], a[o, 3]
        low, high = a[o, 4], a[o, 5]
        sigma = (np.log10(g_obs + high)
                 - np.log10(np.maximum(g_obs - low, g_obs * 1e-3))) / 2.0
        out.append((name, r, g_bar, g_obs, np.maximum(sigma, 1e-3)))
    return out


# ---------------------------------------------------------------- lensing
def _kids_baryonic_masses():
    """Stellar plus cold gas mass of each KiDS-1000 bin."""
    stellar = np.array(P.sample("KiDS-1000", "stellar_masses"))
    slope = P.sample("KiDS-1000", "cold_gas_slope")
    intercept = P.sample("KiDS-1000", "cold_gas_intercept")
    return stellar, stellar * (1.0 + 10.0**(slope * np.log10(stellar) + intercept))


def load_kids():
    """KiDS-1000 stacked weak lensing of Brouwer et al. (2021), one entry per stellar-mass bin.

    The four bins are four populations, so each one carries its own dilution ratio, as each
    SPARC galaxy does.
    """
    table = np.genfromtxt(DATA / "kids_rar_brouwer2021.txt", comments="#")
    _, baryonic = _kids_baryonic_masses()
    binning = table[:, 0].astype(int)
    out = []
    for k in (1, 2, 3, 4):
        m = binning == k
        r = table[m, 1] * 1000.0
        g_bar = C.G_SI * baryonic[k - 1] * C.MSUN_KG / (r * C.KPC_M)**2 / C.SI_PER_CODE
        sigma = (np.log10(table[m, 4]) - np.log10(table[m, 3])) / 2.0
        out.append(("KiDS-bin%d" % k, r, g_bar, table[m, 2] / C.SI_PER_CODE, sigma))
    return out


def load_galaxy_galaxy_lensing():
    """Galaxy-galaxy weak lensing of Mistele et al. (2024), one entry per mass bin."""
    a = np.genfromtxt(DATA / "mistele_gg_wl.txt", comments="#")
    out = []
    for k in np.unique(a[:, 0]).astype(int):
        m = a[:, 0].astype(int) == k
        r = 10.0**a[m, 3]
        m_bar = 10.0**a[m, 2]
        v = a[m, 4]
        sigma_v = np.hypot(a[m, 5], a[m, 6])
        out.append(("ggWL-bin%d" % k, r, C.G_CODE * m_bar / r**2, v**2 / r,
                    2.0 * sigma_v / (v * C.LN10)))
    return out


def load_clash():
    """CLASH clusters of Tian et al. (2020), VizieR J/ApJ/896/70."""
    rows, order = {}, []
    with (DATA / "clash_tian2020_fig2.dat").open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if parts[0] not in rows:
                rows[parts[0]] = []
                order.append(parts[0])
            rows[parts[0]].append([float(x) for x in parts[1:6]])
    out = []
    for name in order:
        r, log_bar, log_tot, _, sigma = np.array(rows[name]).T
        out.append((name, r, 10.0**log_bar / C.SI_PER_CODE,
                    10.0**log_tot / C.SI_PER_CODE, sigma))
    return out


def load_ultra_diffuse():
    """Gas-rich ultra-diffuse galaxies of Mancera Pina et al. (2022).

    One outer point per galaxy, six of them, fitted jointly with a single dilution ratio:
    no galaxy has enough points for a fit of its own.
    """
    a = np.genfromtxt(DATA / "udg_manceraPina2022.txt", comments="#")
    r = a[:, 2]
    m_bar = 10.0**a[:, 1]
    v = a[:, 3]
    sigma_v = (a[:, 4] + a[:, 5]) / 2.0
    return ("UDGs", r, C.G_CODE * m_bar / r**2, v**2 / r, 2.0 * sigma_v / (v * C.LN10))


def load_mightee():
    """MIGHTEE-H I galaxies of Ponomareva et al. (2021), VizieR J/MNRAS/508/1195.

    Four galaxies, one point each, fitted jointly. The radius is not measured but taken
    from the size-mass relation of Wang et al. (2016).
    """
    sigma = P.sample("MIGHTEE", "point_uncertainty")
    helium = P.sample("MIGHTEE", "helium_correction")
    rows = []
    with (DATA / "mightee_ponomareva2021_udg.dat").open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([float(x) for x in line.split()[1:6]])
    log_hi, log_star, r, v, _ = np.array(rows).T
    m_bar = helium * 10.0**log_hi + 10.0**log_star
    return ("MIGHTEE", r, C.G_CODE * m_bar / r**2, v**2 / r, np.full(len(r), sigma))


def mightee_stellar_mass():
    """Total stellar mass of the four MIGHTEE galaxies."""
    total = 0.0
    with (DATA / "mightee_ponomareva2021_udg.dat").open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            total += 10.0**float(line.split()[2])
    return total


# ---------------------------------------------------------------- Milky Way
def load_milky_way():
    """Radial kinematics of Eilers et al. (2019) against the baryonic model of McMillan (2017)."""
    floor = P.sample("Milky Way", "velocity_uncertainty_floor")
    rows = []
    with (DATA / "mw_radial_catalog.csv").open(encoding="utf-8") as fh:
        for record in csv.DictReader(fh):
            rows.append((float(record["R_kpc"]), float(record["vc_kms"]),
                         float(record["sigma_v_kms"])))
    r = np.array([x[0] for x in rows])
    v_c = np.array([x[1] for x in rows])
    sigma_v = np.maximum(np.array([x[2] for x in rows]), floor)
    model = np.genfromtxt(DATA / "MW2018model.dat", comments="#")
    r_model = model[:, 0]
    v_bar = np.sqrt(np.maximum(model[:, 1]**2 + model[:, 2]**2 + model[:, 3]**2, 0.0))
    g_bar = np.interp(r, r_model, v_bar**2 / r_model)
    g_obs = v_c**2 / r
    return ("MW", r, g_bar, g_obs, (2 * v_c * sigma_v / r) / g_obs / C.LN10)


# ---------------------------------------------------------------- the corpus
def corpus():
    """The nine samples that Table 3 scores, in the order of the manuscript."""
    return [("SPARC", load_sparc()),
            ("Gastaldello", load_gastaldello()),
            ("HIFLUGCS", load_hiflugcs()),
            ("CLASH", load_clash()),
            ("KiDS-1000", load_kids()),
            ("gal-gal WL", load_galaxy_galaxy_lensing()),
            ("UDGs", [load_ultra_diffuse()]),
            ("MIGHTEE", [load_mightee()]),
            ("Milky Way", [load_milky_way()])]


def stellar_masses():
    """Stellar mass per system, where the source separates it from the gas.

    Without it the stellar-to-halo relation receives gas as well and returns a halo that is
    too large, which shows most in the gas-rich systems. A system that is absent falls back
    on its baryonic mass, and then its halo is an upper limit.
    """
    masses = dict(sparc_stellar_masses())
    for k, m in enumerate(P.sample("KiDS-1000", "stellar_masses"), start=1):
        masses["KiDS-bin%d" % k] = m
    masses["MIGHTEE"] = mightee_stellar_mass()
    masses["MW"] = P.sample("Milky Way", "stellar_mass")
    return masses
