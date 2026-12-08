"""Checks the output against the values the paper prints.

The identities and the sample counts run in a second. The table comparison reads what
``run_all.py`` wrote, so run that first:

    python run_all.py
    python tests/test_published_values.py        (or: python -m pytest tests)

Plain asserts throughout, so it needs nothing beyond the packages the analysis already
uses. Every function whose name starts with ``test_`` is run.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hyperconical import constants as C          # noqa: E402
from hyperconical import data as D               # noqa: E402
from hyperconical import model as M              # noqa: E402
from hyperconical import parameters as P         # noqa: E402

TABLES = P.ROOT / "tables"


def close(a, b, rel=1e-9, abs_=0.0):
    return np.all(np.isclose(a, b, rtol=rel, atol=abs_))


# ---------------------------------------------------------------- the geometry
def test_published_parametrisation_is_the_upper_edge_of_the_domain():
    """At gamma_min = gamma_U = pi/3 the vacuum expansiveness is the published 1/6."""
    assert close(C.GAMMA_MIN_HIGH, math.pi / 3)
    assert close(M.vacuum_offset(C.GAMMA_MIN_HIGH), 1.0 / 6.0)


def test_lower_edge_is_where_the_central_angle_in_vacuum_vanishes():
    """sin^2 gamma_cen(0) = 3 sin^2 gamma_min - 5/4 = 0 gives arcsin sqrt(5/12)."""
    assert close(3 * math.sin(C.GAMMA_MIN_LOW)**2 - 5.0 / 4.0, 0.0, abs_=1e-12)
    assert round(C.GAMMA_MIN_LOW / math.pi, 4) == 0.2233   # as the paper prints it


def test_the_anomaly_is_bounded_over_the_domain():
    """q = cos gamma_sys / gamma_sys cannot exceed its value at the lower edge, 1.088."""
    assert close(math.cos(C.GAMMA_MIN_LOW) / C.GAMMA_MIN_LOW, 1.088, abs_=5e-4)


def test_the_two_chains_agree_where_the_vicinity_is_a_point():
    """The general chain at gamma_min = pi/3 is the published parametrisation."""
    radius = np.array([5.0, 20.0, 80.0])
    g_bar = np.array([3e3, 4e2, 5e1])
    assert close(M.hyperconical(radius, g_bar, 0.7, C.GAMMA_MIN_HIGH),
                 M.published(radius, g_bar, 0.7), rel=1e-12)


def test_milgromian_recovers_the_newtonian_and_deep_limits():
    deep = M.milgromian(np.array([1e-4 * P.MILGROMIAN_SCALE]), P.MILGROMIAN_SCALE)
    newtonian = M.milgromian(np.array([1e6 * P.MILGROMIAN_SCALE]), P.MILGROMIAN_SCALE)
    assert close(deep[0], math.sqrt(1e-4) * P.MILGROMIAN_SCALE, rel=1e-2)
    assert close(newtonian[0], 1e6 * P.MILGROMIAN_SCALE, rel=1e-6)


def test_the_dilution_grid_has_a_node_at_unity():
    """s = 1 is the pivot of the symmetry and has to fall on a node, not between two."""
    assert np.any(P.DILUTION_GRID == 1.0)


def test_the_stellar_to_halo_relation_inverts():
    for halo_mass in (1e11, 1e12, 5e13):
        stellar = M.stellar_mass_of_halo(halo_mass)
        assert close(M.halo_of_stellar_mass(stellar), halo_mass, rel=1e-6)


# ---------------------------------------------------------------- the corpus
def test_the_samples_hold_the_published_counts():
    """211 systems and 3936 measurements, sample by sample, as Table 1 prints them."""
    expected = {"SPARC": (153, 3166), "Gastaldello": (16, 240), "HIFLUGCS": (6, 96),
                "CLASH": (20, 84), "KiDS-1000": (4, 60), "gal-gal WL": (4, 20),
                "UDGs": (1, 6), "MIGHTEE": (1, 4), "Milky Way": (1, 151),
                "X-COP": (5, 109)}
    found = {label: (len(systems), int(sum(len(np.atleast_1d(s[1])) for s in systems)))
             for label, systems in D.corpus()}
    xcop = D.load_xcop()
    found["X-COP"] = (len(xcop), int(sum(len(s[1]) for s in xcop)))
    assert found == expected
    assert sum(n for n, _ in found.values()) == 211
    assert sum(p for _, p in found.values()) == 3936


def test_every_sample_declares_a_systematic():
    for label, _ in D.corpus():
        P.systematic(label)
    P.systematic("X-COP")


# ---------------------------------------------------------------- the tables
#: Table 1 as the manuscript prints it.
PUBLISHED_SAMPLES = r"""
SPARC & H\,\textsc{i}/H$\alpha$ curves & $153$ & $3166$ & \citet{Lelli2016SPARC}
Gastaldello & X-ray hydrostatic groups & $16$ & $240$ & \citet{Gastaldello2007}
HIFLUGCS & X-ray hydrostatic clusters & $6$ & $96$ & \citet{Reiprich2002,MonjoBanik2025}
CLASH & lensing $+$ X-ray $+$ BCG stars & $20$ & $84$ & \citet{Tian2020,Umetsu2016}
KiDS-1000 & stacked weak lensing & $4$ & $60$ & \citet{Brouwer2021}
gal-gal WL & stacked weak lensing & $4$ & $20$ & \citet{Mistele2024}
UDGs & H\,\textsc{i} outer points & $1$ & $6$ & \citet{ManceraPina2022}
MIGHTEE & H\,\textsc{i} resolved kinematics & $1$ & $4$ & \citet{Ponomareva2021,Wang2016}
Milky Way & radial kinematics & $1$ & $151$ & \citet{Eilers2019,Wang2026}
X-COP & X-ray hydrostatic clusters$^{a}$ & $5$ & $109$ & \citet{Eckert2022}
Total & - & $211$ & $3936$ & -
"""

#: Table 2 as the manuscript prints it.
PUBLISHED_VICINITY = r"""
\quad $s=1$, $\gamma_{\min}=\pi/3$ & $0$ & --- & $13.0^{+2.9}_{-5.6}$
\quad $s=1$$^{a}$ & $1$ & $r_{\rm vic}$ & $9.34^{+4.43}_{-3.54}$
\quad $s=1$, $\gamma_{\min}$ free & $2$ & $r_{\rm vic},\ \gamma_{\min}$ & $1.71^{+1.80}_{-0.35}$$^{\dagger}$
\quad all free & $3$ & $s,\ r_{\rm vic},\ \gamma_{\min}$ & $1.85^{+2.04}_{-0.32}$$^{\dagger}$
\quad MOND, $a_0$ canonical & $0$ & --- & $69.8^{+9.9}_{-17.4}$
\quad $a$-MOND & $1$ & $a/a_0$ & $9.46^{+1.97}_{-3.87}$
\quad NFW$+$2h & $1$ & $M_h$ & $2.08^{+0.92}_{-1.29}$
"""

#: Table 3 as the manuscript prints it.
PUBLISHED_FITS = r"""
SPARC [153] & \twoval{$0.35(15)$}{$3.3(16)$} & $0.74^{+1.69}_{-0.47}$\,[93] & \twoval{$<0.3$}{$3.6(14)$} & $0.25(5)$ & $0.82^{+1.79}_{-0.53}$\,[1] & $<0.9$ & $1.15^{+4.11}_{-0.84}$\,[39] & $1.77^{+4.45}_{-1.16}$\,[20]
Gastaldello [16] & \twoval{$0.92(9)$}{$1.000(14)$} & $2.17^{+5.96}_{-1.46}$\,[0] & $1.1(3)$ & ${\rm edge}^{\dagger}$ & $1.38^{+0.90}_{-0.80}$\,[1] & $7(4)\times10^{1}$ & $0.20^{+0.25}_{-0.15}$\,[15] & $15.2^{+17.4}_{-7.6}$\,[0]
HIFLUGCS [6] & \twoval{$0.56(6)$}{$1.000(14)$} & $1.60^{+4.60}_{-0.66}$\,[0] & $1.9(7)$ & ${\rm edge}^{\dagger}$ & $1.08^{+4.11}_{-0.49}$\,[1] & $1.0(3)\times10^{3}$ & $0.68^{+0.73}_{-0.58}$\,[5] & $15.0^{+9.2}_{-10.0}$\,[0]
CLASH [20] & $1.000(14)$ & $12.2^{+7.0}_{-5.3}$\,[0] & \twoval{$0.8353$}{$1.000(14)$} & ${\rm edge}^{\dagger}$ & $3.55^{+3.15}_{-2.66}$\,[0] & $1.5(9)\times10^{3}$ & $0.15^{+0.45}_{-0.12}$\,[20] & $45.6^{+15.4}_{-19.6}$\,[0]
KiDS-1000 per bin [4] & $0.45(8)$ & $1.36^{+0.29}_{-0.60}$\,[4] & $0.45(7)$ & $0.333(4)$ & $1.42^{+0.36}_{-0.65}$\,[0] & $2.1(9)$ & $4.84^{+0.89}_{-1.24}$\,[0] & $5.47^{+1.42}_{-2.31}$\,[0]
gal-gal WL [4] & $2.79(8)$ & $1.00^{+1.04}_{-0.54}$\,[2] & $2.79(8)$ & $0.3333(4)$ & $1.33^{+1.39}_{-0.72}$\,[0] & $1.3(7)$ & $1.61^{+1.05}_{-0.70}$\,[0] & $1.00^{+1.00}_{-0.42}$\,[2]
UDGs [1] & $0.018(8)$ & $1.47^{+0.60}_{-0.49}$\,[1] & $0.016(7)$ & $0.29(5)$ & $1.84^{+0.75}_{-0.62}$\,[0] & $0.001$ & $1.92^{+0.63}_{-0.66}$\,[0] & $32.7^{+6.9}_{-6.6}$\,[0]
MIGHTEE [1] & \twoval{$0.15(5)$}{$6.72(9)$} & $4.06^{+1.03}_{-2.58}$\,[0] & \twoval{$0.1123(16)$}{$9(3)$} & ${\rm edge}^{\dagger}$ & $5.78^{+2.59}_{-3.03}$\,[0] & $0.05743$ & $1.38^{+0.54}_{-0.61}$\,[1] & $7.86^{+5.73}_{-5.73}$\,[0]
Milky Way radial [1] & \twoval{$0.407(6)$}{$2.46(3)$} & $2.31^{+0.35}_{-0.31}$\,[0] & \twoval{$0.30(2)$}{$3.27(8)$} & $0.225(10)$ & $2.32^{+0.35}_{-0.31}$\,[0] & $1.769$ & $2.46^{+0.41}_{-0.32}$\,[0] & $2.15^{+0.37}_{-0.35}$\,[1]
Maximum / [sum leads]& --- & $12.2$\, / [100] & --- & --- & $5.78$\, / [3] & --- & $4.84$\, / [80] & $45.6$\, / [23]
"""

PUBLISHED = (("table_samples.tex", PUBLISHED_SAMPLES),
             ("table_vicinity.tex", PUBLISHED_VICINITY),
             ("table_fits.tex", PUBLISHED_FITS))


def _rows(text):
    """Data rows with the typesetting that belongs to the .tex removed."""
    out = []
    for line in text.strip().split("\n"):
        line = line.split(chr(92) * 2)[0]
        line = line.replace(chr(92) + "mathbf", "").replace(chr(92) + "addlinespace", "")
        line = re.sub(r"[{}]", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line and "&" in line:
            out.append(line)
    return out


def _compare(name, published):
    path = TABLES / name
    assert path.exists(), "run `python run_all.py` first: %s is not there" % name
    generated = _rows(path.read_text(encoding="utf-8"))
    expected = _rows(published)
    assert len(generated) == len(expected), \
        "%s has %d rows, the paper has %d" % (name, len(generated), len(expected))
    for got, want in zip(generated, expected):
        assert got == want, "%s\n  code : %s\n  paper: %s" % (name, got, want)


def test_table_samples_matches_the_paper():
    _compare(*PUBLISHED[0])


def test_table_vicinity_matches_the_paper():
    _compare(*PUBLISHED[1])


def test_table_fits_matches_the_paper():
    _compare(*PUBLISHED[2])


def main():
    checks = sorted((name, obj) for name, obj in globals().items()
                    if name.startswith("test_") and callable(obj))
    failed = 0
    for name, check in checks:
        try:
            check()
            print("ok     %s" % name)
        except AssertionError as problem:
            failed += 1
            print("FAILED %s\n       %s" % (name, problem))
    print("\n%d checks, %d failed" % (len(checks), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
