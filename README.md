# Hyperconical gravity from galaxy to cluster scales

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24971553.svg)](https://doi.org/10.5281/zenodo.24971553)

Reproduction package for the paper of the same name by Robert Monjo. It reads the
published measurements in `data/`, fits every model the paper scores, and writes the three
tables and the figure of the manuscript.

## What the paper does

The radial acceleration relation of disc galaxies does not extend to galaxy clusters: the
acceleration scale fitted to cluster lensing is more than an order of magnitude above the
galactic one. Hyperconical modified gravity obtains a system-dependent scale instead of a
universal one, from the angle at which a system is projected in an expanding universe, and
it introduces no new constant: the scale is `2c/t_0`, set by the cosmic age. The paper
repeats the derivation of that angle with its saturation value `gamma_min` free, fits the
one- and two-parameter forms to 211 systems and 3936 measurements, and scores them against
Milgromian dynamics and against an NFW halo with a two-halo term on the same statistic.

## Running it

```
pip install -r requirements.txt
python run_all.py
```

About four minutes on one core. Outputs land in `tables/` and `figures/`, and every input
comes from `data/`: nothing is downloaded and nothing is read from outside the directory.

```
python run_all.py --table 1        one table alone
python run_all.py --tables-only    skip the figure
python -m pytest tests             check the output against the published values
```

## What produces what

| Output | In the paper | Content |
|---|---|---|
| `tables/table_samples.tex` | Table 1 | Systems and points of each sample, with the tracer and the source |
| `tables/table_vicinity.tex` | Table 2 | The nested chain fitted to the five X-COP clusters, and three comparison models |
| `tables/table_fits.tex` | Table 3 | Every sample against every model on the common statistic |
| `figures/overview_pred.png` | Figure 1 | Predicted against measured acceleration, one panel per sample |

`tests/test_published_values.py` holds the rows as the manuscript prints them and compares
them with the rows the code writes, so a change that moves a published number fails the
test instead of passing unnoticed.

## Layout

```
hyperconical/
    constants.py    universal constants and unit conversions, and nothing else
    parameters.py   reads parameters.json and builds the search grids
    data.py         one reader per sample
    model.py        the acceleration laws
    vicinity.py     the s/r_m chain, where the vicinity is an enclosed mass
    fitting.py      the common statistic, the grid searches and the resampling
    formatting.py   how a number reaches a table cell
    tables.py       the three tables
    figures.py      the figure
parameters.json     every number that is not a universal constant, with unit and source
data/               the published measurements, one file per source
```

`parameters.json` is where a reader checks what was assumed. Each entry carries the value,
its unit and the publication or the section of the paper that fixes it. Code holds only
universal constants, unit conversions and the definition of a model.

## The data

Every file in `data/` is published data, taken from the source named below and reformatted
to plain text without changing a value. None of it is a simulation catalogue, and none of
it is redistributed under a licence that forbids it. Cite the source, not this repository,
when you use a measurement.

| File | Sample | Source |
|---|---|---|
| `data/sparc_lelli2016.mrt` | SPARC rotation curves | Lelli, McGaugh & Schombert (2016), AJ 152, 157. Machine-readable table of the SPARC database. |
| `data/sparc_quality_lelli2019.txt` | SPARC quality sample | Lelli, McGaugh, Schombert, Desmond & Katz (2019), MNRAS 484, 3267. Membership and inclination only. |
| `data/gastaldello2007.csv` | X-ray groups | Gastaldello et al. (2007), ApJ 669, 158, Table 4: NFW virial quantities at the selected overdensity. |
| `data/clusterRAR.dat` | HIFLUGCS clusters | Reiprich & Boehringer (2002), ApJ 567, 716, as compiled for the radial acceleration relation by Monjo & Banik (2025), ApJ 992, 35. |
| `data/xcop_gbar_gobs_5.txt` | X-COP clusters | Eckert et al. (2022), A&A 662, A123, files `gbar_gobs_<cluster>.fits`. The five clusters that publish measured bins, 109 points. |
| `data/clash_tian2020_fig2.dat` | CLASH clusters | Tian, Umetsu, Ko, Donahue & Chiu (2020), ApJ 896, 70. VizieR J/ApJ/896/70, `fig2.dat`. |
| `data/kids_rar_brouwer2021.txt` | KiDS-1000 lensing | Brouwer et al. (2021), A&A 650, A113. Four stellar-mass bins of fifteen radial points. |
| `data/mistele_gg_wl.txt` | Galaxy-galaxy lensing | Mistele, McGaugh, Lelli, Schombert & Li (2024), ApJ 969, L3, Table 1. Four stacked mass bins of five points. |
| `data/udg_manceraPina2022.txt` | Ultra-diffuse galaxies | Mancera Pina et al. (2022), MNRAS 512, 3230. The outer rotation-curve point of six gas-rich galaxies. |
| `data/mightee_ponomareva2021_udg.dat` | MIGHTEE-H I | Ponomareva et al. (2021), MNRAS 508, 1195. VizieR J/MNRAS/508/1195, `tablem.dat`. Four galaxies with resolved kinematics. |
| `data/mw_radial_catalog.csv` | Milky Way rotation curve | A compilation whose `dataset` column names the origin of every point: Eilers et al. (2019), ApJ 871, 120, adjusted as in McGaugh (2019); the curve of Wang et al. (2026); terminal velocities of McClure-Griffiths & Dickey in the first and fourth quadrants; and Cepheids from Feng et al. (2026). |
| `data/MW2018model.dat` | Milky Way baryons | McMillan (2017), MNRAS 465, 76. Bulge, gas and disc circular speeds of the mass model. |

The Gaussian-process reconstruction of the seven X-COP clusters without published bins is
not included, because the analysis uses only measured points. The vertical potential of the
Milky Way belongs to a companion work and does not enter any table of this paper.

## The two chains

The vicinity density enters the expansiveness as `eps_H^2 = eps_H^2(0) + rho_vic/rho_vac`,
and there are two ways to evaluate it.

Eight of the ten samples use the point-mass chain of `model.py`, where the system is a
point of mass `M_b` and `xi_s^2 = 1/s^3 + (eps_H0^2/2)(v_H/v_N)^2` with one dilution ratio
`s` per system.

X-COP uses the chain of `vicinity.py`, where the baryonic mass enclosed within a matter
radius `r_m` is diluted over a sphere of radius `r_g = s r_m`. It is the only sample whose
radial coverage resolves the difference, and the cap `r_m = min(r, r_vic)` is what keeps
`s` and `r_m` from collapsing into one effective parameter.

## Reproducibility of the intervals

A sample that holds several systems quotes the 16 to 84 spread between them. A sample that
holds one quotes the spread of 400 bootstrap resamples of its points, drawn from a single
generator seeded in `parameters.json`. The samples are therefore drawn in the order of
`data.corpus()`, which is the order `run_all.py` uses; a partial run reproduces the
published widths only if it covers the same samples in the same order. The central value of
every cell is the fit to the real data, so resampling never moves a published value.

## Citing

Cite the paper for the results, and for a measurement the source listed above. The code is
under the MIT licence.
