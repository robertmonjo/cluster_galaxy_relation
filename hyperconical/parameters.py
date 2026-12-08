"""Access to ``parameters.json`` and the search grids built from it.

Every number the analysis needs, other than a universal constant or a unit conversion, is
read from here. A missing key raises instead of falling back on a default, so that a
parameter cannot be silently dropped.
"""
import json
import math
from pathlib import Path

import numpy as np

from . import constants as C

ROOT = Path(__file__).resolve().parent.parent
PARAMETERS_FILE = ROOT / "parameters.json"

with PARAMETERS_FILE.open(encoding="utf-8") as _fh:
    PARAMETERS = json.load(_fh)


def value(*keys):
    """The ``value`` of a parameter, addressed by its path in the file."""
    node = PARAMETERS
    for k in keys:
        node = node[k]
    return node["value"] if isinstance(node, dict) and "value" in node else node


def _two_sided_log_grid(low, pivot, high, below, above):
    """A logarithmic grid in two halves that share the pivot as a node.

    The pivot has to fall exactly on a node: it is where the two solutions of the symmetry
    meet, and a system that converges there must be reported as the pivot and not as a
    neighbouring node, which would claim a precision the grid does not have.
    """
    return np.concatenate((np.logspace(math.log10(low), math.log10(pivot), below),
                           np.logspace(math.log10(pivot), math.log10(high), above)[1:]))


# ---------------------------------------------------------------- cosmology
COSMIC_AGE = value("cosmology", "cosmic_age")
MILGROMIAN_SCALE_SI = value("cosmology", "milgromian_scale")
MILGROMIAN_SCALE = MILGROMIAN_SCALE_SI / C.SI_PER_CODE
HUBBLE_HALO_MODELS = value("cosmology", "hubble_constant_halo_models")
MATTER_DENSITY = value("cosmology", "matter_density_parameter")
BARYON_FRACTION = value("cosmology", "cosmic_baryon_fraction")

# ---------------------------------------------------------------- search grids
_g = PARAMETERS["grids"]["dilution_ratio"]
DILUTION_GRID = _two_sided_log_grid(_g["low"], _g["pivot"], _g["high"],
                                    _g["steps_below_pivot"], _g["steps_above_pivot"])

ANGLE_GRID = np.linspace(C.GAMMA_MIN_LOW, C.GAMMA_MIN_HIGH,
                         value("grids", "saturation_angle", "steps"))

_a = PARAMETERS["grids"]["acceleration_scale"]
SCALE_GRID = np.logspace(math.log10(MILGROMIAN_SCALE * _a["low_factor"]),
                         math.log10(MILGROMIAN_SCALE * _a["high_factor"]), _a["steps"])

_r = PARAMETERS["grids"]["nfw_scale_radius"]
NFW_RADIUS_GRID = np.logspace(math.log10(_r["low"]), math.log10(_r["high"]), _r["steps"])

_d = PARAMETERS["grids"]["nfw_scale_density"]
NFW_DENSITY_GRID = np.logspace(math.log10(_d["low"]), math.log10(_d["high"]), _d["steps"])

# ---------------------------------------------------------------- resampling
BOOTSTRAP_RESAMPLES = value("bootstrap", "resamples")
BOOTSTRAP_SEED = value("bootstrap", "seed")
BOOTSTRAP_ANGLE_STRIDE = value("bootstrap", "angle_grid_stride")

# ---------------------------------------------------------------- per sample
SYSTEMATIC = {k: v["value"] for k, v in PARAMETERS["systematics"].items() if k != "_"}


def systematic(sample):
    """The systematic of a sample, in dex. Unknown sample names are an error."""
    try:
        return SYSTEMATIC[sample]
    except KeyError:
        raise KeyError("no systematic declared for sample %r" % sample)


def sample(name, *keys):
    """A parameter of one sample, by its path under ``samples``."""
    return value("samples", name, *keys)


def vicinity(*keys):
    """A parameter of the s/r_m chain fitted to X-COP."""
    return value("vicinity_model", *keys)


def halo(*keys):
    """A parameter of one of the two cold dark matter comparisons."""
    return value("halo_models", *keys)


# ---------------------------------------------------------------- vicinity grids
_v = PARAMETERS["vicinity_model"]["dilution_ratio_grid"]
VICINITY_DILUTION_GRID = _two_sided_log_grid(_v["low"], _v["pivot"], _v["high"],
                                             _v["steps_below_pivot"], _v["steps_above_pivot"])

_w = PARAMETERS["vicinity_model"]["vicinity_radius_grid"]
VICINITY_RADIUS_GRID = np.arange(_w["low"], _w["high"] + _w["step"], _w["step"])

VICINITY_ANGLE_GRID = np.linspace(C.GAMMA_MIN_LOW, C.GAMMA_MIN_HIGH,
                                  vicinity("saturation_angle_steps"))
VICINITY_ANGLE_GRID_TABLE = np.linspace(C.GAMMA_MIN_LOW, C.GAMMA_MIN_HIGH,
                                        vicinity("saturation_angle_steps_table"))

_s = PARAMETERS["vicinity_model"]["acceleration_scale_grid"]
VICINITY_SCALE_GRID = np.logspace(math.log10(_s["low_factor"]),
                                  math.log10(_s["high_factor"]), _s["steps"])

VICINITY_SYSTEMATICS = tuple(vicinity("systematics_shown"))
MATTER_RADIUS_FLOOR = vicinity("matter_radius_floor")
