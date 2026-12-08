"""How a number reaches a table cell.

Two forms, and they say different things.

``interval`` writes a chi^2 as x^{+a}_{-b} from the 16th, 50th and 84th percentiles of the
sample behind it, which is the spread between the systems of a sample, or the spread of the
bootstrap where the sample holds one system.

``parenthesised`` writes a fitted parameter as x(e), the error falling on the last digit
written. That is what forces the switch to a mantissa and an exponent once the spread is
larger than the unit: a median of 592 kpc with a spread of 489 kpc is not 593(5), which
would claim five kpc, but 6(5)x10^2.
"""
import math

import numpy as np


def _finite(values):
    v = np.asarray(values, float).ravel()
    return v[np.isfinite(v)]


def interval(values, digits=None, centre=None):
    """The asymmetric 16 to 84 interval.

    With ``centre`` the value written is that one, the fit to the real data, and the sample
    sets the width alone, so that resampling never moves the published value.
    """
    v = _finite(values)
    if v.size == 0:
        return "---"
    if v.size == 1:
        return "%.2f" % v[0]
    q = np.percentile(v, [16, 50, 84])
    if centre is not None:
        q = np.array([centre - (q[1] - q[0]), centre, centre + (q[2] - q[1])])
    high, low = q[2] - q[1], q[1] - q[0]
    d = digits if digits is not None else (2 if q[1] < 10 else 1)
    if high < 5e-3 and low < 5e-3:
        return "%.*f" % (d, q[1])
    return "%.*f^{+%.*f}_{-%.*f}" % (d, q[1], d, high, d, low)


def scientific(x, digits=4):
    """A single value with no uncertainty, always as valid LaTeX."""
    text = "%.*g" % (digits, x)
    if "e" not in text:
        return text
    exponent = int(math.floor(math.log10(abs(x))))
    return r"%.*f\times10^{%d}" % (max(digits - 1, 1), x / 10.0**exponent, exponent)


def parenthesised(values, error=None, centre=None, floor=None):
    """value(error), the error on the last digit written, to one or two significant figures.

    ``values`` is either a sample, whose error is half the 16 to 84 range, or a scalar with
    an explicit ``error``. ``floor`` keeps the error from falling below the step of the grid
    that produced the value.
    """
    if error is None:
        v = _finite(values)
        if v.size == 0:
            return "---"
        if v.size == 1:
            return scientific(v[0])
        q = np.percentile(v, [16, 50, 84])
        median, spread = (q[1] if centre is None else centre), (q[2] - q[0]) / 2.0
    else:
        median, spread = float(values), float(error)
    if floor is not None:
        spread = max(spread, float(floor))
    if not np.isfinite(spread) or spread <= 0:
        return scientific(median)

    decade = int(math.floor(math.log10(spread)))
    figures = 2 if spread / 10.0**decade < 2.0 else 1      # two digits if the error starts in one
    decade -= figures - 1
    rounded = int(round(spread / 10.0**decade))
    if rounded >= 10**figures:
        rounded //= 10
        decade += 1
    if spread >= abs(median) and median > 0:
        # with the spread larger than the value, what there is is an upper bound
        bound = median + spread
        k = int(math.floor(math.log10(bound)))
        bound = math.ceil(bound / 10.0**k) * 10.0**k
        return r"<%s" % scientific(bound, 2)
    if spread >= abs(median):
        return r"%.2g\pm%.2g" % (median, spread)
    if decade <= 0:
        return "%.*f(%d)" % (-decade, median, rounded)
    power = int(math.floor(math.log10(abs(median))))
    return r"%.*f(%d)\times10^{%d}" % (power - decade, median / 10.0**power, rounded, power)
