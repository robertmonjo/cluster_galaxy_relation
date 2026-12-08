"""Universal constants and unit conversions.

Nothing else belongs here. Every quantity that depends on a measurement, a sample or a
choice of grid lives in ``parameters.json`` with its unit and its source.

Code units are those of galactic dynamics: lengths in kpc, speeds in km/s, and therefore
accelerations in (km/s)^2/kpc. ``SI_PER_CODE`` converts an acceleration from code units to
m/s^2, so that an acceleration quoted in SI, such as the Milgromian scale, divides by it.
"""
import math

#: Newton's constant in SI, m^3 kg^-1 s^-2 (CODATA 2018).
G_SI = 6.674e-11

#: Newton's constant in code units, kpc (km/s)^2 / Msun.
G_CODE = 4.30091727e-6

#: Speed of light, km/s (exact by definition of the metre).
C_KMS = 299792.458

#: One kiloparsec in metres.
KPC_M = 3.0857e19

#: One solar mass in kilograms.
MSUN_KG = 1.989e30

#: Acceleration in m/s^2 per unit of (km/s)^2/kpc.
SI_PER_CODE = 3.24078e-14

#: Natural logarithm of ten, for converting a relative error into dex.
LN10 = math.log(10.0)

#: sin^2 of the domain angle of the hyperconical metric, gamma_U = pi/3.
SIN2_GAMMA_U = 0.75

#: Lower edge of the domain of gamma_min, where sin^2 gamma_cen(0) = 3 sin^2 gamma_min - 5/4
#: vanishes. Below it the central angle in vacuum is not a real angle.
GAMMA_MIN_LOW = math.asin(math.sqrt(5.0 / 12.0))

#: Upper edge of the domain, where gamma_cen(0) = pi/2 and eps_H0^2 = 1/6.
GAMMA_MIN_HIGH = math.pi / 3.0

#: Increase of chi^2 that bounds the 68 per cent region of one free parameter.
DELTA_CHI2_ONE = 1.00

#: The same for two free parameters.
DELTA_CHI2_TWO = 2.30
