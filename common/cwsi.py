"""Crop Water Stress Index (CWSI), theoretical form of Jackson, Idso, Reginato & Pinter (1981).

    CWSI = ((Ts - Ta) - dT_LL) / (dT_UL - dT_LL)

    dT_UL = ra (Rn - G) / (rho cp)                                          non-transpiring canopy (rc -> infinity)
    dT_LL = ra (Rn - G) / (rho cp) * gamma / (Delta + gamma) - VPD / (Delta + gamma)   well-watered canopy (rc = 0)

Ts is the MODIS daytime land surface temperature of a clear-sky day (MOD11A1 Terra, MYD11A1 Aqua) and every other term is
ERA5-Land at the MODIS view time of that pixel and day (Module00 Section 16).  0 = transpiring freely, 1 = not transpiring.

The formula is written once, as a list of expression steps that both Earth Engine (``ee.Image.expression``) and numpy
evaluate, so the tested numpy version and the exported Earth Engine version are the same arithmetic.

Inputs (names used in the expressions):
    LST    surface temperature, deg C              TA, TD   2 m air and dewpoint temperature, deg C
    WS10   10 m wind speed, m s-1                  P        surface pressure, kPa
    SSR    net short-wave radiation over the hour, J m-2    STR   net long-wave radiation over the hour, J m-2

Constants follow FAO-56 (Allen et al. 1998): saturation vapour pressure (eq. 11), its slope (eq. 13), the psychrometric
constant (eq. 8), air density (eq. 3-5 of Annex 3), wind at 2 m from 10 m (eq. 47) and the aerodynamic resistance of a crop
of height ``CROP_HEIGHT`` (eq. 4, d = 2/3 h, z_om = 0.123 h, z_oh = 0.1 z_om).  G = 0.1 Rn (daytime, full canopy).
"""
import math

import numpy as np

#: crop height (m) for the aerodynamic resistance: a lowland rice / maize canopy between transplanting and heading
CROP_HEIGHT = 0.5
#: soil heat flux as a fraction of net radiation (daytime, crop canopy; FAO-56 uses 0.1 for a full grass cover)
G_FRACTION = 0.1
#: FAO-56 recommends a 2 m wind of at least 0.5 m s-1: calm air would make ra, and so both baselines, unbounded
MIN_WIND_2M = 0.5
#: a day whose two baselines are less than this apart (deg C: low radiation, saturated air) gives no CWSI
MIN_SPREAD = 0.5
#: a pixel-month needs CWSI on at least this many clear days of one satellite
MIN_CLEAR_DAYS = 2
#: ERA5-Land hours (UTC) bracketing the MODIS daytime view times over the Philippines (local solar time - lon / 15 is about
#: 01:30-03:30 for Terra and 04:30-06:30 for Aqua, drift included)
ERA5_HOURS_UTC = tuple(range(0, 9))


def _aero_constant(h=CROP_HEIGHT, z=2.0, k=0.41):
    d, zom = 2.0 / 3.0 * h, 0.123 * h
    zoh = 0.1 * zom
    return math.log((z - d) / zom) * math.log((z - d) / zoh) / k ** 2


#: (name, expression, clamp (lo, hi) or None, mask: keep only where value > this, or None)
STEPS = (
    ('ES', '0.6108 * exp(17.27 * TA / (TA + 237.3))', None, None),
    ('EA', '0.6108 * exp(17.27 * TD / (TD + 237.3))', None, None),
    ('VPD', 'ES - EA', (0.0, None), None),
    ('DELTA', '4098 * ES / ((TA + 237.3) ** 2)', None, None),
    ('GAMMA', '0.000665 * P', None, None),
    ('RHO', '3.486 * P / (1.01 * (TA + 273.15))', None, None),
    ('U2', f'WS10 * {4.87 / math.log(67.8 * 10 - 5.42):.6f}', (MIN_WIND_2M, None), None),
    ('RA', f'{_aero_constant():.4f} / U2', None, None),
    ('RN', '(SSR + STR) / 3600', None, None),
    ('AVAIL', f'RA * {1 - G_FRACTION} * RN / (RHO * 1013)', None, None),
    ('DT_UL', 'AVAIL', None, None),
    ('DT_LL', 'AVAIL * GAMMA / (DELTA + GAMMA) - VPD / (DELTA + GAMMA)', None, None),
    ('SPREAD', 'DT_UL - DT_LL', None, MIN_SPREAD),
    ('CWSI', '(LST - TA - DT_LL) / SPREAD', (0.0, 1.0), None),
)

INPUTS = ('LST', 'TA', 'TD', 'WS10', 'P', 'SSR', 'STR')


def cwsi_numpy(**inputs):
    """CWSI and every intermediate term from numpy arrays (or scalars) named as in ``INPUTS``; returns a dict."""
    missing = [k for k in INPUTS if k not in inputs]
    if missing:
        raise KeyError(f'CWSI inputs missing: {missing}')
    env = {k: np.asarray(v, dtype=float) for k, v in inputs.items()}
    ns = {'exp': np.exp, 'log': np.log, '__builtins__': {}}
    for name, expr, clamp, mask in STEPS:
        v = np.asarray(eval(expr, ns, env), dtype=float)          # noqa: S307 - fixed expressions defined above
        if clamp is not None:
            v = np.clip(v, clamp[0], np.inf if clamp[1] is None else clamp[1])
        if mask is not None:
            v = np.where(v > mask, v, np.nan)
        env[name] = v
    return env


def cwsi_ee(img):
    """Same steps on an ``ee.Image`` whose bands are named as in ``INPUTS``; returns the one-band image ``CWSI``."""
    for name, expr, clamp, mask in STEPS:
        bands = {b: img.select(b) for b in INPUTS + tuple(s[0] for s in STEPS[:[s[0] for s in STEPS].index(name)])}
        v = img.expression(expr, bands).rename(name)
        if clamp is not None:
            v = v.max(clamp[0]) if clamp[1] is None else v.clamp(clamp[0], clamp[1])
        if mask is not None:
            v = v.updateMask(v.gt(mask))
        img = img.addBands(v)
    return img.select('CWSI')
