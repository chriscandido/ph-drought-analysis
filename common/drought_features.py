"""Pandas-side drought features and aggregation helpers.

Everything operates on a long table with one row per (group, month), where
``group`` is a province or a pixel.  Accumulation windows are computed on a
*complete* monthly index, so a missing month yields NaN instead of silently
stretching the window.
"""
import re

import numpy as np
import pandas as pd
from scipy.special import gamma as gamma_fn
from scipy.stats import gamma as gamma_dist, norm as norm_dist

from common import factors

MIN_REF_N = 8          # minimum reference years per calendar month


# ──────────────────────────────────────────────────────────────────────────────
# Aggregation helpers
# ──────────────────────────────────────────────────────────────────────────────
def aggregate_to_province(df, prov_col, value_cols, date_col='date', pixel_col='pixel_id',
                          min_valid_frac=0.0):
    """Mean of the *valid* sampled pixels per province-month.

    NaN pixels are skipped, never zero-filled.  A province-month value is set to NaN
    when fewer than ``min_valid_frac`` of that province's sampled pixels have data
    for that variable (e.g. cloud-covered months), so a mean of two surviving pixels
    is not passed off as a province mean.  ``n_pixels`` is the number of sampled
    pixels behind the row.
    """
    g = df.groupby([prov_col, date_col])
    out = g[value_cols].mean()
    if min_valid_frac > 0:
        n_total = df.groupby(prov_col)[pixel_col].nunique()
        denom = n_total.reindex(out.index.get_level_values(0)).to_numpy()
        valid_frac = g[value_cols].count().div(denom, axis=0)
        out = out.where(valid_frac >= min_valid_frac)
    out['n_pixels'] = g[pixel_col].nunique()
    return out.reset_index()


def last_valid_report(df, cols, date_col='date'):
    """Last month with data and overall coverage per column (spot dead sources)."""
    rows = []
    for c in cols:
        if c not in df.columns:
            rows.append({'column': c, 'last_valid': pd.NaT, 'coverage': np.nan})
            continue
        ok = df[c].notna()
        rows.append({'column': c,
                     'last_valid': df.loc[ok, date_col].max() if ok.any() else pd.NaT,
                     'coverage': ok.mean()})
    return pd.DataFrame(rows).set_index('column')


def empty_months(df, cols, date_col='date', ignore_last=6):
    """Months in which NONE of ``cols`` has a value in ANY province, before the last ``ignore_last`` months (sources
    publish with a lag).  Always-available ERA5 columns here mean the extraction of that month failed."""
    by_month = df.groupby(date_col)[list(cols)].apply(lambda g: g.notna().any().any())
    months = by_month.index.sort_values()
    months = months[:-ignore_last] if ignore_last else months
    return [m for m in months if not by_month[m]]


def data_currency(df, sources, date_col='date', max_lag_months=2):
    """Currency of every source the analysis uses: last month with data, coverage, months behind the latest month.

    ``sources`` maps a source name to its columns.  ``status`` is 'ok' when the source is at most ``max_lag_months`` behind
    the most recent month in the table, 'LAGGING' otherwise.  Inclusion decisions should rest on this table, not on
    assumptions about product latency."""
    latest = df[date_col].max()
    rows = []
    for name, cols in sources.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        ok = df[cols].notna().any(axis=1)
        last = df.loc[ok, date_col].max() if ok.any() else pd.NaT
        lag = (latest.year - last.year) * 12 + (latest.month - last.month) if pd.notna(last) else np.nan
        rows.append({'source': name, 'columns': ', '.join(cols), 'last_valid': last, 'months_behind': lag,
                     'coverage': float(df[cols].notna().all(axis=1).mean()),
                     'status': 'ok' if lag <= max_lag_months else 'LAGGING'})
    return pd.DataFrame(rows)


def fill_short_gaps(df, cols, group_col, date_col='date', limit=2):
    """Forward-fill at most ``limit`` months; never back-fill, never fabricate a tail."""
    df = df.sort_values([group_col, date_col]).copy()
    df[cols] = df.groupby(group_col)[cols].ffill(limit=limit)
    return df


def monthly_accumulate(df, col, k, group_col, date_col='date', how='sum'):
    """k-month rolling ``how`` on a complete monthly index; returns a Series aligned to df."""
    pieces = []
    for key, g in df.groupby(group_col, sort=False):
        s = g.set_index(date_col)[col].sort_index()
        s = s[~s.index.duplicated(keep='last')].asfreq('MS')
        r = getattr(s.rolling(k, min_periods=k), how)()
        pieces.append(pd.DataFrame({group_col: key, date_col: r.index, '_v': r.values}))
    acc = pd.concat(pieces, ignore_index=True)
    merged = df[[group_col, date_col]].merge(acc, on=[group_col, date_col], how='left')
    return pd.Series(merged['_v'].values, index=df.index, name=f'{col}_acc{k}')


# ──────────────────────────────────────────────────────────────────────────────
# Per-calendar-month standardisation
# ──────────────────────────────────────────────────────────────────────────────
def _nan(x):
    return np.full(len(x), np.nan)


def _fit_apply_spi(ref, x):
    """Zero-inflated gamma -> standard normal (SPI)."""
    pos = ref[ref > 0]
    if len(pos) < MIN_REF_N:
        return _nan(x)
    a, _, scale = gamma_dist.fit(pos, floc=0)
    p0 = (ref == 0).mean()
    cdf = np.where(x > 0, p0 + (1 - p0) * gamma_dist.cdf(np.maximum(x, 1e-3), a, loc=0, scale=scale), p0)
    out = norm_dist.ppf(np.clip(cdf, 1e-3, 1 - 1e-3))
    return np.where(np.isnan(x), np.nan, out)


def _pwm_loglogistic(data, plotting=0.35):
    """Three-parameter log-logistic via unbiased probability-weighted moments.

    Uses PWMs of the form w_s = mean((1-F)^s * x) (Singh et al. 1993, as in the
    SPEI literature).  NOTE: the previous notebook code used F-weighted moments
    with the w-formulas, which flips the sign of beta, so its ``beta <= 0``
    guard rejected almost every fit and SPEI came out NaN.
    """
    x = np.sort(np.asarray(data, dtype=float))
    n = len(x)
    f = (np.arange(1, n + 1) - plotting) / n
    w0 = x.mean()
    w1 = np.mean((1 - f) * x)
    w2 = np.mean((1 - f) ** 2 * x)
    beta = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
    if not np.isfinite(beta) or beta <= 1:
        raise ValueError('degenerate log-logistic fit')
    g1, g2 = gamma_fn(1 + 1 / beta), gamma_fn(1 - 1 / beta)
    alpha = (w0 - 2 * w1) * beta / (g1 * g2)
    return alpha, beta, w0 - alpha * g1 * g2


#: how often the SPEI log-logistic fit was degenerate and the empirical fallback was used (reset with reset_spei_stats)
SPEI_FIT_STATS = {'fits': 0, 'fallbacks': 0}


def reset_spei_stats():
    SPEI_FIT_STATS.update(fits=0, fallbacks=0)


def _fit_apply_spei(ref, x):
    """Three-parameter log-logistic (PWM fit) -> standard normal (SPEI).

    Where the PWM fit is degenerate (shape beta <= 1, typical of strongly skewed dry-season water balances),
    the province-month falls back to the empirical (Tukey) percentile of the same baseline -> N(0,1), the
    non-parametric standardisation used for EDDI (Hobbins et al. 2016). Values where the fit works are unchanged;
    before 8 Dec 2026 these province-months were left blank in every year.
    """
    if len(ref) < MIN_REF_N:
        return _nan(x)
    SPEI_FIT_STATS['fits'] += 1
    try:
        a, b, g = _pwm_loglogistic(ref)
    except (ValueError, ZeroDivisionError, FloatingPointError):
        SPEI_FIT_STATS['fallbacks'] += 1
        return _fit_apply_eddi(ref, x)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ratio = np.where(x > g, a / (x - g), np.inf)
        cdf = np.clip(1.0 / (1.0 + ratio ** b), 1e-6, 1 - 1e-6)
    out = norm_dist.ppf(cdf)
    return np.where(np.isnan(x), np.nan, out)


def _fit_apply_eddi(ref, x):
    """Empirical (Tukey) non-parametric percentile -> standard normal.

    Positive EDDI = evaporative demand above normal (drier), as in Hobbins et al.
    """
    n = len(ref)
    if n < MIN_REF_N:
        return _nan(x)
    rank = np.searchsorted(np.sort(ref), x, side='right')
    p = np.clip((rank - 0.33) / (n + 0.33), 1e-3, 1 - 1e-3)
    return np.where(np.isnan(x), np.nan, norm_dist.ppf(p))


def _fit_apply_pct(ref, x):
    """Empirical percentile (0-100) of x within the baseline distribution.

    Mid-rank (Hazen) plotting position, so a baseline value is its own
    (k + 0.5) / n percentile; values beyond the baseline range map to 0 / 100.
    """
    n = len(ref)
    if n < MIN_REF_N:
        return _nan(x)
    srt = np.sort(ref)
    left = np.searchsorted(srt, x, side='left')
    right = np.searchsorted(srt, x, side='right')
    return np.where(np.isnan(x), np.nan, 100.0 * (left + 0.5 * (right - left)) / n)


def _fit_apply_z(ref, x):
    sd = ref.std(ddof=1) if len(ref) > 1 else np.nan
    if len(ref) < MIN_REF_N or not np.isfinite(sd) or sd < 1e-9:
        return _nan(x)
    return (x - ref.mean()) / sd


def _standardize(series_by_group, fit_apply, ref_mask):
    """Apply ``fit_apply`` per calendar month within one group's Series."""
    out = pd.Series(np.nan, index=series_by_group.index)
    months = series_by_group.index.month
    for m in range(1, 13):
        sel = months == m
        if not sel.any():
            continue
        x = series_by_group[sel].to_numpy(dtype=float)
        ref = series_by_group[sel][ref_mask[sel]].dropna().to_numpy(dtype=float)
        out[sel] = fit_apply(ref, x)
    return out


def standardized_index(df, value_col, kind, group_col, date_col='date', k=1,
                       accumulate='sum', ref_start=None, ref_end=None):
    """Standardised index of a k-month accumulation of ``value_col``.

    kind : 'spi'    zero-inflated gamma -> N(0,1)
           'spei'   3-parameter log-logistic -> N(0,1); empirical percentile where the fit is degenerate
           'nscore' empirical percentile -> N(0,1) (distribution-free; 'eddi' is an alias)
           'pct'    empirical percentile, 0-100 (replaces min/max scaling)
           'z'      calendar-month z-score
    The accumulation is built on a complete monthly index; ``ref_start`` /
    ``ref_end`` bound the climatological reference (default: all data).
    """
    fit_apply = {'spi': _fit_apply_spi, 'spei': _fit_apply_spei,
                 'nscore': _fit_apply_eddi, 'eddi': _fit_apply_eddi,
                 'pct': _fit_apply_pct, 'z': _fit_apply_z}[kind]
    tmp = df[[group_col, date_col]].copy()
    if k > 1:
        tmp['_x'] = monthly_accumulate(df, value_col, k, group_col, date_col, how=accumulate)
    else:
        tmp['_x'] = df[value_col].astype(float)
    pieces = []
    for key, g in tmp.groupby(group_col, sort=False):
        s = g.set_index(date_col)['_x']
        s = s[~s.index.duplicated(keep='last')].sort_index()
        ref = pd.Series(True, index=s.index)
        if ref_start is not None:
            ref &= s.index >= pd.Timestamp(ref_start)
        if ref_end is not None:
            ref &= s.index <= pd.Timestamp(ref_end)
        z = _standardize(s, fit_apply, ref.to_numpy())
        pieces.append(pd.DataFrame({group_col: key, date_col: z.index, '_z': z.values}))
    res = pd.concat(pieces, ignore_index=True)
    merged = df[[group_col, date_col]].merge(res, on=[group_col, date_col], how='left')
    return pd.Series(merged['_z'].values, index=df.index)


def add_hourly_derived_features(df, group_col, date_col='date', scales=(1, 3, 6),
                                ref_start=None, ref_end=None, include_spi=True):
    """Hydro-meteorological indicators from GPM IMERG rainfall and ERA5-Land.

    One implementation serves the pixel table (Module00) and the province table (Module01).  Rainfall is GPM IMERG
    (``Rainfall_mm``: complete and current to the latest month in the extraction).  Evapotranspiration, potential
    evaporation, soil moisture, runoff, 2 m and skin temperature and vapour pressure deficit are ERA5-Land, which
    publishes within days.  The MODIS ET / PET (MOD16) products end months before every other
    source, so they are not used.  The MODIS land surface temperature indicators are added separately
    (``indicators.modis_lst_features``).  Adds, where the
    source columns exist (k in ``scales`` months; "pct" = percentile 0-100, "z" = z-score, "ns" = normal score):

      SPI_k        Rainfall_mm                        zero-inflated gamma (skipped if include_spi=False: slow at pixel level)
      SPEI_k       Rainfall_mm - PET_ERA5_mm          3-parameter log-logistic (empirical where degenerate)
      RDI_k        ln(sum P / sum PET_ERA5)           z
      SRI_k, SSRI_k  SRO_mm, SSRO_mm (ERA5 runoff)    ns
      SMI, SM_ZSCORE, SM_ANOM  RZSM (ERA5 root zone)  pct, z, departure from the calendar-month mean
      ETI          ET_ERA5_mm                         pct
      ESI          ET_ERA5_mm / PET_ERA5_mm           z of the ratio (Anderson et al. 2011: standardized anomaly of ET/PET), low = stress
      EDDI_k       PET_ERA5_mm                        ns, positive = drier
      VPD_ANOM     VPD_kPa                            z
      TMAX_ANOM    temp_2m_max                        z, positive = hotter
      SKT_ANOM     SKT (ERA5-Land skin temperature)   z, positive = hotter
      TCI          SKT                                100 - percentile, low = hot = stress (the thermal half of VHI)
    """
    df = df.sort_values([group_col, date_col]).reset_index(drop=True).copy()
    kw = dict(group_col=group_col, date_col=date_col, ref_start=ref_start, ref_end=ref_end)
    have = set(df.columns)

    def std(col, kind, k=1):
        return standardized_index(df, col, kind, k=k, **kw)

    rain = 'Rainfall_mm' in have
    pet = 'PET_ERA5_mm' in have
    if rain and include_spi:
        for k in scales:
            df[f'SPI_{k}'] = std('Rainfall_mm', 'spi', k)
    if rain and pet:
        df['_D'] = df['Rainfall_mm'] - df['PET_ERA5_mm']
        for k in scales:
            df[f'SPEI_{k}'] = std('_D', 'spei', k)
            p = monthly_accumulate(df, 'Rainfall_mm', k, group_col, date_col)
            e = monthly_accumulate(df, 'PET_ERA5_mm', k, group_col, date_col)
            df['_lnA'] = np.log((p / e.where(e > 0)).clip(lower=1e-3))      # floored so dry months stay finite
            df[f'RDI_{k}'] = std('_lnA', 'z')
        df = df.drop(columns=['_D', '_lnA'])
    for name, col in (('SRI', 'SRO_mm'), ('SSRI', 'SSRO_mm')):
        if col in have:
            for k in scales:
                df[f'{name}_{k}'] = std(col, 'nscore', k)
    if 'RZSM' in have:
        df['SMI'] = std('RZSM', 'pct')
        df['SM_ZSCORE'] = std('RZSM', 'z')
        df['SM_ANOM'] = df['RZSM'] - calendar_climatology(df, 'RZSM', group_col, date_col, ref_start=ref_start, ref_end=ref_end)
    if 'ET_ERA5_mm' in have:
        df['ETI'] = std('ET_ERA5_mm', 'pct')
    if {'ET_ERA5_mm', 'PET_ERA5_mm'} <= have:
        # Anderson et al. (2011): the ESI is the standardized anomaly of the ET / PET ratio, not the raw ratio
        df['_fPET'] = (df['ET_ERA5_mm'] / df['PET_ERA5_mm'].where(df['PET_ERA5_mm'] > 0)).clip(0, 1.5)
        df['ESI'] = std('_fPET', 'z')
        df = df.drop(columns=['_fPET'])
    if pet:
        for k in scales:
            df[f'EDDI_{k}'] = std('PET_ERA5_mm', 'eddi', k)
    if 'VPD_kPa' in have:
        df['VPD_ANOM'] = std('VPD_kPa', 'z')
    if 'temp_2m_max' in have:
        df['TMAX_ANOM'] = std('temp_2m_max', 'z')
    if 'SKT' in have:
        df['SKT_ANOM'] = std('SKT', 'z')
        df['TCI'] = 100 - std('SKT', 'pct')
    return df


def interpolate_short_gaps(df, cols, group_col, date_col='date', limit=2):
    """Fill interior gaps of at most ``limit`` months by linear interpolation in time, per group.

    For cloud-gapped satellite series (EVI, LAI, FPAR, reflectance). Label-free (it only uses the same series), never fills
    the ends of a series and never bridges a longer gap, so a missing season stays missing. Returns (frame, share filled)."""
    out = df.sort_values([group_col, date_col]).copy()
    cols = [c for c in cols if c in out.columns]
    before = out[cols].notna().sum()
    for c in cols:
        out[c] = out.groupby(group_col)[c].transform(
            lambda s: s.interpolate(method='linear', limit=limit, limit_area='inside'))
    filled = (out[cols].notna().sum() - before) / len(out)
    return out, filled


# ──────────────────────────────────────────────────────────────────────────────
# Baseline climatology
# ──────────────────────────────────────────────────────────────────────────────
def calendar_climatology(df, col, group_col, date_col='date', ref_start=None, ref_end=None, stat='mean'):
    """Per group x calendar-month ``stat`` of ``col`` over the baseline, aligned to df rows."""
    d = df[[group_col, date_col, col]].copy()
    d['_m'] = d[date_col].dt.month
    ref = pd.Series(True, index=d.index)
    if ref_start is not None:
        ref &= d[date_col] >= pd.Timestamp(ref_start)
    if ref_end is not None:
        ref &= d[date_col] <= pd.Timestamp(ref_end)
    clim = d[ref].groupby([group_col, '_m'])[col].agg([stat, 'count']).reset_index()
    clim['_c'] = clim[stat].where(clim['count'] >= MIN_REF_N)
    merged = d.merge(clim[[group_col, '_m', '_c']], on=[group_col, '_m'], how='left')
    return pd.Series(merged['_c'].to_numpy(), index=df.index)


# ──────────────────────────────────────────────────────────────────────────────
# Fixed bounds for scaling indices (replaces data-derived min/max)
# ──────────────────────────────────────────────────────────────────────────────
PERCENTILE_INDICES = ('VCI', 'TCI', 'VHI', 'VSMI', 'SMI', 'ETI', 'TCI_ERA5', 'TCI_MODIS', 'VHI_ERA5', 'VHI_MODIS')
Z_INDEX_PREFIXES = ('SPI', 'SPEI', 'EDDI', 'SRI', 'SSRI', 'RDI')
Z_INDICES = ('SM_ZSCORE', 'TVDI_ANOM', 'CWSI_ANOM', 'SVTR', 'ESI', 'VPD_ANOM', 'TMAX_ANOM', 'SKT_ANOM', 'LST_ANOM', 'LST_DAY_ANOM', 'LST_TA_ANOM',
             'EVI_ANOM', 'LAI_ANOM', 'FAPAR_ANOM', 'kNDVI_ANOM', 'NDWI_ANOM', 'LSWI_ANOM', 'NMDI_ANOM', 'BSI_ANOM')
#: Static province levels (``<index>_STATIC``) have no a-priori drought direction (a high NDVI marks a healthy canopy but also
#: an irrigated, low-vulnerability province), so the models that need a direction (WLC, PLS, XGBoost, equal weights) learn it
#: on the TRAINING events; the GAM learns the shape and needs none.
STATIC_SUFFIX = '_STATIC'
RUN_PREFIXES = factors.RUN_PREFIXES


_VEG_ACC_RE = re.compile(r'^(?P<base>' + '|'.join(factors.VEG_BASES) + r')_(?P<k>\d+)$')


def veg_accumulation_base(name):
    """``'BSI'`` for ``'BSI_3'`` (an SPI-style accumulated vegetation anomaly, ``factors.VEG_SCALES``); None otherwise."""
    m = _VEG_ACC_RE.match(name)
    return m.group('base') if m else None


#: indices whose drought direction is not fixed a priori: NMDI rises as bare soil dries but falls as a canopy dries
#: (Wang & Qu 2007), and cropland in the window is a mix of both, so its direction is learned on the training events.
LEARNED_DIRECTION_BASES = ('NMDI',)


def has_learned_direction(name):
    base, _ = factors.strip_run_prefix(name[:-2] if name.endswith('_Z') else name)
    return (base.endswith(STATIC_SUFFIX) or base.split('_')[0] in LEARNED_DIRECTION_BASES
            or veg_accumulation_base(base) in LEARNED_DIRECTION_BASES)


def index_bounds(name):
    """Fixed (min, max) used to scale an index to [0, 1].

    Bounds come from what the index *means* (percentiles 0-100, z-scores +-3, ...),
    not from the labelled sample, so they do not move when events or years are added
    and the same bounds apply to 2026 data.  Unknown names raise instead of silently
    falling back to data-derived min/max.
    """
    base, prefix = factors.strip_run_prefix(name[:-2] if name.endswith('_Z') else name)
    if prefix == 'DUR_':
        return 0.0, 12.0                      # months, capped at one year
    if prefix == 'SEV_':
        return 0.0, 20.0                      # sum of |z| over a run
    if base in PERCENTILE_INDICES:
        return 0.0, 100.0
    if base.startswith(Z_INDEX_PREFIXES) or base in Z_INDICES or veg_accumulation_base(base):
        return -3.0, 3.0
    fixed = {'SM_ANOM': (-0.15, 0.15),
             'PDSI': (-10.0, 10.0),       # TerraClimate PDSI: Palmer scale (|PDSI| > 4 is extreme), benchmark only
             'TVDI': (0.0, 1.0),          # Sandholt et al. (2002): 0 at the wet edge, 1 at the dry edge
             'CWSI': (0.0, 1.0),          # Jackson et al. (1981): 0 = transpiring freely, 1 = not transpiring
             'VSDI': (0.0, 1.0)}          # Zhang et al. (2013): defined on 0 (dry) .. 1 (wet)
    # static province levels: the physical range of a province mean over cropland, so a GAM spline basis is not spent on
    # values that never occur
    static = {'EVI': (0.0, 0.8), 'LAI': (0.0, 6.0), 'FAPAR': (0.0, 1.0), 'kNDVI': (0.0, 1.0),
              'NDWI': (-0.2, 0.8), 'LSWI': (-0.2, 0.8), 'NMDI': (0.0, 1.0), 'BSI': (-0.5, 0.5)}
    if base.endswith(STATIC_SUFFIX) and base[:-len(STATIC_SUFFIX)] in static:
        return static[base[:-len(STATIC_SUFFIX)]]
    if base in fixed:
        return fixed[base]
    raise KeyError(f'no fixed bounds defined for index {name!r}')


# ──────────────────────────────────────────────────────────────────────────────
# TVDI (Sandholt et al. 2002)
# ──────────────────────────────────────────────────────────────────────────────
def tvdi(frame, lst_col, ndvi_col, group_cols=('date',), bin_width=0.02, ndvi_range=(0.2, 0.8), min_pixels=5,
         min_bins=6):
    """Temperature Vegetation Dryness Index of every pixel row, from the LST / NDVI space of its group (one month).

    Sandholt, Rasmussen & Andersen (2002): in the scatter of surface temperature against NDVI the *dry edge* is the line
    through the highest temperature of each NDVI interval, Ts_max = a + b NDVI (b < 0), and the *wet edge* is the lowest
    temperature, Ts_min.  TVDI = (Ts - Ts_min) / (a + b NDVI - Ts_min): 0 on the wet edge, 1 on the dry edge.  Here the
    space of a month is all sampled cropland pixels of the country in that month (``group_cols``), with NDVI intervals of
    ``bin_width`` inside ``ndvi_range`` that hold at least ``min_pixels`` pixels.  A month with fewer than ``min_bins``
    such intervals, or a dry edge that does not slope down, has no defined space and stays NaN.  A shift that moves every
    pixel's LST alike (an overpass-time drift) moves both edges with it and cancels.

    Returns (Series of TVDI aligned with ``frame``, table of the edges per group)."""
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    rows = []
    for key, g in frame.groupby(list(group_cols)):
        g = g[g[lst_col].notna() & g[ndvi_col].notna()]
        rec = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        rec.update(n_pixels=len(g), n_bins=0, a=np.nan, b=np.nan, ts_min=np.nan, defined=False)
        if len(g):
            nd, ts = g[ndvi_col].to_numpy(dtype=float), g[lst_col].to_numpy(dtype=float)
            inr = (nd >= ndvi_range[0]) & (nd < ndvi_range[1])
            k = np.floor((nd[inr] - ndvi_range[0]) / bin_width).astype(int)
            b_ = pd.DataFrame({'k': k, 'ts': ts[inr]}).groupby('k')['ts'].agg(['size', 'max', 'min'])
            b_ = b_[b_['size'] >= min_pixels]
            rec['n_bins'] = int(len(b_))
            if len(b_) >= min_bins:
                centre = ndvi_range[0] + (b_.index.to_numpy() + 0.5) * bin_width
                slope, icpt = np.polyfit(centre, b_['max'].to_numpy(dtype=float), 1)
                ts_min = float(b_['min'].min())
                rec.update(a=float(icpt), b=float(slope), ts_min=ts_min)
                if slope < 0:
                    span = icpt + slope * nd - ts_min
                    v = np.where(span > 0, (ts - ts_min) / np.where(span > 0, span, 1.0), np.nan)
                    out.loc[g.index] = np.clip(v, 0.0, 1.0)
                    rec['defined'] = True
        rows.append(rec)
    return out, pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Run theory: drought duration and severity
# ──────────────────────────────────────────────────────────────────────────────
def dry_sign(name):
    """-1 if HIGH values mean stress (EDDI, VPD, temperature anomalies, BSI anomalies at every timescale, ...), else +1.

    The static province levels return +1 as a placeholder; models that need a direction learn it from the
    training events (``validation._learned_signs``).

    Run-theory metrics (``DUR_*``, ``SEV_*``) are -1 whatever index they are built on: a longer or more severe dry run
    is always more stress.  (Before 4 Dec 2026 they inherited the sign of their base index, which made, e.g.,
    DUR_SPEI_3 and SEV_SPI_3 'high = healthy' and so forced their WLC weight to zero.)"""
    base, prefix = factors.strip_run_prefix(name[:-2] if name.endswith('_Z') else name)
    if prefix:
        return -1.0
    high_is_stress = base.startswith('EDDI') or veg_accumulation_base(base) == 'BSI' or base in (
        'SKT_ANOM', 'VPD_ANOM', 'TMAX_ANOM', 'BSI_ANOM', 'CDD_CHIRPS', 'LST_ANOM', 'LST_DAY_ANOM', 'LST_TA_ANOM', 'TVDI', 'TVDI_ANOM', 'CWSI', 'CWSI_ANOM')
    return -1.0 if high_is_stress else 1.0


def to_dry_z(values, name):
    """Series on a z-like scale where NEGATIVE = drier / more stressed, whatever the index."""
    v = np.asarray(values, dtype=float)
    if name in PERCENTILE_INDICES:
        v = norm_dist.ppf(np.clip(v / 100.0, 1e-3, 1 - 1e-3))
    return v * dry_sign(name)


def drought_runs(dry_z, threshold=-1.0):
    """Run-theory metrics for ONE contiguous monthly series (negative = dry).

    A run is a spell of consecutive months with ``dry_z < threshold``.  For every
    month inside a run (0 outside):
      dur   months in the run so far
      sev   cumulative severity, sum of |dry_z|, over the run so far
    A NaN month ends the run and yields NaN.
    """
    n = len(dry_z)
    dur, sev = np.zeros(n), np.zeros(n)
    rd = rs = 0.0
    for t in range(n):
        z = dry_z[t]
        if np.isnan(z):
            dur[t] = sev[t] = np.nan
            rd = rs = 0.0
            continue
        if z < threshold:
            rd += 1.0
            rs += -z
        else:
            rd = rs = 0.0
        dur[t], sev[t] = rd, rs
    return dur, sev


def add_run_metrics(df, bases, group_col, date_col='date', threshold=-1.0):
    """Add DUR_/SEV_<base> monthly columns for every base index present."""
    out = df.copy()
    bases = [b for b in bases if b in df.columns]
    for b in bases:
        for p in RUN_PREFIXES:
            out[f'{p}{b}'] = np.nan
    for _, g in df.groupby(group_col, sort=False):
        g = g.sort_values(date_col)
        g = g[~g[date_col].duplicated(keep='last')]
        full = pd.date_range(g[date_col].min(), g[date_col].max(), freq='MS')
        pos = full.get_indexer(g[date_col])
        for b in bases:
            series = g.set_index(date_col)[b].reindex(full)
            for p, arr in zip(('DUR_', 'SEV_'), drought_runs(to_dry_z(series.to_numpy(), b), threshold)):
                out.loc[g.index, f'{p}{b}'] = arr[pos]
    return out


def event_run_summary(df, bases, group_col, ws, we, rd, date_col='date'):
    """Per-group event summary from the monthly run metrics inside [ws, we].

    Per base index: peak severity, longest duration, months in drought and the onset month
    relative to the report date (NaN if no drought month in the window).
    """
    w = df[(df[date_col] >= ws) & (df[date_col] <= we)]
    rel = (w[date_col].dt.year * 12 + w[date_col].dt.month) - (rd.year * 12 + rd.month)
    cols = {}
    for b in [b for b in bases if f'SEV_{b}' in df.columns]:
        g = w.groupby(group_col)
        cols[f'{b}__peak_sev'] = g[f'SEV_{b}'].max()
        cols[f'{b}__max_dur'] = g[f'DUR_{b}'].max()
        cols[f'{b}__n_dry'] = w[f'DUR_{b}'].gt(0).groupby(w[group_col]).sum()
        first = w.loc[w[f'DUR_{b}'] > 0].assign(_rel=rel[w[f'DUR_{b}'] > 0]).groupby(group_col)['_rel'].min()
        cols[f'{b}__onset_t'] = first
    return pd.DataFrame(cols)
