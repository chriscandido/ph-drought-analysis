"""Drought indicators, computed factor by factor from the province x month table written by Module00.

Every indicator is standardised per province and calendar month against a fixed baseline (percentile, z-score,
normal score, or a fitted SPI / SPEI distribution), so values are comparable across provinces and seasons.
Which indicator belongs to which factor is defined in :mod:`common.factors`; this module only computes them.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import linregress

from common import drought_features as dfeat, factors

#: fixed reference years for every standardised index
BASELINE_EO = ('2001-01-01', '2020-12-31')       # MODIS based (MODIS starts in 2000)
BASELINE_METEO = ('2001-01-01', '2020-12-31')    # IMERG / ERA5-Land based (IMERG starts in 2000)
DROUGHT_Z = -1.0                                 # run-theory threshold on the z scale (negative = drier)
RUN_BASES = ('SPI_3', 'SPEI_3', 'SMI', 'VCI', 'EDDI_3', 'SKT_ANOM')   # indicators that also get duration / severity (ERA5 thermal source)
MIN_COVERAGE = 0.60                              # candidate kept if >= 60 % of the window rows are non-NaN in EVERY event
GAP_FILL_MONTHS = 2                              # interior gaps of up to 2 months in satellite series are interpolated

#: raw columns of the Module00 table that the indicators read
REQUIRED_RAW = [
    'Rainfall_mm', 'PET_ERA5_mm', 'ET_ERA5_mm', 'SRO_mm', 'SSRO_mm', 'RZSM', 'VPD_kPa', 'temp_2m_max', 'SKT',   # IMERG + ERA5-Land
    'EVI', 'NDVI', 'Lai', 'Fpar', 'RED', 'NIR', 'BLUE', 'SWIR',                                             # MODIS
]
#: columns that are cloud-gapped satellite series (short gaps are interpolated before standardisation)
SATELLITE_COLS = ['EVI', 'NDVI', 'Lai', 'Fpar', 'RED', 'NIR', 'BLUE', 'SWIR']
#: the sources the analysis uses, for the data-currency table
SOURCES = {
    'GPM IMERG rainfall': ['Rainfall_mm'],
    'ERA5-Land': ['PET_ERA5_mm', 'ET_ERA5_mm', 'SRO_mm', 'SSRO_mm', 'RZSM', 'VPD_kPa', 'temp_2m_max', 'SKT'],
    'MODIS vegetation (MOD13A1)': ['EVI', 'NDVI'],
    'MODIS LAI / FPAR (MCD15A3H)': ['Lai', 'Fpar'],
    'MODIS reflectance (MOD09A1)': ['RED', 'NIR', 'BLUE', 'SWIR'],
}
REQUIRED_META = ['crop_frac', 'n_pixels']

# ── MODIS land surface temperature (Module00 Section 13, ``lst_supplement.parquet``) ──────────────────────────────────────
#: monthly province means of the quality-masked 8-day MOD11A2 (Terra) / MYD11A2 (Aqua) LST, deg C
LST_RAW = ['LST_Day_Terra', 'LST_Night_Terra', 'LST_Day_Aqua', 'LST_Night_Aqua']
#: Terra's last inclination manoeuvre was on 27 Feb 2020 (equator crossing 10:30, drifting earlier since); Aqua's on 18 Mar 2021
#: (13:30, drifting later from July 2021).  From this month on the national monthly level of the LST indices is anchored to
#: ERA5-Land (``anchor_national_level``); before it the MODIS values are used as observed.
LST_DRIFT_FROM = '2020-03-01'
#: how the overpass drift is handled: 'era5_anchor' (primary) keeps MODIS's spatial pattern between provinces but takes the
#: national monthly anomaly from ERA5-Land from ``LST_DRIFT_FROM`` on; 'none' uses MODIS as observed (sensitivity)
LST_DRIFT_MODES = ('era5_anchor', 'none')
#: baseline of the LST indices: the EO baseline cut at the start of the drift, so the climatology holds only months observed at
#: the nominal overpass times (Aqua starts in July 2002, so in practice July 2002 - February 2020)
BASELINE_LST = (BASELINE_EO[0], (pd.Timestamp(LST_DRIFT_FROM) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
LST_SOURCES = {'MODIS LST Terra (MOD11A2)': ['LST_Day_Terra', 'LST_Night_Terra'],
               'MODIS LST Aqua (MYD11A2)': ['LST_Day_Aqua', 'LST_Night_Aqua']}


def run_bases(thermal=None):
    """Indicators that get run-theory duration / severity metrics: ``RUN_BASES`` with the temperature index of the active
    thermal source (``factors.THERMAL_RUN_BASE``)."""
    t = factors.THERMAL_RUN_BASE[factors.thermal_source(thermal)]
    return tuple(t if b == factors.THERMAL_RUN_BASE['era5'] else b for b in RUN_BASES)


#: MODIS columns from optional Module00 supplements: SWIR2 (MOD09A1 band 7, Section 14, for NMDI) is gap-filled like the
#: other reflectances; TVDI (Section 15) and CWSI (Section 16) are computed per pixel in Module00 and are not interpolated.
SUPPLEMENT_SATELLITE_COLS = ['SWIR2']


def merge_supplement(df, sup, prov_col, cols, date_col='date'):
    """Left-join a Module00 province x month supplement (``SWIR2``, ``TVDI``, ``CWSI``) onto the province table."""
    sup = sup.copy()
    sup[date_col] = pd.to_datetime(sup[date_col]).dt.to_period('M').dt.to_timestamp()
    missing = [c for c in cols if c not in sup.columns]
    if missing:
        raise KeyError(f'supplement lacks {missing}')
    return (df.drop(columns=list(cols), errors='ignore')
            .merge(sup[[prov_col, date_col] + list(cols)], on=[prov_col, date_col], how='left'))


def use_rzsm_supplement(df, sup, prov_col, date_col='date', min_share=0.5):
    """Replace ``RZSM`` with the published 0-100 cm thickness-weighted root-zone soil moisture of the Module00 Section 17
    supplement (``RZSM_0_100``; ``ee_aggregation.RZSM_LAYER_WEIGHTS``).  The Module00 value is kept as ``RZSM_MODULE00`` for
    the check.  Months the supplement does not cover become NaN rather than mixing two weightings in one series."""
    out = merge_supplement(df, sup, prov_col, ['RZSM_0_100'], date_col)
    share = float(out['RZSM_0_100'].notna().mean()) if len(out) else 0.0
    if share < min_share:
        raise ValueError(f'the RZSM supplement gives a value for only {share:.1%} of province-months (an export from before '
                         'the 7 Dec 2026 fix of Module00 Section 17 has an empty RZSM_0_100 column): delete '
                         'rzsm_supplement.parquet and its yearly CSVs, and run Module00 Section 17 again')
    if 'RZSM' in out.columns:
        out['RZSM_MODULE00'] = out['RZSM']
    out['RZSM'] = out.pop('RZSM_0_100')
    return out


def merge_lst(df, lst, prov_col, date_col='date'):
    """Left-join the Module00 LST supplement (province x month, ``LST_RAW`` columns) onto the province table."""
    lst = lst.copy()
    lst[date_col] = pd.to_datetime(lst[date_col]).dt.to_period('M').dt.to_timestamp()
    cols = [c for c in LST_RAW if c in lst.columns]
    missing = sorted(set(LST_RAW) - set(cols))
    if missing:
        raise KeyError(f'LST supplement lacks {missing}: re-run Module00 Section 13')
    return df.drop(columns=cols, errors='ignore').merge(lst[[prov_col, date_col] + cols], on=[prov_col, date_col], how='left')


def anchor_national_level(df, raw_col, ref_z, prov_col, from_date=LST_DRIFT_FROM, baseline=BASELINE_LST, date_col='date'):
    """Drift correction: from ``from_date`` on, shift ``raw_col`` so that its national (all-province mean) monthly z-anomaly
    equals that of the reference ``ref_z`` (an ERA5-Land z-anomaly), keeping every province's departure from the national
    mean as MODIS observed it.  A change of overpass time moves the whole country's LST at once (a common-mode shift), so it
    sits in the national mean; the contrast between provinces in the same month, which is what separates affected from
    normal provinces within an event, is MODIS's own.  The shift is converted back to deg C with the province's baseline
    standard deviation for that calendar month, so every index (z, percentile, LST - air temperature) is then computed
    from one adjusted series.  Returns (adjusted series, per-month table of the shift in sigma)."""
    kw = dict(ref_start=baseline[0], ref_end=baseline[1])
    z = dfeat.standardized_index(df, raw_col, 'z', prov_col, **kw)
    sd = dfeat.calendar_climatology(df, raw_col, prov_col, date_col, stat='std', **kw)
    nat = pd.DataFrame({'d': df[date_col], 'x': z, 'ref': df[ref_z].where(z.notna())}).groupby('d')[['x', 'ref']].mean()
    shift_sigma = (nat['ref'] - nat['x']).where(nat.index >= pd.Timestamp(from_date), 0.0).fillna(0.0)
    adj = df[raw_col] + df[date_col].map(shift_sigma).fillna(0.0).to_numpy() * sd.to_numpy()
    return adj, shift_sigma.rename('shift_sigma').rename_axis('date').reset_index()


def modis_lst_features(df, prov_col, baseline=BASELINE_LST, drift='era5_anchor', drift_from=LST_DRIFT_FROM, date_col='date'):
    """MODIS land surface temperature indicators, appended to ``df`` (needs ``LST_RAW`` and, for the anchor and LST_TA, the
    ERA5-Land ``SKT`` / ``temp_2m_max`` columns and their ``SKT_ANOM`` / ``TMAX_ANOM``):

      LST_DAY       mean of Terra (~10:30) and Aqua (~13:30) daytime LST, only where both exist (deg C)
      LST_MEAN      mean of the four overpasses (Terra + Aqua, day + night), only where all four exist: close to the daily
                    mean, and the Terra (earlier) and Aqua (later) drifts partly cancel in it
      LST_ANOM      z of LST_MEAN                   positive = hotter (the observed counterpart of SKT_ANOM)
      LST_DAY_ANOM  z of LST_DAY                    positive = hotter (the observed counterpart of TMAX_ANOM)
      TCI_MODIS     100 - percentile of LST_DAY     low = hot = stress (Kogan's TCI uses the daytime surface temperature)
      LST_TA_ANOM   z of LST_DAY - temp_2m_max      positive = surface hotter than usual relative to the air: less
                    transpiration cooling, i.e. canopy water stress (ERA5 air temperature, MODIS surface temperature)

    Both satellites are required so the mix of overpass times never changes within a series: values before Aqua (July
    2002) are NaN.  Every index is standardised against ``BASELINE_LST`` (the months before the drift).  ``drift='era5_anchor'`` corrects LST_DAY (to TMAX_ANOM) and LST_MEAN (to SKT_ANOM) from ``drift_from``
    on (``anchor_national_level``); ``'none'`` uses them as observed.  ``out.attrs['lst_drift']`` holds the yearly drift
    table (``lst_drift_table``) of the uncorrected series and ``out.attrs['lst_shift']`` the applied monthly shift (records;
    ``pd.DataFrame(...)`` turns them back into tables)."""
    if drift not in LST_DRIFT_MODES:
        raise ValueError(f'drift must be one of {LST_DRIFT_MODES}')
    df = df.copy()
    kw = dict(ref_start=baseline[0], ref_end=baseline[1])

    def std(col, kind='z'):
        return dfeat.standardized_index(df, col, kind, prov_col, **kw)

    df['LST_DAY'] = df[['LST_Day_Terra', 'LST_Day_Aqua']].mean(axis=1, skipna=False)
    df['LST_MEAN'] = df[LST_RAW].mean(axis=1, skipna=False)
    raw_z = {'LST_DAY': std('LST_DAY'), 'LST_MEAN': std('LST_MEAN')}
    ref_end = f'{pd.Timestamp(drift_from).year - 1}-12-31'
    drift_tbl = pd.concat([lst_drift_table(df.assign(_z=raw_z['LST_DAY']), '_z', 'TMAX_ANOM', date_col, ref_end).assign(series='LST_DAY vs TMAX_ANOM'),
                           lst_drift_table(df.assign(_z=raw_z['LST_MEAN']), '_z', 'SKT_ANOM', date_col, ref_end).assign(series='LST_MEAN vs SKT_ANOM')],
                          ignore_index=True) if {'TMAX_ANOM', 'SKT_ANOM'} <= set(df.columns) else pd.DataFrame()
    shifts = []
    if drift == 'era5_anchor':
        for raw, ref in (('LST_DAY', 'TMAX_ANOM'), ('LST_MEAN', 'SKT_ANOM')):
            if ref not in df.columns:
                raise KeyError(f"drift='era5_anchor' needs the ERA5-Land {ref} (run dfeat.add_hourly_derived_features first)")
            df[raw], sh = anchor_national_level(df, raw, ref, prov_col, drift_from, baseline, date_col)
            shifts.append(sh.assign(series=raw))
    df['LST_ANOM'] = std('LST_MEAN')
    df['LST_DAY_ANOM'] = std('LST_DAY')
    df['TCI_MODIS'] = 100 - std('LST_DAY', 'pct')
    if 'temp_2m_max' in df.columns:
        df['LST_TA'] = df['LST_DAY'] - df['temp_2m_max']
        df['LST_TA_ANOM'] = std('LST_TA')
    # plain records, not DataFrames: pandas compares ``attrs`` when frames are concatenated
    df.attrs['lst_drift'] = drift_tbl.to_dict('records')
    df.attrs['lst_shift'] = pd.concat(shifts, ignore_index=True).to_dict('records') if shifts else []
    return df


def lst_drift_table(df, sat_z, ref_z, date_col='date', ref_end='2019-12-31'):
    """Yearly drift check of a satellite anomaly against an independent reanalysis anomaly: the national mean of
    ``sat_z - ref_z`` per year, with the baseline years' mean and spread.  A change of overpass time shows up as a departure
    after the baseline (Terra's daytime LST departed by -0.8 sigma in 2021 and -3.8 sigma in 2026 in the 19 Nov check).
    ``flag``: |difference - baseline mean| > 2 baseline SD of the yearly differences."""
    d = pd.DataFrame({'year': df[date_col].dt.year, 'diff': df[sat_z] - df[ref_z]}).dropna()
    yr = d.groupby('year')['diff'].agg(['mean', 'count']).rename(columns={'mean': 'mean_diff', 'count': 'n'}).reset_index()
    base = yr[yr['year'] <= pd.Timestamp(ref_end).year]['mean_diff']
    mu, sd = (float(base.mean()), float(base.std())) if len(base) > 2 else (0.0, np.nan)
    yr['departure'] = yr['mean_diff'] - mu
    yr['flag'] = yr['departure'].abs() > 2 * sd if np.isfinite(sd) else False
    return yr


def thermal_source_check(df, events, window_fn, prov_col, pairs=(('LST_ANOM', 'SKT_ANOM'), ('LST_DAY_ANOM', 'TMAX_ANOM'),
                                                                   ('TCI_MODIS', 'TCI_ERA5'), ('VHI_MODIS', 'VHI_ERA5'))):
    """MODIS against ERA5, per event: Spearman correlation across provinces of the window means of each MODIS / ERA5 pair
    and the share of province-months with a MODIS value.  The ERA5 set is the check on the MODIS set."""
    rows = []
    for ev, info in events.items():
        ws, we = window_fn(info['report_date'])
        w = df[(df['date'] >= ws) & (df['date'] <= we)]
        for m, e in pairs:
            if m not in w.columns or e not in w.columns:
                continue
            g = w.groupby(prov_col)[[m, e]].mean().dropna()
            rows.append({'event': ev, 'modis': m, 'era5': e, 'n_provinces': len(g),
                         'modis_coverage': round(float(w[m].notna().mean()), 3),
                         'spearman': round(float(g[m].corr(g[e], method='spearman')), 3) if len(g) > 4 else np.nan})
    return pd.DataFrame(rows)


# ── Vegetation and land surface (MODIS) ──────────────────────────────────────
def _vegetation_blocks(df, prov_col, baseline, baseline_acc=BASELINE_METEO, scales=factors.VEG_SCALES):
    """VCI / VHI and, for EVI, LAI, FAPAR, kNDVI, NDWI and BSI, SPI-style standardised anomalies at 1 (``*_ANOM``), 3 and 6
    months (``*_3``, ``*_6``), plus the static province level (``*_STATIC``, a diagnostic, not a candidate).

    A raw event-window value mostly separates provinces (land use, bare-soil share, irrigation) and carries the season of
    the window, which differs between events, so only standardised anomalies are candidates.  The 1-month anomaly is the
    departure from the same calendar month of the baseline; the k-month anomalies are built like SPI-k (``add_accumulated_
    anomalies``).  VHI = 0.5 VCI + 0.5 TCI, where TCI comes from ERA5-Land skin temperature
    (``dfeat.add_hourly_derived_features``)."""
    def std(col, kind='z'):
        return dfeat.standardized_index(df, col, kind, prov_col, ref_start=baseline[0], ref_end=baseline[1])

    # LSWI (Xiao et al. 2004): MODIS band 2 (NIR) and band 6 (SWIR, 1640 nm); called NDWI here until 5 Dec 2026
    df['LSWI'] = (df['NIR'] - df['SWIR']) / (df['NIR'] + df['SWIR'] + 1e-9)
    if 'SWIR2' in df.columns:
        # NMDI (Wang & Qu 2007): (R860 - (R1640 - R2130)) / (R860 + (R1640 - R2130)), MODIS bands 2, 6 and 7
        _d = df['SWIR'] - df['SWIR2']
        df['NMDI'] = (df['NIR'] - _d) / (df['NIR'] + _d).where((df['NIR'] + _d).abs() > 1e-9)
    df['kNDVI'] = np.tanh((df['NDVI'] ** 2) / (0.5 ** 2))
    df['BSI'] = ((df['SWIR'] + df['RED']) - (df['NIR'] + df['BLUE'])) / \
                ((df['SWIR'] + df['RED']) + (df['NIR'] + df['BLUE']) + 1e-9)
    df['LAI'], df['FAPAR'] = df['Lai'], df['Fpar']
    df['VCI'] = std('EVI', 'pct')
    if 'TCI' in df.columns:
        df['VHI'] = 0.5 * df['VCI'] + 0.5 * df['TCI']
    in_base = ((df['date'] >= pd.Timestamp(baseline[0])) & (df['date'] <= pd.Timestamp(baseline[1]))).to_numpy()
    for name in factors.VEG_BASES:
        if name not in df.columns:           # NMDI without the SWIR2 supplement
            continue
        df[f'{name}_ANOM'] = std(name)
        df[f'{name}_STATIC'] = df[prov_col].map(df.loc[in_base].groupby(prov_col)[name].mean())
    return add_accumulated_anomalies(df, prov_col, scales=scales, baseline=baseline_acc)


def add_accumulated_anomalies(df, prov_col, bases=factors.VEG_BASES, scales=factors.VEG_SCALES, baseline=BASELINE_METEO):
    """``<name>_<k>``: SPI-style accumulated vegetation anomaly.  The mean of the monthly index over the last k months (all k
    months required, as for SPI-k) is standardised per province and calendar month (z-score) against ``baseline``, the same
    2001-2020 reference years as SPI / SPEI.  Only months up to the date enter, so the value at the report month describes
    the episode up to the report; nothing after it.  Like SPI, it needs the monthly series of each province to be
    complete; a missing month makes the k windows that contain it NaN (``dfeat.monthly_accumulate`` re-grids the series)."""
    for name in bases:
        if name not in df.columns:
            continue
        for k in scales:
            df[f'{name}_{k}'] = dfeat.standardized_index(df, name, 'z', prov_col, k=k, accumulate='mean',
                                                         ref_start=baseline[0], ref_end=baseline[1]).to_numpy()
    return df


# ── Is the static province level still valid? ────────────────────────────────
def static_stability(df, prov_col, bases=factors.VEG_BASES, baseline=BASELINE_EO):
    """Does a province keep its level inside the baseline?  The province means of the first and the second half of the
    baseline are compared per index across provinces.

    pearson / spearman  agreement of the two halves across provinces (close to 1: the level is a stable province trait)
    mean_shift          average change from the first to the second half (a common trend, e.g. sensor drift or greening)
    level_sd            spread of the province levels (the yardstick for a change)
    share_changed       share of provinces that moved by more than half of ``level_sd`` away from the common shift
    """
    d = df[(df['date'] >= pd.Timestamp(baseline[0])) & (df['date'] <= pd.Timestamp(baseline[1]))]
    mid = pd.Timestamp(baseline[0]) + (pd.Timestamp(baseline[1]) - pd.Timestamp(baseline[0])) / 2
    first, second = d[d['date'] <= mid], d[d['date'] > mid]
    rows = []
    for n in bases:
        if n not in d.columns:
            continue
        a, b = first.groupby(prov_col)[n].mean(), second.groupby(prov_col)[n].mean()
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
        if len(j) < 5 or j['a'].std() == 0:
            continue
        shift = j['b'] - j['a']
        rows.append({'index': n, 'n_provinces': int(len(j)), 'pearson': float(j['a'].corr(j['b'])),
                     'spearman': float(j['a'].corr(j['b'], method='spearman')), 'mean_shift': float(shift.mean()),
                     'level_sd': float(j['a'].std()),
                     'share_changed': float(((shift - shift.mean()).abs() > 0.5 * j['a'].std()).mean())})
    return pd.DataFrame(rows)


def static_shift(df, prov_col, bases=factors.VEG_BASES, baseline=BASELINE_EO, recent_from='2021-01-01', z_limit=3.5,
                 min_years=2):
    """Has a province moved away from its stored static level since the baseline?  For each province and index the mean of
    the complete calendar years from ``recent_from`` on is compared with the static level; z divides the difference by the
    year-to-year spread of the baseline's annual means (over sqrt(number of recent years)).  ``|z| > z_limit`` is flagged:
    that province's static level no longer describes it and should be refreshed (re-baseline and refit).  A flag is a
    screen, not a proof: with about 80 provinces x 6 indices a few chance flags are expected at 3.5.  Returns
    ``(table, flagged)``; both are empty when fewer than ``min_years`` complete recent years exist."""
    d = df.copy()
    d['_year'] = d['date'].dt.year
    in_base = (d['date'] >= pd.Timestamp(baseline[0])) & (d['date'] <= pd.Timestamp(baseline[1]))
    recent = d[d['date'] >= pd.Timestamp(recent_from)]
    full = recent.groupby('_year')['date'].nunique()
    years = full[full >= 12].index
    if len(years) < min_years:
        return pd.DataFrame(), pd.DataFrame()
    recent = recent[recent['_year'].isin(years)]
    rows = []
    for n in bases:
        if n not in d.columns:
            continue
        static = d[in_base].groupby(prov_col)[n].mean()
        sd_year = d[in_base].groupby([prov_col, '_year'])[n].mean().groupby(prov_col).std()
        rec = recent.groupby(prov_col)[n].mean()
        t = pd.concat([static, rec, sd_year], axis=1, keys=['static', 'recent', 'sd_year']).dropna()
        n_base = int(d[in_base]['_year'].nunique())
        t['z'] = (t['recent'] - t['static']) / (t['sd_year'].where(t['sd_year'] > 0) * np.sqrt(1.0 / len(years) + 1.0 / max(n_base, 1)))
        t['index'], t['years'] = n, f'{years.min()}-{years.max()}'
        rows.append(t.reset_index().rename(columns={prov_col: 'province'}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if out.empty:
        return out, out
    out['flag'] = out['z'].abs() > z_limit
    return out, out[out['flag']].sort_values('z', key=lambda x: -x.abs()).reset_index(drop=True)


def expansion_indices(df, prov_col, baseline_eo=BASELINE_EO, baseline_lst=None):
    """Indices added to the pool on 9 Dec 2026 (``factors.EXPANSION_2026_12_09``) and the SVTR benchmark.  Each needs only
    columns Module01 already has, so no new extraction is required; an index whose inputs are missing is skipped.

      VSDI       1 - [(SWIR - BLUE) + (RED - BLUE)]  (Zhang et al. 2013; MODIS bands 6, 3, 1), 0 = dry .. 1 = wet
      VSMI       0.5 VCI + 0.5 SMI  (VHI's construction with the root-zone soil-moisture percentile in place of TCI), 0-100
      CWSI_ANOM  CWSI z-scored per province and calendar month against ``baseline_eo`` (as TVDI_ANOM)
      SVTR       NDVI / LST_DAY[K] z-scored per province and calendar month against the MODIS LST baseline (benchmark only)
    """
    if {'SWIR', 'BLUE', 'RED'} <= set(df.columns):
        df['VSDI'] = 1.0 - ((df['SWIR'] - df['BLUE']) + (df['RED'] - df['BLUE']))
    if {'VCI', 'SMI'} <= set(df.columns):
        df['VSMI'] = 0.5 * df['VCI'] + 0.5 * df['SMI']
    if 'CWSI' in df.columns:
        df['CWSI_ANOM'] = dfeat.standardized_index(df, 'CWSI', 'z', prov_col, ref_start=baseline_eo[0], ref_end=baseline_eo[1])
    if {'NDVI', 'LST_DAY'} <= set(df.columns):
        bl = baseline_lst or BASELINE_LST
        df['VTR'] = df['NDVI'] / (df['LST_DAY'] + 273.15)
        df['SVTR'] = dfeat.standardized_index(df, 'VTR', 'z', prov_col, ref_start=bl[0], ref_end=bl[1])
    return df


def compute_indicators(df, prov_col, baseline_eo=BASELINE_EO, baseline_meteo=BASELINE_METEO, scales=factors.SCALES,
                       gap_fill_months=GAP_FILL_MONTHS, thermal=None, lst_drift='era5_anchor'):
    """All indicators of every factor, appended to a copy of ``df`` (sorted by province and date).

    Rainfall indicators use GPM IMERG; evaporation, soil moisture, runoff, VPD, air and skin temperature use ERA5-Land
    (``dfeat.add_hourly_derived_features``, shared with Module00); vegetation, canopy water and bare soil use MODIS,
    standardised against ``baseline_eo``.  Where the MODIS LST columns (``LST_RAW``, see ``merge_lst``) are present the MODIS
    temperature indicators are added too (``modis_lst_features``).  ``thermal`` ('modis' | 'era5', default
    ``factors.THERMAL_SOURCE``) decides which TCI the plain ``TCI`` / ``VHI`` columns use; both versions are always kept as
    ``TCI_ERA5`` / ``VHI_ERA5`` and ``TCI_MODIS`` / ``VHI_MODIS`` for the check.  Interior gaps of up to ``gap_fill_months``
    in the MODIS series (cloud) are interpolated first; ``out.attrs['gap_fill_share']`` records how much was filled."""
    thermal = factors.thermal_source(thermal)
    df = df.sort_values([prov_col, 'date']).reset_index(drop=True).copy()
    has_lst = set(LST_RAW) <= set(df.columns)
    if thermal == 'modis' and not has_lst:
        raise KeyError(f'thermal source is MODIS but the table has no {LST_RAW}: merge the Module00 Section 13 LST supplement '
                       '(indicators.merge_lst) or use thermal="era5"')
    filled = None
    if gap_fill_months:
        extra = [c for c in SUPPLEMENT_SATELLITE_COLS if c in df.columns]
        df, filled = dfeat.interpolate_short_gaps(df, SATELLITE_COLS + (LST_RAW if has_lst else []) + extra, prov_col,
                                                  limit=gap_fill_months)
        df = df.reset_index(drop=True)
    df = dfeat.add_hourly_derived_features(df, prov_col, scales=tuple(scales),
                                           ref_start=baseline_meteo[0], ref_end=baseline_meteo[1])
    attrs = {}
    if 'TCI' in df.columns:
        df['TCI_ERA5'] = df['TCI']
    if has_lst:
        df = modis_lst_features(df, prov_col, drift=lst_drift)
        attrs = {k: df.attrs[k] for k in ('lst_drift', 'lst_shift')}
        if thermal == 'modis':
            df['TCI'] = df['TCI_MODIS']
    df = _vegetation_blocks(df, prov_col, baseline_eo)
    if 'TVDI' in df.columns:
        # TVDI_ANOM (6 Dec 2026, Space): TVDI standardised per province and calendar month against the baseline, like every
        # other anomaly.  The raw TVDI is a position in the national LST-NDVI space and is mostly a province trait (87 % of
        # its variance is between provinces in the 6 Dec run); the anomaly keeps only this episode's departure.
        df['TVDI_ANOM'] = dfeat.standardized_index(df, 'TVDI', 'z', prov_col, ref_start=baseline_eo[0], ref_end=baseline_eo[1])
    df = expansion_indices(df, prov_col, baseline_eo)
    vci = df['VCI']
    for name in ('ERA5', 'MODIS'):
        if f'TCI_{name}' in df.columns:
            df[f'VHI_{name}'] = 0.5 * vci + 0.5 * df[f'TCI_{name}']
    df.attrs.update(attrs)
    df.attrs['thermal_source'] = thermal
    if filled is not None:
        df.attrs['gap_fill_share'] = filled.round(4).to_dict()
    return df


# ── Duration / severity ──────────────────────────────────────────────────────
def add_runs(df, prov_col, bases=None, threshold=DROUGHT_Z):
    """Run-theory duration / severity columns for the bases present in ``df`` (default ``run_bases()``: the temperature
    index of the active thermal source); returns (df, base list)."""
    bases = [b for b in (run_bases() if bases is None else bases) if b in df.columns]
    return dfeat.add_run_metrics(df, bases, prov_col, threshold=threshold), bases


# ── Candidate list ───────────────────────────────────────────────────────────
def candidate_columns(df, events, window_fn, run_bases=(), min_coverage=MIN_COVERAGE):
    """Candidates (registry order) with enough non-NaN coverage inside the window of EVERY event.

    The coverage is checked per event, not pooled: a candidate that is missing in one event (e.g. an index whose product
    starts after the event, or a long accumulation that cannot be built yet) would otherwise be selected, leave that event
    unscored and make CADI and the benchmarks score different province-events.  Returns (eligible columns,
    {dropped column: lowest per-event coverage}).  ``window_fn(report_date) -> (start, end)``."""
    wanted = [c for c in factors.candidates(run_bases=run_bases) if c in df.columns]
    per_event = []
    for info in events.values():
        ws, we = window_fn(info['report_date'])
        rows = ((df['date'] >= ws) & (df['date'] <= we)).to_numpy()
        per_event.append(df.loc[rows, wanted].notna().mean() if rows.any() else pd.Series(0.0, index=wanted))
    cov = pd.concat(per_event, axis=1).min(axis=1) if per_event else pd.Series(0.0, index=wanted)
    return [c for c in wanted if cov[c] >= min_coverage], {c: round(float(cov[c]), 3) for c in wanted if cov[c] < min_coverage}
