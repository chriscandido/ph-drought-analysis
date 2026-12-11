import numpy as np
import pandas as pd
import pytest

from common import drought_features as df_, factors


def _frame(n_years=20, groups=('A', 'B'), seed=0, gaps=()):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2005-01-01', periods=12 * n_years, freq='MS')
    rows = []
    for g in groups:
        rain = rng.gamma(2.0, 60.0, len(dates))
        pet = 120 + 20 * np.sin(2 * np.pi * dates.month / 12) + rng.normal(0, 8, len(dates))
        rows.append(pd.DataFrame({'prov': g, 'date': dates, 'rain': rain, 'pet': pet,
                                  'pixel_id': g + '_1'}))
    d = pd.concat(rows, ignore_index=True)
    for i in gaps:
        d = d.drop(index=i)
    return d


def test_accumulate_leaves_nan_across_missing_month_instead_of_stretching_window():
    d = _frame(groups=('A',))
    gap_idx = d.index[d['date'] == '2010-06-01'][0]
    d = d.drop(index=gap_idx)
    acc = df_.monthly_accumulate(d, 'rain', 3, 'prov')
    jul = d.index[d['date'] == '2010-07-01'][0]
    aug = d.index[d['date'] == '2010-08-01'][0]
    sep = d.index[d['date'] == '2010-09-01'][0]
    assert np.isnan(acc[jul]) and np.isnan(acc[aug])          # windows touching the gap
    assert not np.isnan(acc[sep])


def test_accumulate_matches_manual_sum():
    d = _frame(groups=('A',))
    acc = df_.monthly_accumulate(d, 'rain', 3, 'prov')
    assert acc.iloc[10] == pytest.approx(d['rain'].iloc[8:11].sum())


@pytest.mark.parametrize('kind,col', [('spi', 'rain'), ('eddi', 'pet'), ('z', 'pet')])
def test_standardised_indices_are_roughly_standard_normal(kind, col):
    d = _frame(n_years=40)
    z = df_.standardized_index(d, col, kind, 'prov')
    assert abs(z.mean()) < 0.1 and 0.85 < z.std() < 1.15


def test_spei_is_roughly_standard_normal_and_has_no_inf():
    d = _frame(n_years=40)
    d['D'] = d['rain'] - d['pet']
    z = df_.standardized_index(d, 'D', 'spei', 'prov', k=3)
    assert np.isfinite(z.dropna()).all() and abs(z.mean()) < 0.15


def test_eddi_positive_when_evaporative_demand_is_high():
    d = _frame(n_years=30, groups=('A',))
    hot = d['date'] == '2020-04-01'
    d.loc[hot, 'pet'] = d['pet'].max() + 50
    z = df_.standardized_index(d, 'pet', 'eddi', 'prov')
    assert z[hot].iloc[0] > 1.8        # empirical percentile caps near 2 for n=30


def test_reference_period_excludes_evaluation_years():
    d = _frame(n_years=30, groups=('A',))
    full = df_.standardized_index(d, 'rain', 'z', 'prov')
    ref = df_.standardized_index(d, 'rain', 'z', 'prov', ref_end='2015-12-31')
    assert not np.allclose(full.dropna(), ref.dropna())


def test_aggregate_to_province_skips_nan_and_counts_pixels():
    d = pd.DataFrame({'prov': ['A'] * 3, 'date': pd.Timestamp('2020-01-01'),
                      'pixel_id': ['p1', 'p2', 'p3'], 'x': [1.0, 3.0, np.nan]})
    out = df_.aggregate_to_province(d, 'prov', ['x'])
    assert out['x'].iloc[0] == 2.0 and out['n_pixels'].iloc[0] == 3


def test_fill_short_gaps_does_not_fabricate_tail_or_backfill():
    d = pd.DataFrame({'prov': 'A', 'date': pd.date_range('2025-01-01', periods=8, freq='MS'),
                      'x': [np.nan, 1, 2, np.nan, np.nan, np.nan, np.nan, np.nan]})
    out = df_.fill_short_gaps(d, ['x'], 'prov', limit=2)
    assert np.isnan(out['x'].iloc[0])                       # no back-fill
    assert out['x'].tolist()[3:5] == [2.0, 2.0]             # 2 months carried
    assert out['x'].iloc[5:].isna().all()                   # tail stays missing


def test_last_valid_report_flags_dead_source():
    d = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=24, freq='MS'),
                      'a': np.arange(24.0)})
    d['b'] = np.where(d['date'] < '2025-01-01', 1.0, np.nan)
    rep = df_.last_valid_report(d, ['a', 'b', 'missing'])
    assert rep.loc['a', 'last_valid'] == pd.Timestamp('2025-12-01')
    assert rep.loc['b', 'last_valid'] == pd.Timestamp('2024-12-01')
    assert pd.isna(rep.loc['missing', 'last_valid'])


def test_hourly_derived_feature_columns_created():
    d = _frame(n_years=20, groups=('A', 'B'))
    d['Rainfall_mm'] = d['rain']
    d['PET_ERA5_mm'] = d['pet']
    d['ET_ERA5_mm'] = d['pet'] * (0.6 + 0.1 * np.sin(np.arange(len(d)) * 0.7))   # a varying ET / PET ratio (ESI is its z)
    d['VPD_kPa'] = 1 + 0.1 * np.sin(np.arange(len(d)))
    d['SRO_mm'], d['SSRO_mm'] = d['rain'] * 0.2, d['rain'] * 0.1
    d['RZSM'] = 0.3 + 0.02 * np.sin(np.arange(len(d)))
    d['temp_2m_max'] = 32 + np.cos(np.arange(len(d)))
    out = df_.add_hourly_derived_features(d, 'prov')
    expected = ['SPI_3', 'SPEI_3', 'RDI_3', 'SRI_3', 'SSRI_3', 'SMI', 'SM_ZSCORE', 'SM_ANOM', 'ETI', 'ESI',
                'EDDI_1', 'EDDI_3', 'EDDI_6', 'VPD_ANOM', 'TMAX_ANOM']
    for c in expected:
        assert c in out.columns and out[c].notna().sum() > 100, c
    assert out['ESI'].abs().max() < 6          # ESI = standardized anomaly of ET / PET (Anderson et al. 2011), not the raw ratio
    assert not any(c.endswith(('_CHIRPS', '_ERA5')) and c.startswith(('SPI', 'SPEI')) for c in out.columns)   # one rainfall source
    assert 'ESI_ERA5' not in out.columns and 'RAINDAYS_ANOM' not in out.columns                                # a single ESI


def test_loglogistic_pwm_fit_recovers_known_parameters():
    rng = np.random.default_rng(1)
    u = rng.uniform(size=200_000)
    x = -100 + 80 * (u / (1 - u)) ** (1 / 4)
    alpha, beta, gamma = df_._pwm_loglogistic(x)
    assert alpha == pytest.approx(80, rel=0.03)
    assert beta == pytest.approx(4, rel=0.03)
    assert gamma == pytest.approx(-100, abs=3)


def test_spei_is_not_mostly_nan_on_ordinary_data():
    d = _frame(n_years=16, groups=('A',))
    d['D'] = d['rain'] - d['pet']
    z = df_.standardized_index(d, 'D', 'spei', 'prov', k=3)
    assert z.notna().mean() > 0.8


def test_aggregate_to_province_masks_months_with_too_few_valid_pixels():
    rows = []
    for m, valid in [('2020-01-01', 4), ('2020-02-01', 1)]:
        for k in range(4):
            rows.append({'prov': 'A', 'date': pd.Timestamp(m), 'pixel_id': f'p{k}',
                         'x': 10.0 if k < valid else np.nan})
    out = df_.aggregate_to_province(pd.DataFrame(rows), 'prov', ['x'], min_valid_frac=0.5)
    assert out['x'].iloc[0] == 10.0 and np.isnan(out['x'].iloc[1])
    assert (out['n_pixels'] == 4).all()


# ── percentile / baseline ────────────────────────────────────────────────────
def test_percentile_is_0_to_100_and_monotonic_in_the_value():
    d = _frame(n_years=25, groups=('A',))
    p = df_.standardized_index(d, 'pet', 'pct', 'prov')
    assert p.between(0, 100).all()
    jan = d['date'].dt.month == 1
    order = d.loc[jan, 'pet'].argsort().to_numpy()
    assert (np.diff(p[jan].to_numpy()[order]) >= 0).all()
    assert abs(p.mean() - 50) < 3            # a baseline value is its own mid-rank percentile


def test_percentile_saturates_beyond_the_baseline_and_ignores_later_years():
    d = _frame(n_years=30, groups=('A',))                      # 2005-2034
    d.loc[d['date'] == '2030-04-01', 'pet'] = 1e6              # outside a 2005-2020 baseline
    p = df_.standardized_index(d, 'pet', 'pct', 'prov', ref_start='2005-01-01', ref_end='2020-12-31')
    assert p[d['date'] == '2030-04-01'].iloc[0] == 100.0
    # changing a post-baseline value must not move any in-baseline percentile
    d2 = d.copy()
    d2.loc[d2['date'] == '2028-04-01', 'pet'] = -1e6
    p2 = df_.standardized_index(d2, 'pet', 'pct', 'prov', ref_start='2005-01-01', ref_end='2020-12-31')
    inb = d['date'] <= '2020-12-31'
    assert np.allclose(p[inb], p2[inb], equal_nan=True)


def test_calendar_climatology_uses_only_baseline_years():
    d = _frame(n_years=30, groups=('A',))
    d.loc[d['date'] >= '2021-01-01', 'pet'] += 1000
    c = df_.calendar_climatology(d, 'pet', 'prov', ref_start='2005-01-01', ref_end='2020-12-31')
    assert c.max() < 400


# ── fixed bounds ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize('name,bounds', [
    ('VCI', (0, 100)), ('SMI', (0, 100)), ('ESI', (-3, 3)), ('SPI_3', (-3, 3)),
    ('SPEI_3', (-3, 3)), ('EDDI_6', (-3, 3)), ('SM_ZSCORE', (-3, 3)), ('TMAX_ANOM', (-3, 3)),
    ('SKT_ANOM', (-3, 3)), ('TCI', (0, 100)), ('VHI', (0, 100)), ('BSI_ANOM', (-3, 3)), ('kNDVI_ANOM', (-3, 3)), ('LAI_ANOM', (-3, 3)), ('DUR_SPI_3', (0, 12)), ('SEV_VCI', (0, 20)),
    ('SPI_3_Z', (-3, 3)), ('PDSI', (-10, 10)),
])
def test_index_bounds_are_fixed_by_meaning(name, bounds):
    assert df_.index_bounds(name) == bounds


def test_index_bounds_refuse_unknown_names():
    with pytest.raises(KeyError):
        df_.index_bounds('SOMETHING_NEW')


# ── run theory ───────────────────────────────────────────────────────────────
def test_drought_runs_duration_and_severity():
    z = np.array([0, -1.5, -2.0, -0.5, -1.2, -1.1, 0.2])
    dur, sev = df_.drought_runs(z, threshold=-1.0)
    assert dur.tolist() == [0, 1, 2, 0, 1, 2, 0]
    assert np.allclose(sev, [0, 1.5, 3.5, 0, 1.2, 2.3, 0])


def test_nan_month_ends_a_run():
    dur, *_ = df_.drought_runs(np.array([-2.0, np.nan, -2.0]))
    assert dur[0] == 1 and np.isnan(dur[1]) and dur[2] == 1


def test_run_metrics_orient_each_index_correctly_and_handle_gaps():
    dates = pd.date_range('2020-01-01', periods=6, freq='MS')
    d = pd.DataFrame({'prov': 'A', 'date': dates,
                      'VCI': [50, 5, 4, 50, 50, 50],            # percentile: low = drought
                      'EDDI_3': [0, 2.0, 2.2, 0, 0, 0],         # high = drought
                      'SPI_3': [0, -2.0, np.nan, -2.0, 0, 0]})
    out = df_.add_run_metrics(d, ['VCI', 'EDDI_3', 'SPI_3'], 'prov')
    assert out['DUR_VCI'].tolist() == [0, 1, 2, 0, 0, 0]
    assert out['DUR_EDDI_3'].tolist() == [0, 1, 2, 0, 0, 0]
    assert out['DUR_SPI_3'].iloc[[1, 3]].tolist() == [1, 1] and np.isnan(out['DUR_SPI_3'].iloc[2])
    d2 = d.drop(index=1)                                        # missing month breaks the run, no stretching
    o2 = df_.add_run_metrics(d2, ['VCI'], 'prov')
    assert o2['DUR_VCI'].max() == 1        # Mar is a fresh 1-month run, not a continuation of the missing Feb


def test_event_run_summary_picks_peak_duration_and_onset():
    dates = pd.date_range('2016-01-01', periods=12, freq='MS')
    z = [0, 0, -1.5, -2, -2, 0, 0, -1.3, 0, 0, 0, 0]
    d = pd.DataFrame({'prov': 'A', 'date': dates, 'SPI_3': z})
    d = df_.add_run_metrics(d, ['SPI_3'], 'prov')
    s = df_.event_run_summary(d, ['SPI_3'], 'prov', pd.Timestamp('2016-01-01'),
                              pd.Timestamp('2016-12-01'), pd.Timestamp('2016-05-31'))
    row = s.loc['A']
    assert row['SPI_3__max_dur'] == 3 and row['SPI_3__peak_sev'] == pytest.approx(5.5)
    assert row['SPI_3__n_dry'] == 4 and row['SPI_3__onset_t'] == -2      # March vs report month May


@pytest.mark.parametrize('name,factor', [
    ('SPI_3', 'Meteorological'), ('SPEI_3', 'Meteorological'), ('SSRI', 'Hydrological'),
    ('SMI', 'Soil Moisture'), ('EDDI_3', 'Evaporative'), ('ESI', 'Evaporative'),
    ('VPD_ANOM', 'Thermal'), ('TMAX_ANOM', 'Thermal'), ('SKT_ANOM', 'Thermal'), ('TCI', 'Thermal'), ('VCI', 'Vegetation'),
    ('VHI', 'Vegetation'), ('BSI_ANOM', 'Vegetation'), ('kNDVI_ANOM', 'Vegetation'), ('NDWI_ANOM', 'Vegetation'),
    ('BSI_STATIC', 'Vegetation'), ('NDWI_STATIC', 'Vegetation'), ('EVI_ANOM', 'Vegetation'), ('LAI_ANOM', 'Vegetation'), ('FAPAR_ANOM', 'Vegetation'),
    ('DUR_SPI_3', 'Meteorological'), ('SEV_VCI', 'Vegetation'), ('SEV_EDDI_3', 'Evaporative'),
    ('SOMETHING', 'Unclassified'),
])
def test_factor_of_covers_new_indices_and_run_metrics(name, factor):
    assert factors.factor_of(name) == factor


# ── short-gap interpolation, data currency, satellite consistency ────────────────────────────────────────────
def test_short_interior_gaps_are_interpolated_and_nothing_else():
    d = pd.date_range('2020-01-01', periods=10, freq='MS')
    x = pd.Series([1.0, 2, np.nan, np.nan, 5, np.nan, np.nan, np.nan, 9, np.nan], index=d)
    df = pd.DataFrame({'prov': 'A', 'date': d, 'EVI': x.to_numpy()})
    out, share = df_.interpolate_short_gaps(df, ['EVI'], 'prov', limit=2)
    v = out['EVI'].to_numpy()
    assert v[2] == pytest.approx(3.0) and v[3] == pytest.approx(4.0)                  # a 2-month gap is bridged linearly
    assert np.isnan(v[5:8]).sum() >= 1 and np.isnan(v[-1])                              # a 3-month gap and the series end stay missing
    assert share['EVI'] == pytest.approx(2 / 10 + (v[5:8].size - np.isnan(v[5:8]).sum()) / 10, abs=0.11)


def test_data_currency_flags_a_source_that_ends_early():
    d = pd.date_range('2025-01-01', '2026-10-01', freq='MS')
    df = pd.DataFrame({'date': d, 'Rainfall_mm': 1.0, 'ET_mm': np.where(d <= '2025-12-01', 1.0, np.nan)})
    cur = df_.data_currency(df, {'IMERG': ['Rainfall_mm'], 'MOD16': ['ET_mm'], 'absent': ['nope']}).set_index('source')
    assert cur.loc['IMERG', 'status'] == 'ok' and cur.loc['IMERG', 'months_behind'] == 0
    assert cur.loc['MOD16', 'status'] == 'LAGGING' and cur.loc['MOD16', 'months_behind'] == 10
    assert 'absent' not in cur.index


def test_skin_temperature_gives_the_thermal_indicators_with_the_right_orientation():
    rng = np.random.default_rng(3)
    d = pd.date_range('2001-01-01', '2024-12-01', freq='MS')
    noise = rng.normal(0, 1, len(d))
    skt = 28 + 2 * np.sin(d.month.values / 12 * 2 * np.pi) + noise
    df = pd.DataFrame({'prov': 'A', 'date': d, 'SKT': skt})
    out = df_.add_hourly_derived_features(df, 'prov', ref_start='2001-01-01', ref_end='2020-12-31')
    assert out['SKT_ANOM'].corr(pd.Series(noise)) > 0.95 and out['SKT_ANOM'].corr(out['TCI']) < -0.9   # hotter than usual = lower TCI = stress
    assert out['TCI'].dropna().between(0, 100).all()
    assert df_.dry_sign('SKT_ANOM') == -1.0 and df_.dry_sign('BSI_ANOM') == -1.0 and df_.dry_sign('EVI_ANOM') == 1.0


def test_run_metrics_are_high_is_stress_whatever_the_base():
    """DUR_/SEV_ count and sum dry months, so high = stress even when the base index is low = dry (SPEI, SMI, VHI)."""
    for c in ('DUR_SPEI_3', 'SEV_SPEI_3', 'SEV_SPI_3', 'DUR_SMI', 'DUR_VHI', 'SEV_EDDI_3', 'DUR_SKT_ANOM'):
        assert df_.dry_sign(c) == -1.0, c
    assert df_.dry_sign('SPEI_3') == 1.0 and df_.dry_sign('EDDI_3') == -1.0


def test_tvdi_is_zero_on_the_wet_edge_and_one_on_the_dry_edge():
    rng = np.random.default_rng(0)
    nd = rng.uniform(0.2, 0.8, 4000)
    dry = 50 - 20 * nd                                   # dry edge Ts_max = 50 - 20 NDVI
    ts = 25 + rng.uniform(0, 1, nd.size) * (dry - 25)    # inside the triangle, wet edge 25
    ts[:3] = [25.0, 25.0, 25.0]
    f = pd.DataFrame({'date': pd.Timestamp('2020-01-01'), 'LST': ts, 'NDVI': nd})
    t, edges = df_.tvdi(f, 'LST', 'NDVI')
    assert edges['defined'].all() and abs(edges['b'].iloc[0] + 20) < 1.5 and abs(edges['ts_min'].iloc[0] - 25) < 1e-9
    assert t.between(0, 1).all() and t.iloc[:3].eq(0).all()
    assert np.corrcoef(t, (ts - 25) / (dry - 25))[0, 1] > 0.98


def test_tvdi_month_without_a_space_stays_nan():
    f = pd.DataFrame({'date': pd.Timestamp('2020-01-01'), 'LST': [30.0] * 20, 'NDVI': np.linspace(0.3, 0.32, 20)})
    t, edges = df_.tvdi(f, 'LST', 'NDVI')
    assert t.isna().all() and not edges['defined'].any()


def test_new_candidates_tvdi_lswi_and_no_nmdi():
    c = factors.candidates()
    for name in ('TVDI', 'TVDI_ANOM', 'LSWI_ANOM', 'LSWI_3', 'LSWI_6'):
        assert name in c, name
    assert not any(n.startswith('NMDI') for n in c)          # dropped 6 Dec 2026: no band-7 coverage in the windows
    assert 'NDWI_ANOM' not in c
    assert factors.factor_of('TVDI') == factors.factor_of('TVDI_ANOM') == 'Soil Moisture'
    assert df_.dry_sign('TVDI') == df_.dry_sign('TVDI_ANOM') == -1 and df_.dry_sign('LSWI_ANOM') == 1
    assert df_.index_bounds('TVDI_ANOM') == (-3.0, 3.0)
    assert not df_.has_learned_direction('LSWI_ANOM') and not df_.has_learned_direction('TVDI_ANOM')


def test_degenerate_spei_fit_falls_back_to_the_empirical_percentile():
    ref = np.array([-1.0, -4.2, -17.8, -23.2, -59.8, -10.0, 97.4, -13.1, -69.2, -111.0, -18.4, -36.7, -644.6,
                    -26.2, -128.2, -56.6, -95.9, -6.2, -40.5, 22.9])
    with pytest.raises(ValueError):
        df_._pwm_loglogistic(ref)                                  # beta <= 1: no log-logistic fit
    df_.reset_spei_stats()
    x = np.array([-700.0, -30.0, 0.0, 120.0, np.nan])
    z = df_._fit_apply_spei(ref, x)
    assert np.isfinite(z[:4]).all() and np.isnan(z[4])            # no gap any more
    assert np.allclose(z[:4], df_._fit_apply_eddi(ref, x)[:4])     # same empirical standardisation as EDDI
    assert (np.diff(z[:4]) > 0).all()                              # wetter balance -> higher SPEI
    assert df_.SPEI_FIT_STATS == {'fits': 1, 'fallbacks': 1}


def test_spei_values_with_a_good_fit_are_unchanged_by_the_fallback():
    rng = np.random.default_rng(1)
    ref = rng.gamma(4.0, 25.0, 30) - 60.0
    a, b, g = df_._pwm_loglogistic(ref)
    x = np.array([-50.0, 0.0, 40.0])
    z = df_._fit_apply_spei(ref, x)
    expected = df_.norm_dist.ppf(np.clip(1.0 / (1.0 + (a / (x - g)) ** b), 1e-6, 1 - 1e-6))
    assert np.allclose(z, expected)
