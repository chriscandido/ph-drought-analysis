import numpy as np
import pandas as pd
import pytest

from common import events as dev, factors, indicators as ind, labels as dlabels, plotstyle as ps


def test_every_candidate_belongs_to_exactly_one_factor():
    cols = factors.candidates(run_bases=ind.RUN_BASES)
    assert 'Unclassified' not in {factors.factor_of(c) for c in cols}
    listed = [c for names in factors.indicator_names().values() for c in names]
    assert len(listed) == len(set(listed))                               # no indicator is listed under two factors
    for factor, names in factors.indicator_names().items():
        assert all(factors.factor_of(n) == factor for n in names), factor


def test_run_metrics_and_standardised_copies_inherit_the_factor():
    assert factors.factor_of('SEV_SPI_3') == factors.factor_of('SPI_3_Z') == 'Meteorological'
    assert factors.factor_of('DUR_VCI') == 'Vegetation'
    assert factors.factor_of('SRI_3') == 'Hydrological' and factors.factor_of('SSRI_6') == 'Hydrological'
    assert factors.factor_of('TMAX_ANOM') == 'Thermal' and factors.factor_of('ESI') == 'Evaporative'


def test_every_candidate_is_selectable():
    cols = factors.candidates(run_bases=ind.RUN_BASES)
    assert [c for c in cols if not factors.selectable(c)] == []
    assert set(factors.FACTOR_ORDER) == {f for f, v in factors.FACTORS.items() if v.selectable}


def test_every_raw_variable_feeds_a_factor():
    used = {v for f in factors.FACTORS.values() for v in f.raw}
    assert set(ind.REQUIRED_RAW) <= used


def test_factor_table_lists_each_indicator_once():
    tbl = factors.table(factors.candidates())
    members = [m for cell in tbl['indicators'] for m in cell.split(', ') if m]
    assert len(members) == len(set(members))


def test_palette_covers_every_factor_and_helpers_work():
    assert set(factors.FACTORS) <= set(ps.FACTOR_COLORS)
    assert len({ps.FACTOR_COLORS[f] for f in factors.FACTORS}) == len(factors.FACTORS)      # distinct colours
    assert ps.factor_color('SEV_SPI_3') == ps.FACTOR_COLORS['Meteorological']
    ps.apply()
    import matplotlib as mpl
    assert mpl.rcParams['font.size'] >= 12 and mpl.rcParams['axes.labelsize'] >= 14
    assert all(v >= 12 for v in ps.FS.values())


def test_plot_helpers_run_headless(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ps.apply()
    fig, ax = plt.subplots()
    ax.barh([0, 1], [1, 2])
    ps.label_bars(ax, np.arange(2), ['SPI_3', 'VCI'])
    ps.factor_legend(ax, ['Meteorological', 'Vegetation'])
    ps.panel_label(ax, '(a) test')
    assert ps.save(fig, 'x', str(tmp_path)).endswith('x.png') and (tmp_path / 'x.pdf').exists()
    assert ps.save(fig, 'y', None) is None


# ── events ───────────────────────────────────────────────────────────────────
def _monthly(provs=('A', 'B'), start='2015-01-01', end='2019-12-01'):
    d = pd.date_range(start, end, freq='MS')
    rows = [pd.DataFrame({'Pro_Name': p, 'date': d, 'X': np.arange(len(d), dtype=float) + i * 100,
                          'DUR_X': np.arange(len(d)) % 4}) for i, p in enumerate(provs)]
    return pd.concat(rows, ignore_index=True)


def test_pre_event_window_is_three_months_ending_at_the_report_month():
    df = _monthly()
    events = {'2018': {'report_date': '2018-04-30'}}
    ref, ts = dev.event_frames(df, events, ['X', 'DUR_X'], 'Pro_Name')
    a = df[df.Pro_Name == 'A'].set_index('date')['X']
    assert ref.loc[ref.province == 'A', 'X'].iloc[0] == pytest.approx(a[['2018-02-01', '2018-03-01', '2018-04-01']].mean())
    assert sorted(ts['t'].unique()) == list(range(-5, 4))                # -(PRE-1+LEAD) .. +POST
    assert ts.loc[ts.t == 0, 'X'].iloc[0] in set(df.X)
    w = dev.window('2018-04-30')
    assert (w[0], w[1]) == (pd.Timestamp('2018-02-01'), pd.Timestamp('2018-07-01'))


def test_provinces_missing_part_of_the_pre_window_are_dropped_from_the_time_series():
    df = _monthly()
    df = df[~((df.Pro_Name == 'B') & (df.date == '2018-03-01'))]
    _, ts = dev.event_frames(df, {'2018': {'report_date': '2018-04-30'}}, ['X'], 'Pro_Name')
    assert set(ts.province) == {'A'}


def test_run_columns_use_the_peak_and_state_columns_the_mean_over_all_months():
    df = _monthly()
    ref, _ = dev.event_frames(df, {'2018': {'report_date': '2018-04-30'}}, ['X', 'DUR_X'], 'Pro_Name')
    a = df[df.Pro_Name == 'A'].set_index('date')
    row = ref[ref.province == 'A'].iloc[0]
    assert row['X'] == pytest.approx(a.loc[['2018-02-01', '2018-03-01', '2018-04-01'], 'X'].mean())
    assert row['DUR_X'] == a.loc[['2018-02-01', '2018-03-01', '2018-04-01'], 'DUR_X'].max()
    assert 'n_active_months' not in ref.columns and 'crop_mask_fallback' not in ref.columns      # no growing-season mask


def test_attach_labels_drops_the_grey_zone():
    frame = pd.DataFrame({'province': ['A', 'B', 'C'], 'event': ['2018'] * 3, 'v': [1, 2, 3]})
    labels = pd.DataFrame({'province': ['A', 'B', 'C'], 'event': ['2018'] * 3, 'label': [1.0, np.nan, 0.0]})
    out = dev.attach_labels(frame, labels)
    assert list(out.province) == ['A', 'C'] and out.label.dtype == int


def test_event_table_anchors_the_report_date_at_the_report_month():
    dmg = pd.DataFrame({'episode': ['E19', 'E19'], 'year': [2019, 2019], 'start': [pd.Timestamp('2018-09-01')] * 2,
                        'end': [pd.Timestamp('2019-06-01')] * 2, 'province': ['A', 'B']})
    ev_end = dlabels.event_table(dmg, first_year=2003)
    ev_apr = dlabels.event_table(dmg, first_year=2003, report_month=4)
    assert ev_end.report_date.iloc[0] == pd.Timestamp('2019-06-01')
    assert ev_apr.report_date.iloc[0] == pd.Timestamp('2019-04-30')


# ── indicators ───────────────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def raw_table():
    rng = np.random.default_rng(1)
    d = pd.date_range('1991-01-01', '2024-12-01', freq='MS')
    n, mo = len(d), d.month.values
    seas = np.sin((mo - 3) / 12 * 2 * np.pi)
    frames = []
    for p in ('A', 'B'):
        frames.append(pd.DataFrame({
            'Pro_Name': p, 'date': d, 'EVI': 0.45 + 0.1 * seas + rng.normal(0, .03, n), 'NDVI': 0.65 + 0.1 * seas + rng.normal(0, .03, n),
            'SKT': 30 + 2 * seas + rng.normal(0, 1, n), 'Lai': 3 + 0.5 * seas + rng.normal(0, .1, n),
            'Fpar': 0.7 + 0.05 * seas + rng.normal(0, .02, n), 'temp_2m_max': 32 + 2 * seas + rng.normal(0, 1, n),
            'Rainfall_mm': rng.gamma(2, 100, n), 'RZSM': 0.3 + rng.normal(0, .02, n), 'NIR': 0.3 + rng.normal(0, .01, n), 'SWIR': 0.2 + rng.normal(0, .01, n),
            'RED': 0.05 + rng.normal(0, .005, n), 'BLUE': 0.03 + rng.normal(0, .005, n),
            'SRO_mm': rng.gamma(2, 5, n), 'SSRO_mm': rng.gamma(2, 3, n),
            'PET_ERA5_mm': 125 + rng.normal(0, 8, n),
            'ET_ERA5_mm': 70 + rng.normal(0, 5, n), 'VPD_kPa': 1 + rng.normal(0, .1, n),
            'crop_frac': 1.0, 'n_pixels': 10}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope='module')
def computed(raw_table):
    return ind.compute_indicators(raw_table, 'Pro_Name')


SUPPLEMENT_ONLY = ('TVDI', 'CWSI')      # need the Module00 Section 15 / 16 supplements


def test_compute_indicators_produces_every_registered_indicator(computed):
    expected = [c for c in factors.candidates() if not c.startswith(SUPPLEMENT_ONLY)]
    assert [c for c in expected if c not in computed.columns] == []
    assert 'NMDI' not in computed.columns and 'LSWI' in computed.columns
    assert 'SSRI' not in computed.columns and 'SRI' not in computed.columns          # the single-scale duplicates are gone


def test_supplements_add_nmdi_and_tvdi(raw_table):
    rng = np.random.default_rng(3)
    d = raw_table.assign(SWIR2=0.1 + rng.normal(0, .01, len(raw_table)), TVDI=rng.uniform(0, 1, len(raw_table)), CWSI=rng.uniform(0, 1, len(raw_table)))
    out = ind.compute_indicators(d, 'Pro_Name')
    assert [c for c in factors.candidates() if c not in out.columns] == []
    dd = d['SWIR'] - d['SWIR2']
    assert np.allclose(out['NMDI'], (d['NIR'] - dd) / (d['NIR'] + dd))
    assert np.allclose(out['LSWI'], (d['NIR'] - d['SWIR']) / (d['NIR'] + d['SWIR']), atol=1e-6)
    base = out[(out.date >= ind.BASELINE_EO[0]) & (out.date <= ind.BASELINE_EO[1])]
    assert 'NMDI_ANOM' not in out.columns                     # raw NMDI is a diagnostic, never a candidate (6 Dec 2026)
    assert abs(base['TVDI_ANOM'].mean()) < 0.1 and 0.7 < base['TVDI_ANOM'].std() < 1.3
    for _, g in base.groupby(['Pro_Name', base['date'].dt.month]):      # standardised per province and calendar month
        assert abs(g['TVDI_ANOM'].mean()) < 1e-6


def test_rzsm_supplement_replaces_module00_value():
    df = pd.DataFrame({'Pro_Name': ['A', 'A', 'B'], 'date': pd.to_datetime(['2020-01-01', '2020-02-01', '2020-01-01']),
                       'RZSM': [0.30, 0.31, 0.25]})
    sup = pd.DataFrame({'Pro_Name': ['A', 'B'], 'date': pd.to_datetime(['2020-01-01', '2020-01-01']), 'RZSM_0_100': [0.40, 0.35]})
    out = ind.use_rzsm_supplement(df, sup, 'Pro_Name')
    assert out['RZSM'].tolist()[0] == 0.40 and np.isnan(out['RZSM'].tolist()[1]) and out['RZSM'].tolist()[2] == 0.35
    assert out['RZSM_MODULE00'].tolist() == [0.30, 0.31, 0.25] and 'RZSM_0_100' not in out.columns


def test_rzsm_weights_are_the_published_thickness_weights():
    import sys
    from unittest import mock
    with mock.patch.dict(sys.modules, {'ee': mock.MagicMock()}):   # Earth Engine is not needed to read the weights
        sys.modules.pop('common.ee_aggregation', None)
        from common.ee_aggregation import RZSM_LAYER_WEIGHTS as w
    assert list(w.values()) == [0.07, 0.21, 0.72] and abs(sum(w.values()) - 1) < 1e-12
    assert 'volumetric_soil_water_layer_4' not in w


def test_merge_supplement_left_joins_on_province_month():
    df = pd.DataFrame({'Pro_Name': ['A', 'A', 'B'], 'date': pd.to_datetime(['2020-01-01', '2020-02-01', '2020-01-01'])})
    sup = pd.DataFrame({'Pro_Name': ['A', 'B'], 'date': pd.to_datetime(['2020-01-15', '2020-01-01']), 'TVDI': [0.2, 0.7]})
    out = ind.merge_supplement(df, sup, 'Pro_Name', ['TVDI'])
    assert len(out) == 3 and out['TVDI'].tolist()[0] == 0.2 and np.isnan(out['TVDI'].tolist()[1]) and out['TVDI'].tolist()[2] == 0.7
    with pytest.raises(KeyError):
        ind.merge_supplement(df, sup, 'Pro_Name', ['SWIR2'])


def test_indicator_values_are_standardised(computed):
    base = computed[(computed.date >= ind.BASELINE_EO[0]) & (computed.date <= ind.BASELINE_EO[1])]
    assert 0 <= base['VCI'].min() and base['VCI'].max() <= 100
    assert abs(base['SM_ZSCORE'].mean()) < 0.1
    assert abs(base['SPI_3'].mean()) < 0.2 and 0.7 < base['SPI_3'].std() < 1.3
    assert abs(base['TMAX_ANOM'].mean()) < 0.1 and 0.7 < base['TMAX_ANOM'].std() < 1.3
    for c in ('SKT_ANOM', 'EVI_ANOM', 'LAI_ANOM', 'FAPAR_ANOM', 'kNDVI_ANOM', 'LSWI_ANOM', 'BSI_ANOM'):
        assert abs(base[c].mean()) < 0.1 and 0.7 < base[c].std() < 1.3, c
    assert (computed['TCI'] + ind.dfeat.standardized_index(computed, 'SKT', 'pct', 'Pro_Name', ref_start=ind.BASELINE_EO[0],
                                                           ref_end=ind.BASELINE_EO[1])).dropna().round(6).eq(100).all()
    assert base['ETI'].between(0, 100).all()
    assert abs(base['ESI'].mean()) < 0.1 and 0.7 < base['ESI'].std() < 1.3          # standardized ET / PET anomaly


def test_candidate_columns_follow_registry_order_and_drop_sparse_columns(computed):
    d = computed.copy()
    d, bases = ind.add_runs(d, 'Pro_Name')
    d.loc[:, 'KNDVI_dummy'] = 1.0
    d['SMI'] = np.nan                                                             # no coverage at all
    events = {'2018': {'report_date': '2018-04-30'}}
    keep, dropped = ind.candidate_columns(d, events, lambda rd: dev.window(rd, 6, 3), bases)
    assert 'SMI' in dropped and 'SMI' not in keep
    order = [c for c in factors.candidates(run_bases=bases) if c in keep]
    assert keep == order and 'SEV_SPI_3' in keep


def test_run_metrics_attach_without_any_crop_calendar(computed):
    d, bases = ind.add_runs(computed.copy(), 'Pro_Name')
    assert set(bases) == set(ind.RUN_BASES) and all(f'DUR_{b}' in d and f'SEV_{b}' in d for b in bases)
    assert not any(c.startswith(('DURA_', 'SEVA_')) for c in d.columns) and 'crop_active' not in d.columns


def test_event_coverage_reports_events_with_missing_indicators():
    ref = pd.DataFrame({'event': ['2003'] * 3 + ['2005'] * 3, 'A': [1.0, 2, 3, 1, 2, 3],
                        'B': [np.nan, np.nan, np.nan, 1, 2, np.nan]})
    cov = dev.event_coverage(ref, ['A', 'B']).set_index('event')
    assert cov.loc['2003', 'missing_cols'] == 'B' and cov.loc['2003', 'complete_share'] == 0
    assert cov.loc['2005', 'missing_cols'] == '' and cov.loc['2005', 'complete_share'] == pytest.approx(2 / 3)


def _episode_frame():
    d = pd.date_range('2018-01-01', '2019-12-01', freq='MS')
    rows = []
    for p, shift in (('A', 0.0), ('B', 5.0)):
        x = np.r_[np.zeros(len(d))] + shift
        x = pd.Series(x, index=d)
        x['2018-06-01':'2018-08-01'] = shift - 3.0                      # the drought: three dry months (low SPI)
        e = pd.Series(1.0, index=d)
        e['2018-06-01':'2018-08-01'] = 4.0                              # EDDI: high = dry
        rows.append(pd.DataFrame({'Pro_Name': p, 'date': d, 'SPI_3': x.to_numpy(), 'EDDI_3': e.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def test_episode_mode_takes_the_driest_three_month_mean_over_the_episode_to_date():
    df = _episode_frame()
    ev = {'2018': {'report_date': '2018-12-31', 'start': '2018-04-01'}}
    ref, ts = dev.event_frames(df, ev, ['SPI_3', 'EDDI_3'], 'Pro_Name', mode='episode')
    a, b = ref.set_index('province').loc['A'], ref.set_index('province').loc['B']
    assert a['SPI_3'] == pytest.approx(-3.0) and b['SPI_3'] == pytest.approx(2.0)        # minimum for a low-is-dry index
    assert a['EDDI_3'] == pytest.approx(4.0)                                             # maximum for a high-is-dry index
    # the same event with the default 3-month window ending in December sees none of it
    ref_pre, _ = dev.event_frames(df, ev, ['SPI_3', 'EDDI_3'], 'Pro_Name')
    assert ref_pre.set_index('province').loc['A', 'SPI_3'] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        dev.event_frames(df, ev, ['SPI_3'], 'Pro_Name', mode='nope')


def test_cap_to_episode_end_anchors_short_episodes_at_their_own_end():
    dmg = pd.DataFrame({'episode': ['E3', 'E3', 'E7', 'E7'], 'year': [2003, 2003, 2019, 2019], 'province': list('ABAB'),
                        'start': [pd.Timestamp('2002-08-01')] * 2 + [pd.Timestamp('2019-02-01')] * 2,
                        'end': [pd.Timestamp('2003-03-31')] * 2 + [pd.Timestamp('2019-08-31')] * 2})
    ev = dlabels.event_table(dmg, first_year=2003, report_month=4, cap_to_episode_end=True).set_index('event')
    assert ev.loc['2003', 'report_date'] == pd.Timestamp('2003-03-31')          # ended before April
    assert ev.loc['2019', 'report_date'] == pd.Timestamp('2019-04-30')          # still running in April


def test_rice_corn_label_uses_annual_crop_area_only():
    dmg = pd.DataFrame({'episode': ['E'] * 2, 'year': [2010] * 2, 'province': ['A', 'B'], 'region': ['R', 'R'],
                        'start': [pd.Timestamp('2009-07-01')] * 2, 'end': [pd.Timestamp('2010-06-30')] * 2,
                        'TOTAL_NoF': [1, 1], 'TOTAL_AA_Tot': [5000.0, 5000.0], 'TOTAL_PL_Vol': [1, 1], 'TOTAL_PL_Val': [1, 1],
                        'RICE_AA_Tot': [4000.0, 10.0], 'CORN_AA_Tot': [500.0, 0.0]})      # B is hit mostly on perennials
    ev = dlabels.event_table(dmg, first_year=2003)
    crop = pd.Series({'A': 100000.0, 'B': 100000.0})
    allc = dlabels.build_labels(dmg, ev, ['A', 'B'], crop, **dlabels.label_variants()['cutoff_100ha_1pct']).set_index('province')
    ann = dlabels.build_labels(dmg, ev, ['A', 'B'], crop, **dict(dlabels.label_variants()['cutoff_100ha_1pct'],
                                                                 area_col='annual_area_ha')).set_index('province')
    assert allc.loc['B', 'label'] == 1.0 and ann.loc['B', 'label'] == 0.0                # B drops below the cut-off: normal
    rc = dlabels.build_labels(dmg, ev, ['A', 'B'], crop, **dlabels.label_variants()['rice_corn']).set_index('province')
    assert rc.loc['B', 'label'] == 1.0                                                   # 10 ha of rice: still recorded damage
    assert ann.loc['A', 'label'] == 1.0 and ann.loc['A', 'area_ha'] == 4500.0


def test_empty_months_finds_months_missing_from_every_province():
    from common import drought_features as dfe
    d = pd.date_range('2015-01-01', '2016-12-01', freq='MS')
    df = pd.concat([pd.DataFrame({'Pro_Name': p, 'date': d, 'RZSM': 0.3}) for p in 'AB'], ignore_index=True)
    df.loc[df.date.between('2016-01-01', '2016-03-01'), 'RZSM'] = np.nan               # a failed batch
    assert dfe.empty_months(df, ['RZSM']) == list(pd.date_range('2016-01-01', '2016-03-01', freq='MS'))
    df.loc[(df.Pro_Name == 'A') & (df.date == '2016-02-01'), 'RZSM'] = 0.3             # one province has it: not empty
    assert pd.Timestamp('2016-02-01') not in dfe.empty_months(df, ['RZSM'])
    late = df.copy(); late.loc[late.date >= '2016-07-01', 'RZSM'] = np.nan
    assert pd.Timestamp('2016-12-01') not in dfe.empty_months(late, ['RZSM'], ignore_last=6)   # recent lag is tolerated


def test_sources_follow_measured_currency_and_consistency():
    """Rainfall is IMERG, ET / PET / temperature are ERA5-Land, vegetation is MODIS; the MODIS Terra LST (drifting overpass
    time) and the lagging MOD16 ET / PET are out of the analysis."""
    assert {'Rainfall_mm', 'SKT', 'PET_ERA5_mm', 'ET_ERA5_mm', 'Lai', 'Fpar'} <= set(ind.REQUIRED_RAW)
    assert not {'LST', 'ET_mm', 'PET_mm', 'Rain_CHIRPS_mm', 'RainDays_CHIRPS', 'Rain_ERA5_mm', 'temp_2m'} & set(ind.REQUIRED_RAW)
    cands = factors.candidates(run_bases=ind.RUN_BASES)
    assert {'SKT_ANOM', 'TCI', 'VHI', 'TMAX_ANOM', 'VPD_ANOM'} <= set(cands)
    assert 'LST_ANOM' not in cands and 'TVDI' in cands          # TVDI from the Section 15 supplement (5 Dec 2026)
    assert {f'{n}_{k}' for n in factors.VEG_BASES for k in ('ANOM',) + factors.VEG_SCALES} <= set(cands)   # 1, 3, 6 months
    assert not {f'{n}_STATIC' for n in factors.VEG_BASES} & set(cands)               # fixed levels: diagnostic only
    assert not set(factors.VEG_BASES) & set(cands) and not {'NDWI_norm', 'MSI_norm', 'MSI'} & set(cands)   # no raw event-window value
    assert sum(c.startswith('ESI') for c in cands) == 1 and not any(c.endswith(('_ERA5', '_CHIRPS')) for c in cands)
    assert 'SKT_ANOM' in ind.RUN_BASES and set(ind.SATELLITE_COLS) <= set(ind.REQUIRED_RAW)
    assert factors.factor_of('BSI_ANOM') == factors.factor_of('LAI_ANOM') == factors.factor_of('VHI') == 'Vegetation'


def test_indicators_are_computed_without_the_mod16_and_chirps_columns(raw_table):
    slim = raw_table[[c for c in ind.REQUIRED_RAW + ind.REQUIRED_META + ['Pro_Name', 'date']]]
    out = ind.compute_indicators(slim, 'Pro_Name')
    assert {c for c in factors.candidates() if not c.startswith(SUPPLEMENT_ONLY)} <= set(out.columns)
    assert set(out.attrs['gap_fill_share']) == set(ind.SATELLITE_COLS)


def test_cloud_gaps_in_modis_series_are_bridged_before_standardisation(raw_table):
    d = raw_table.copy()
    k = d[(d.Pro_Name == 'A') & (d.date.dt.year == 2010) & d.date.dt.month.isin([5, 6])].index
    d.loc[k, 'EVI'] = np.nan
    filled = ind.compute_indicators(d, 'Pro_Name')
    raw_only = ind.compute_indicators(d, 'Pro_Name', gap_fill_months=0)
    sel = (filled.Pro_Name == 'A') & (filled.date.dt.year == 2010) & filled.date.dt.month.isin([5, 6])
    assert filled.loc[sel, 'EVI_ANOM'].notna().all() and raw_only.loc[sel, 'EVI_ANOM'].isna().all()


# ── is the static province level still valid? ────────────────────────────────────────────────────────────────
def _static_panel(years=range(2001, 2026), n_prov=40, seed=0, shifted=()):
    rng = np.random.default_rng(seed)
    level = rng.normal(0, 1, n_prov)
    rows = []
    for y in years:
        for m in range(1, 13):
            for k in range(n_prov):
                v = level[k] + rng.normal(0, 0.15) + (2.0 if (k in shifted and y >= 2021) else 0.0)
                rows.append({'Pro_Name': f'P{k:02d}', 'date': pd.Timestamp(y, m, 1), 'BSI': v, 'NDWI': -v + rng.normal(0, .15)})
    return pd.DataFrame(rows)


def test_a_stable_province_level_has_a_high_split_half_correlation():
    st = ind.static_stability(_static_panel(), 'Pro_Name', bases=('BSI', 'NDWI')).set_index('index')
    assert (st['pearson'] > 0.95).all() and (st['share_changed'] < 0.1).all() and abs(st.loc['BSI', 'mean_shift']) < 0.1


def test_provinces_that_moved_after_the_baseline_are_flagged_and_stable_ones_are_not():
    tab, flagged = ind.static_shift(_static_panel(shifted=(3, 17)), 'Pro_Name', bases=('BSI',))
    assert {'P03', 'P17'} <= set(flagged['province']) and len(flagged) <= 4              # a chance flag is possible
    strict = ind.static_shift(_static_panel(shifted=(3, 17)), 'Pro_Name', bases=('BSI',), z_limit=5)[1]
    assert set(strict['province']) == {'P03', 'P17'} and (strict['z'] > 5).all()
    assert tab['years'].iloc[0] == '2021-2025' and len(tab) == 40
    none, empty = ind.static_shift(_static_panel(years=range(2001, 2021)), 'Pro_Name', bases=('BSI',))
    assert none.empty and empty.empty                       # no complete recent year: nothing to compare


def test_published_only_candidate_pool():
    """Space, 5 Dec 2026: no candidate without a published source (SSRI, ETI), SM_ANOM replaced by SSI (SM_ZSCORE),
    LST_TA_ANOM removed; they are still computed as diagnostics."""
    for thermal in ('era5', 'modis'):
        cands = factors.candidates(run_bases=('SPI_3',), thermal=thermal)
        assert not any(c.startswith('SSRI') for c in cands)
        assert not {'ETI', 'SM_ANOM', 'LST_TA_ANOM'} & set(cands)
        assert {'SRI_3', 'SMI', 'SM_ZSCORE', 'ESI', 'EDDI_6', 'TCI'} <= set(cands)
    assert factors.factor_of('SSRI_3') == 'Hydrological' and factors.factor_of('ETI') == 'Evaporative'   # still classified


def test_rzsm_supplement_without_values_is_refused():
    """An export with an empty RZSM_0_100 column (Reducer.first() on a single band before 7 Dec 2026) must not silently
    blank root-zone soil moisture and drop SMI / SM_ZSCORE from the candidates."""
    df = pd.DataFrame({'Pro_Name': ['A', 'B'], 'date': pd.to_datetime(['2020-01-01', '2020-01-01']), 'RZSM': [0.30, 0.25]})
    sup = pd.DataFrame({'Pro_Name': ['A', 'B'], 'date': pd.to_datetime(['2020-01-01', '2020-01-01']), 'RZSM_0_100': [np.nan, np.nan]})
    with pytest.raises(ValueError, match='Section 17'):
        ind.use_rzsm_supplement(df, sup, 'Pro_Name')


# ── 9 Dec 2026 pool expansion: VSDI, VSMI, CWSI_ANOM (candidates) and SVTR (benchmark only) ─────────────────
def test_expansion_indices_factors_directions_and_bounds():
    from common import factors as F, drought_features as D, validation as V
    assert F.factor_of('VSDI') == 'Soil Moisture'
    assert F.factor_of('VSMI') == 'Vegetation'
    assert F.factor_of('CWSI_ANOM') == 'Evaporative'
    cands = F.candidates()
    assert set(F.EXPANSION_2026_12_09) <= set(cands)
    assert 'SVTR' not in cands and 'SVTR' in V.BENCHMARK_INDICES
    assert D.dry_sign('CWSI_ANOM') == -1.0                       # high = more water stress
    for n in ('VSDI', 'VSMI', 'SVTR'):
        assert D.dry_sign(n) == 1.0                              # low = dry
    assert D.index_bounds('VSDI') == (0.0, 1.0)
    assert D.index_bounds('VSMI') == (0.0, 100.0)
    assert D.index_bounds('CWSI_ANOM') == (-3.0, 3.0) and D.index_bounds('SVTR') == (-3.0, 3.0)


def test_expansion_indices_are_computed_from_existing_columns():
    import numpy as np
    import pandas as pd
    from common import indicators as I
    rng = np.random.default_rng(0)
    dates = pd.date_range('2001-01-01', '2021-12-01', freq='MS')
    df = pd.DataFrame([(p, d) for p in ('A', 'B') for d in dates], columns=['prov', 'date'])
    n = len(df)
    df = df.assign(SWIR=rng.uniform(.1, .3, n), BLUE=rng.uniform(.02, .06, n), RED=rng.uniform(.03, .1, n),
                   VCI=rng.uniform(0, 100, n), SMI=rng.uniform(0, 100, n), CWSI=rng.uniform(0, 1, n),
                   NDVI=rng.uniform(.2, .8, n), LST_DAY=rng.uniform(25, 40, n))
    out = I.expansion_indices(df.copy(), 'prov')
    assert np.allclose(out['VSDI'], 1 - ((df.SWIR - df.BLUE) + (df.RED - df.BLUE)))
    assert np.allclose(out['VSMI'], 0.5 * df.VCI + 0.5 * df.SMI)
    for c in ('CWSI_ANOM', 'SVTR'):                              # z per province and calendar month
        base = out[out.date <= I.BASELINE_LST[1]] if c == 'SVTR' else out[out.date <= I.BASELINE_EO[1]]
        g = base.groupby(['prov', base.date.dt.month])[c]
        assert np.allclose(g.mean(), 0, atol=1e-6)
    # inputs missing -> index skipped, nothing fails
    bare = I.expansion_indices(df[['prov', 'date', 'VCI']].copy(), 'prov')
    assert not {'VSDI', 'VSMI', 'CWSI_ANOM', 'SVTR'} & set(bare.columns)


def test_pre_expansion_ablation_row():
    from common import ablation as A, validation as V
    names = {v.name: v for v in A.default_variants(V.PipelineConfig(), n_mc=1)}
    assert set(names['pre_expansion_pool'].overrides['exclude_candidates']) == {'VSDI', 'VSMI', 'CWSI_ANOM'}
