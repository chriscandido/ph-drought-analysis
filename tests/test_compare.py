import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

from common import compare as C
from common import drought_features as dfeat
from common import factors
from common import plotstyle as ps
from common import validation as V
from tests.test_validation import EVENTS, cfg, make_data


# ── raw indices are candidates of the same selection ─────────────────────────────────────────────────────────
def test_anomalies_are_candidates_and_fixed_levels_and_raw_event_values_are_not():
    cands = factors.candidates()
    assert factors.STATIC_CANDIDATES is False
    for n in factors.VEG_BASES:
        assert f'{n}_ANOM' in cands and n not in cands                                     # no raw event-window value
        assert f'{n}_STATIC' not in cands                                                  # drifted since 2021 (MODIS Terra)
        assert factors.factor_of(f'{n}_STATIC') == factors.factor_of(f'{n}_ANOM') == 'Vegetation'
        lo, hi = dfeat.index_bounds(f'{n}_STATIC')
        assert lo < hi
    assert 'MSI' not in factors.VEG_BASES and not any(c.startswith('MSI') for c in cands)    # LSWI is a monotone transform of it
    assert dfeat.has_learned_direction('kNDVI_STATIC') and not dfeat.has_learned_direction('kNDVI_ANOM')
    assert not dfeat.has_learned_direction('TMAX_ANOM')


def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(float)
    return pd.DataFrame({'label': y, 'event': rng.choice(EVENTS, n),
                         'EVI_STATIC': 0.5 - 0.15 * y + rng.normal(0, 0.05, n),        # high = healthy
                         'BSI_STATIC': -0.1 + 0.15 * y + rng.normal(0, 0.05, n),       # high = drought
                         'SPI_3': rng.normal(0, 1, n)})                         # anomaly: a-priori direction


def test_learned_direction_applies_to_raw_indices_only_and_uses_the_training_labels():
    f = _frame()
    s = V._learned_signs(f, ['EVI_STATIC', 'BSI_STATIC', 'SPI_3'])
    assert s.tolist() == [1.0, -1.0, 1.0]                                       # high EVI = healthy, high BSI = stressed, SPI fixed
    flipped = f.assign(label=1 - f['label'])
    assert V._learned_signs(flipped, ['EVI_STATIC', 'BSI_STATIC', 'SPI_3']).tolist() == [-1.0, 1.0, 1.0]   # follows the labels; SPI does not


def test_wlc_gives_both_raw_indices_a_positive_weight_whatever_their_direction():
    f = _frame()
    score = V._fit_gam_scorer(f, ['EVI_STATIC', 'BSI_STATIC'], V.PipelineConfig(index_kind='wlc'), strict=True)
    w = score.info['weights']
    assert w['EVI_STATIC'] > 0.1 and w['BSI_STATIC'] > 0.1 and abs(sum(w.values()) - 1) < 1e-6
    s = score(f)
    assert V._auroc(f['label'].astype(int).to_numpy(), s.to_numpy()) > 0.9      # without a learned direction one of them would cancel


def test_equal_weight_baseline_learns_the_raw_direction_too():
    f = _frame()
    sc = V._equal_weight_scorer(['EVI_STATIC', 'BSI_STATIC'])(f)(f)
    assert V._auroc(f['label'].astype(int).to_numpy(), sc.to_numpy()) > 0.9


def test_wlc_C_is_chosen_on_the_training_events_only():
    f = _frame(600)
    grid = (0.01, 0.1, 1.0, 10.0)
    score = V._fit_gam_scorer(f, ['EVI_STATIC', 'BSI_STATIC', 'SPI_3'], V.PipelineConfig(index_kind='wlc', wlc_C_grid=grid), strict=True)
    assert score.info['C'] in grid


# ── GAM versus WLC ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def scheme():
    ref, ts, cols = make_data(n_prov=60)
    folds = V.loeo_folds(EVENTS)
    res = V.run_scheme(ref, ts, cols, folds, cfg(), verbose=False)
    return ref, folds, res


SMALL = {'GAM': dict(index_kind='gam', gam_lam_grid=(0.6, 3.0)), 'WLC': dict(index_kind='wlc', wlc_C_grid=(0.1, 1.0))}


@pytest.fixture(scope='module')
def comparison(scheme):
    ref, folds, res = scheme
    return C.compare_kinds(ref, {C.PRIMARY_SCHEME: {'folds': folds, 'result': res}}, cfg(), kinds=SMALL, fixed={}, n_boot=60)


def test_comparison_tables_cover_both_indices_and_every_metric(comparison):
    p = comparison['pooled']
    assert set(p['model']) == {'GAM', 'WLC'} and p['macro_event_auroc'].between(0, 1).all()
    assert set(comparison['difference']['metric']) == {'auroc', 'balanced_accuracy', 'mcc', 'macro_event_auroc'}
    assert set(comparison['per_event']['model']) == {'GAM', 'WLC'}
    w = comparison['wins'].iloc[0]
    assert w['GAM_better'] + w['WLC_better'] <= w['events'] == len(EVENTS)
    assert comparison['weights'].notna().any().any() and (comparison['weights'].fillna(0).sum(axis=1).round(3) == 1).all()


def test_decision_follows_macro_event_auroc_and_ties_go_to_wlc(comparison):
    dec = comparison['decision']
    macro = comparison['pooled'].set_index('model')['macro_event_auroc']
    assert dec['adopted'] == ('GAM' if macro['GAM'] - macro['WLC'] > C.TIE else 'WLC')
    assert 'Both equations are reported' in dec['statement'] and dec['adopted'] in dec['statement']
    tie = {k: (v.assign(macro_event_auroc=0.7) if k == 'pooled' else v) for k, v in comparison.items() if k != 'decision'}
    assert C.decide(tie)['adopted'] == 'WLC'


def test_switch_index_kind_reuses_the_selection_and_keeps_the_baselines(scheme):
    from dataclasses import replace
    ref, folds, res = scheme
    new = V.switch_index_kind(res, ref, folds, replace(cfg(), index_kind='wlc'))
    assert set(new['preds']['model']) == set(res['preds']['model'])
    assert [f['selected'] for f in new['folds']] == [f['selected'] for f in res['folds']]
    old_base = res['preds'][res['preds']['model'] == 'equal_weight']['score'].to_numpy()
    assert np.allclose(new['preds'][new['preds']['model'] == 'equal_weight']['score'].to_numpy(), old_base, equal_nan=True)
    assert all(p.scorer.kind == 'wlc' for p in new['pipelines'].values())


# ── raw versus anomaly diagnostics ───────────────────────────────────────────────────────────────────────────
def test_static_signal_diagnostics_separate_a_province_label_from_a_drought_signal():
    rng = np.random.default_rng(0)
    provs = [f'P{i:02d}' for i in range(60)]
    level = rng.normal(0, 1, 60)
    rows = []
    for e in EVENTS:
        latent = rng.normal(0, 1, 60)
        y = (rng.uniform(size=60) < 1 / (1 + np.exp(-(1.5 * latent + 1.0 * level)))).astype(float)
        for j, p in enumerate(provs):
            rows.append({'province': p, 'event': e, 'label': y[j], 'kNDVI_STATIC': level[j],
                         'kNDVI_ANOM': latent[j] + rng.normal(0, 0.5), 'TMAX_ANOM': latent[j] + rng.normal(0, 0.5)})
    ref = pd.DataFrame(rows)
    d = C.static_signal_diagnostics(ref, ['kNDVI_STATIC', 'kNDVI_ANOM', 'TMAX_ANOM']).set_index('index')
    assert d.loc['kNDVI_STATIC', 'between_province_share'] > 0.999 > 0.2 > d.loc['kNDVI_ANOM', 'between_province_share']
    assert np.isnan(d.loc['kNDVI_STATIC', 'auroc_demeaned']) and d.loc['kNDVI_ANOM', 'auroc_demeaned'] > 0.65
    assert d.loc['kNDVI_STATIC', 'kind'] == 'static' and d.loc['kNDVI_ANOM', 'kind'] == 'anomaly'
    pair = C.static_vs_anomaly(d.reset_index())
    assert pair['index'].tolist() == ['kNDVI']


def test_a_raw_seasonal_value_would_fake_skill_that_the_split_removes():
    """Events differ in the season of their window and in prevalence; a seasonal index then separates the events, not the
    droughts.  Pooled AUROC sees it, macro-event AUROC (and the anomaly) does not."""
    rng = np.random.default_rng(1)
    rows = []
    for k, e in enumerate(EVENTS):
        late = k >= 3                                         # later events: later window, high prevalence
        y = (rng.uniform(size=80) < (0.7 if late else 0.2)).astype(float)
        anom = rng.normal(0, 1, 80)                           # no drought signal at all
        for j in range(80):
            rows.append({'province': f'P{j:02d}', 'event': e, 'label': y[j], 'raw': (1.0 if late else 0.0) + anom[j] * 0.1,
                         'raw_ANOM': anom[j]})
    d = C.static_signal_diagnostics(pd.DataFrame(rows), ['raw', 'raw_ANOM']).set_index('index')
    assert d.loc['raw', 'auroc_pooled'] > 0.68 and d.loc['raw', 'auroc_macro_event'] < 0.56
    assert d.loc['raw_ANOM', 'auroc_pooled'] < 0.56


def test_headline_table_reports_macro_event_auroc_with_a_ci(scheme):
    ref, folds, res = scheme
    h = C.headline_table({'leave-one-event-out': res}, n_boot=40)
    r = h.iloc[0]
    assert r['macro_lo'] <= r['macro_event_auroc'] <= r['macro_hi'] and 0 < r['pooled_auroc'] < 1
    assert {'macro_event_auroc_2010_on', 'pooled_auroc_2010_on', 'pooled_2010_on_lo', 'pooled_2010_on_hi', 'n_2010_on'} <= set(h.columns)


def test_signed_wlc_keeps_a_negative_weight_where_the_clipped_wlc_drops_it():
    rng = np.random.default_rng(2)
    n = 600
    y = rng.integers(0, 2, n).astype(float)
    base = rng.normal(0, 1, n)
    z = base + 1.5 * y                                         # a stress indicator
    suppressor = base + rng.normal(0, 0.15, n)                 # shares the nuisance of z: needs a negative weight
    f = pd.DataFrame({'label': y, 'event': rng.choice(EVENTS, n), 'TMAX_ANOM': z / 3, 'VPD_ANOM': suppressor / 3})
    clipped = V._fit_gam_scorer(f, ['TMAX_ANOM', 'VPD_ANOM'], V.PipelineConfig(index_kind='wlc'), strict=True).info
    signed = V._fit_gam_scorer(f, ['TMAX_ANOM', 'VPD_ANOM'], V.PipelineConfig(index_kind='wlc', wlc_signed=True), strict=True).info
    assert clipped['weights']['VPD_ANOM'] == 0.0 and signed['weights']['VPD_ANOM'] < 0
    assert abs(sum(abs(v) for v in signed['weights'].values()) - 1) < 1e-6


def test_figures_render(comparison):
    ps.apply()
    fig = C.plot_comparison(comparison, ps)
    assert len(fig.axes) >= 4
    rng = np.random.default_rng(1)
    diag = pd.DataFrame([{'index': c, 'factor': 'Vegetation', 'kind': k, 'timescale': t, 'family': 'kNDVI',
                          'between_province_share': rng.uniform(), 'auroc_pooled': .6, 'auroc_macro_event': .55,
                          'auroc_demeaned': .52} for c, k, t in (('kNDVI_ANOM', 'anomaly', 1), ('kNDVI_6', 'accumulated', 6))])
    assert len(C.plot_vegetation_signal(diag, ps).axes) == 3


def test_the_tables_the_notebook_prints_can_be_built(comparison):
    t = C.summary_table(comparison)
    assert {'scheme', 'model', 'macro_event_auroc', 'auroc', 'mcc'} <= set(t.columns)
    pe = comparison['per_event']
    wide = pe[pe['scheme'] == comparison['primary_scheme']].pivot(index='event', columns='model', values='auroc')
    assert list(wide.columns) == ['GAM', 'WLC'] and len(wide) == len(EVENTS)
    assert C.replace_cfg(cfg(), 'WLC').index_kind == 'wlc' and C.replace_cfg(cfg(), 'GAM').gam_lam_grid is not None


# ── SPI-style vegetation accumulations (3 and 6 months) ─────────────────────────────────────────────────────
from common import indicators as ind


def _panel(n_prov=6, start='2000-01-01', end='2012-12-01', seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq='MS')
    rows = []
    for k in range(n_prov):
        level = rng.normal(0, 1)
        for d in dates:
            rows.append({'Pro_Name': f'P{k:02d}', 'date': d,
                         'BSI': level + 0.5 * np.sin(d.month / 12 * 2 * np.pi) + 0.2 * rng.normal()})
    return pd.DataFrame(rows).sort_values(['Pro_Name', 'date']).reset_index(drop=True)


def _acc(df, **kw):
    return ind.add_accumulated_anomalies(df.copy(), 'Pro_Name', bases=('BSI',), baseline=('2001-01-01', '2010-12-31'), **kw)


def test_vegetation_accumulations_are_spi_style_standardised_k_month_means():
    df = _panel()
    d = _acc(df)
    assert {'BSI_3', 'BSI_6'} <= set(d.columns)
    p = d[d['Pro_Name'] == 'P02'].set_index('date')
    first3, first6 = p['BSI_3'].first_valid_index(), p['BSI_6'].first_valid_index()
    assert first3 == pd.Timestamp('2000-03-01') and first6 == pd.Timestamp('2000-06-01')      # all k months required, like SPI-k
    # by hand: 3-month mean, then z per calendar month against the 2001-2010 baseline
    m3 = p['BSI'].rolling(3).mean()
    t = pd.Timestamp('2011-07-01')
    ref = m3[(m3.index.month == 7) & (m3.index >= '2001-01-01') & (m3.index <= '2010-12-31')]
    assert np.isclose(p.loc[t, 'BSI_3'], (m3[t] - ref.mean()) / ref.std(ddof=1))
    base = d[(d['date'] >= '2001-01-01') & (d['date'] <= '2010-12-31')]
    assert base.groupby(['Pro_Name', base['date'].dt.month])['BSI_6'].mean().abs().max() < 1e-9   # centred per calendar month


def test_only_past_months_enter_an_accumulation():
    df = _panel()
    t0 = pd.Timestamp('2011-04-01')                      # after the baseline, which the later months would otherwise shift
    spiked = df.assign(BSI=df['BSI'] + np.where((df['date'] > t0) & (df['Pro_Name'] == 'P03'), 50.0, 0.0))
    a, b = _acc(df), _acc(spiked)
    at = lambda d: d[(d['date'] == t0) & (d['Pro_Name'] == 'P03')][['BSI_3', 'BSI_6']].to_numpy()
    assert np.allclose(at(a), at(b))


def test_vegetation_accumulations_are_candidates_with_z_bounds_and_the_right_dry_direction():
    from common import ablation as A
    cands = factors.candidates()
    assert factors.VEG_SCALES == (3, 6)
    for k in factors.VEG_SCALES:
        for n in factors.VEG_BASES:
            c = f'{n}_{k}'
            assert c in cands and factors.factor_of(c) == 'Vegetation' and dfeat.has_learned_direction(c) == (n == 'NMDI')   # NMDI: direction learned
            assert dfeat.index_bounds(c) == (-3.0, 3.0)
            assert dfeat.dry_sign(c) == (-1.0 if n == 'BSI' else 1.0)                   # more bare soil = drier
    assert not any('_LEVEL' in c for c in cands) and not any(c.endswith('_1') and dfeat.veg_accumulation_base(c) for c in cands)
    names = {v.name: v for v in A.default_variants(V.PipelineConfig(), n_mc=1)}
    for v in ('vegetation_accumulations_excluded', 'vegetation_3month_excluded', 'vegetation_6month_excluded',
              'vegetation_anomalies_excluded', 'BSI_excluded'):
        assert v in names, v
    assert 'province_levels_excluded' not in names
    assert set(names['vegetation_accumulations_excluded'].overrides['factor_overrides']) == {
        f'{n}_{k}' for k in factors.VEG_SCALES for n in factors.VEG_BASES}


def test_vegetation_timescale_table_and_figure():
    rows = [{'index': c, 'factor': 'Vegetation', 'kind': k, 'timescale': t, 'family': 'kNDVI', 'between_province_share': .3,
             'auroc_pooled': .6, 'auroc_macro_event': .58, 'auroc_demeaned': .55}
            for c, k, t in (('kNDVI_ANOM', 'anomaly', 1), ('kNDVI_3', 'accumulated', 3), ('kNDVI_6', 'accumulated', 6))]
    tab = C.vegetation_timescales(pd.DataFrame(rows))
    assert tab['timescale'].tolist() == [1, 3, 6] and set(tab['base']) == {'kNDVI'}
    assert len(C.plot_vegetation_signal(pd.DataFrame(rows), ps).axes) == 3


# ── fix round of 2 Dec: per-event coverage, calibrated WLC, 2010-onward co-primary ─────────────────────────────
def test_candidate_coverage_is_checked_per_event_not_pooled():
    from common import indicators as ind
    dates = pd.date_range('2002-01-01', '2006-12-01', freq='MS')
    df = pd.DataFrame({'date': dates, 'SPI_3': 0.0, 'LAI_6': np.where(dates < '2004-01-01', np.nan, 0.1)})
    events = {'2003': {'report_date': pd.Timestamp('2003-04-01')}, '2005': {'report_date': pd.Timestamp('2005-04-01')},
              '2006': {'report_date': pd.Timestamp('2006-04-01')}}
    win = lambda rd: (rd - pd.DateOffset(months=3), rd)
    keep, dropped = ind.candidate_columns(df, events, win)
    assert 'SPI_3' in keep and 'LAI_6' not in keep and dropped['LAI_6'] == 0.0   # pooled coverage would be 67 %


def test_wlc_is_platt_calibrated_and_keeps_its_ranking():
    f = _frame()
    cols = ['EVI_STATIC', 'BSI_STATIC']
    cal = V._fit_gam_scorer(f, cols, V.PipelineConfig(index_kind='wlc'), strict=True)
    raw = V._fit_gam_scorer(f, cols, V.PipelineConfig(index_kind='wlc', calibrate=False), strict=True)
    assert cal.info['calibration'] == 'platt' and cal.info['platt_b'] > 0
    pc, pr = cal(f), raw(f)
    assert np.corrcoef(pc.rank(), pr.rank())[0, 1] > 0.999                         # monotone: AUROC unchanged
    assert abs(pc.mean() - f['label'].mean()) < 0.03                               # a probability: mean = prevalence
    assert 'Platt' in V.wlc_spec(V.PipelineConfig(index_kind='wlc'))['output']
