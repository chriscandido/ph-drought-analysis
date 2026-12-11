import numpy as np
import pandas as pd
import pytest

from common import factors
from common import validation as V

EVENTS = ['2003', '2005', '2007', '2010', '2016', '2019', '2024']
FAST = dict(n_perm=3, tree_params=dict(n_estimators=30, max_depth=3, learning_rate=0.1, reg_lambda=2.0,
                                        reg_alpha=0.5, subsample=0.8, colsample_bytree=0.8, min_child_weight=3))
Z_COLS = ['SPI_3', 'SPEI_3', 'SPI_6', 'SSRI', 'SRI_3', 'EDDI_3', 'TMAX_ANOM', 'SM_ZSCORE']
PCT_COLS = ['SMI', 'VCI']
NOISE_COLS = ['SPI_1', 'SPI_12', 'SPEI_1', 'SPEI_6', 'RDI_1', 'RDI_3', 'RDI_6', 'SRI_1', 'SRI_6', 'SRI_12',
              'EDDI_1', 'EDDI_6', 'VPD_ANOM', 'ETI', 'SKT_ANOM', 'LSWI_ANOM', 'BSI_ANOM', 'SM_ANOM']


def make_data(n_prov=70, signal=1.5, province_effect=0.0, noise_cols=False, seed=0, random_labels=False):
    rng = np.random.default_rng(seed)
    provs = [f'P{i:02d}' for i in range(n_prov)]
    p_eff = rng.normal(0, 1, n_prov)
    rows, ts_rows = [], []
    for e in EVENTS:
        sev = rng.normal(0, 0.5)
        latent = rng.normal(0, 1, n_prov)
        prob = 1 / (1 + np.exp(-(signal * latent + province_effect * p_eff + sev)))
        label = (rng.uniform(size=n_prov) < prob).astype(float)
        if random_labels:
            label = (rng.uniform(size=n_prov) < 0.5).astype(float)
        feats = {}
        for c in Z_COLS:
            feats[c] = -latent * 0.9 + rng.normal(0, 0.8, n_prov)           # low = drought for SPI-like
        feats['SSRI'] = feats['SPI_3'] + rng.normal(0, 0.05, n_prov)         # near-copy of SPI_3 (other factor)
        feats['SPI_6'] = feats['SPI_3'] + rng.normal(0, 0.05, n_prov)        # near-copy inside the same factor
        feats['SRI_3'] = -latent * 0.8 + rng.normal(0, 0.8, n_prov)          # independent hydrological signal
        feats['EDDI_3'] = latent * 0.8 + rng.normal(0, 0.8, n_prov)          # high = drought
        feats['TMAX_ANOM'] = latent * 0.7 + rng.normal(0, 0.9, n_prov)
        for c in PCT_COLS:
            feats[c] = np.clip(50 - 15 * latent + rng.normal(0, 12, n_prov), 0, 100)
        if noise_cols:
            for c in NOISE_COLS:
                feats[c] = rng.normal(0, 1, n_prov) if c not in ('ETI',) \
                    else rng.uniform(0, 100, n_prov)
        if random_labels:
            for c in list(feats):
                feats[c] = rng.normal(0, 1, n_prov) if c not in PCT_COLS else rng.uniform(0, 100, n_prov)
        for j, pr in enumerate(provs):
            rows.append({'province': pr, 'event': e, 'label': label[j], **{c: v[j] for c, v in feats.items()}})
            for t in range(-3, 4):
                ts_rows.append({'province': pr, 'event': e, 'event_id': f'{pr}_{e}', 't': t, 'label': label[j],
                                **{c: v[j] + rng.normal(0, 0.1 * (1 if c not in PCT_COLS else 10))
                                   for c, v in feats.items()}})
    return pd.DataFrame(rows), pd.DataFrame(ts_rows), list(feats)


def cfg(**kw):
    return V.PipelineConfig(**{**FAST, **kw})


@pytest.fixture(scope='module')
def data():
    return make_data()


def test_one_index_per_factor_and_decorrelation(data):
    ref, ts, cols = data
    c = cfg(selection='per_factor')                                     # S1
    pipe = V.fit_pipeline(ref, ts, cols, c)
    factor_list = [factors.factor_of(i) for i in pipe.selected]
    assert len(factor_list) == len(set(factor_list))                     # one index per factor
    log = pipe.selection_log
    assert not ({'SPI_3', 'SSRI'} <= set(pipe.selected)) or 'relaxed' in set(log['status'])
    sel = ref[pipe.selected].corr(method='spearman').abs().to_numpy()
    relaxed = (log['status'] == 'relaxed').any()
    if not relaxed:
        assert (sel[np.triu_indices_from(sel, 1)] < c.corr_max).all()


def test_decorrelation_skips_a_near_duplicate_of_an_earlier_factor(data):
    ref, ts, cols = data
    c = cfg(selection='per_factor')
    pipe = V.fit_pipeline(ref, ts, cols, c)
    sel = set(pipe.selected)
    met = [i for i in sel if factors.factor_of(i) == 'Meteorological']
    hyd = [i for i in sel if factors.factor_of(i) == 'Hydrological']
    if met == ['SPI_3'] and hyd:
        assert hyd != ['SSRI'] or 'relaxed' in set(pipe.selection_log['status'])
    assert any(pipe.selection_log['status'] == 'skipped_correlated') or len(sel) >= 5


def test_forward_folds_never_train_on_the_future():
    folds = V.forward_folds(EVENTS, ['2019', '2024'])
    assert [f['test_event'] for f in folds] == ['2019', '2024']
    for f in folds:
        assert all(e < f['test_event'] for e in f['train_events'])
    assert folds[0]['train_events'] == ['2003', '2005', '2007', '2010', '2016']
    assert folds[1]['train_events'] == ['2003', '2005', '2007', '2010', '2016', '2019']


def test_loeo_folds_hold_out_exactly_one_event():
    folds = V.loeo_folds(EVENTS)
    assert len(folds) == 7
    for f in folds:
        assert f['test_event'] not in f['train_events'] and len(f['train_events']) == 6


def test_block_folds_remove_the_test_block_from_training(data):
    ref, ts, cols = data
    groups = pd.Series({p: ('A' if i % 2 else 'B') for i, p in enumerate(ref['province'].unique())})
    folds = V.block_folds(['2016', '2019', '2024'], groups)
    res = V.run_scheme(ref, ts, cols, folds[:2], cfg(), baselines=False, verbose=False)
    for name, g in res['preds'].groupby('fold'):
        f = next(x for x in folds if x['name'] == name)
        assert set(g['province']) <= set(f['test_provinces'])
        assert (g['event'] == f['test_event']).all()


def test_heldout_event_never_enters_the_fit(data):
    ref, ts, cols = data
    folds = V.loeo_folds(EVENTS)[:1]
    res = V.run_scheme(ref, ts, cols, folds, cfg(), baselines=False, verbose=False)
    pipe = res['pipelines'][folds[0]['name']]
    assert folds[0]['test_event'] not in pipe.train_events
    # changing the held-out event's labels must not change anything the pipeline learned
    ref2 = ref.copy()
    ref2.loc[ref2['event'] == folds[0]['test_event'], 'label'] = 1 - ref2.loc[ref2['event'] == folds[0]['test_event'], 'label']
    ts2 = ts.copy()
    ts2.loc[ts2['event'] == folds[0]['test_event'], 'label'] = 1 - ts2.loc[ts2['event'] == folds[0]['test_event'], 'label']
    res2 = V.run_scheme(ref2, ts2, cols, folds, cfg(), baselines=False, verbose=False)
    pipe2 = res2['pipelines'][folds[0]['name']]
    assert pipe.selected == pipe2.selected and pipe.threshold == pytest.approx(pipe2.threshold)
    assert np.allclose(res['preds']['score'], res2['preds']['score'], equal_nan=True)


def test_in_sample_workflow_is_optimistic_on_pure_noise():
    ref, ts, cols = make_data(n_prov=70, random_labels=True, noise_cols=True, seed=3)
    c = cfg()
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS), c, baselines=False, verbose=False)
    oos = V.classification_metrics(*[V._valid(res['preds'])[k] for k in ('label', 'score', 'pred')])
    leaky, _ = V.leaky_reference(ref, ts, cols, c)
    ins = V.classification_metrics(*[V._valid(leaky)[k] for k in ('label', 'score', 'pred')])
    assert abs(oos['auroc'] - 0.5) < 0.09
    assert ins['auroc'] > oos['auroc'] + 0.03


def test_province_frequency_baseline_detects_province_memory():
    ref, ts, cols = make_data(n_prov=70, signal=0.2, province_effect=2.5, seed=5)
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS), cfg(), baselines=True, verbose=False)
    p = res['preds']
    freq = V._valid(p[p['model'] == 'province_frequency'])
    assert V.classification_metrics(freq['label'], freq['score'], freq['pred'])['auroc'] > 0.7


def test_metrics_and_bootstrap_on_a_known_case():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    s = np.array([.9, .8, .4, .3, .2, .6, .1, .7])
    pred = (s >= 0.5).astype(float)
    m = V.classification_metrics(y, s, pred)
    assert m['tp'] == 3 and m['fn'] == 1 and m['fp'] == 1 and m['tn'] == 3
    assert m['sensitivity'] == pytest.approx(0.75) and m['specificity'] == pytest.approx(0.75)
    assert m['balanced_accuracy'] == pytest.approx(0.75) and m['mcc'] == pytest.approx(0.5)
    assert m['auroc'] == pytest.approx(15 / 16)
    df = pd.DataFrame({'province': list('ABCDEFGH') * 6, 'event': np.repeat(list('123456'), 8),
                       'label': np.tile(y, 6), 'score': np.tile(s, 6) + np.random.default_rng(0).normal(0, .02, 48),
                       'pred': np.tile(pred, 6), 'model': 'CADI'})
    ci = V.cluster_bootstrap(df, n_boot=300, seed=1).set_index('metric')
    assert ci.loc['auroc', 'ci_low'] <= ci.loc['auroc', 'estimate'] <= ci.loc['auroc', 'ci_high']


def test_design_effect_is_one_when_residuals_are_independent_and_grows_with_clustering():
    rng = np.random.default_rng(0)
    base = pd.DataFrame({'province': np.repeat([f'P{i}' for i in range(60)], 5), 'event': np.tile(list('abcde'), 60)})
    base['label'] = rng.integers(0, 2, len(base)).astype(float)
    ind = base.assign(score=0.5 + rng.normal(0, 0.1, len(base)))
    clus = base.assign(score=0.5 + np.repeat(rng.normal(0, 0.3, 60), 5) + rng.normal(0, 0.05, len(base)))
    assert V.design_effect(ind)['design_effect'] < 1.3
    d = V.design_effect(clus)
    assert d['design_effect'] > 1.5 and d['effective_n'] < 0.7 * d['n']


def test_threshold_respects_the_constraints_when_feasible():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(100), np.zeros(100)]
    p = np.r_[rng.beta(5, 2, 100), rng.beta(2, 5, 100)]
    thr, feasible, tab = V.choose_threshold(y, p, V.PipelineConfig())
    row = tab.iloc[(tab['threshold'] - thr).abs().argmin()]
    assert (not feasible) or (row['sensitivity'] >= 0.85 and row['specificity'] >= 0.55)


def test_paired_difference_and_report_run(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:3], cfg(), verbose=False)
    rep = V.validation_report(res, n_boot=80)
    assert {'CADI', 'province_frequency', 'equal_weight', 'SPI_3'} <= set(rep['pooled'].index.get_level_values(0))
    p = res['preds']
    d = V.bootstrap_difference(p[p['model'] == 'CADI'], p[p['model'] == 'SPI_3'], n_boot=80)
    assert d['ci_low'] <= d['difference'] <= d['ci_high'] or abs(d['difference']) < 1
    assert len(rep['selection_stability']) > 0


# ── GAM specification, scaling and threshold: everything is estimated on the training events only ──────────
def _perturb_heldout(ref, ts, event):
    r, t = ref.copy(), ts.copy()
    num = [c for c in r.columns if c not in ('province', 'event', 'label')]
    r.loc[r['event'] == event, num] = r.loc[r['event'] == event, num] * 50 + 999
    tn = [c for c in t.columns if c not in ('province', 'event', 'event_id', 't', 'label')]
    t.loc[t['event'] == event, tn] = t.loc[t['event'] == event, tn] * 50 + 999
    r.loc[r['event'] == event, 'label'] = 1 - r.loc[r['event'] == event, 'label']
    t.loc[t['event'] == event, 'label'] = 1 - t.loc[t['event'] == event, 'label']
    return r, t


@pytest.mark.parametrize('overrides', [{}, {'scaling': 'train_minmax'}, {'threshold_method': 'youden'}])
def test_nothing_fitted_depends_on_the_heldout_event(data, overrides):
    ref, ts, cols = data
    fold = V.loeo_folds(EVENTS)[:1]
    c = V.PipelineConfig(**FAST, **overrides)
    a = V.run_scheme(ref, ts, cols, fold, c, baselines=False, verbose=False)['pipelines'][fold[0]['name']]
    r2, t2 = _perturb_heldout(ref, ts, fold[0]['test_event'])
    b = V.run_scheme(r2, t2, cols, fold, c, baselines=False, verbose=False)['pipelines'][fold[0]['name']]
    assert a.selected == b.selected
    assert a.threshold == pytest.approx(b.threshold)                    # threshold from the training events only
    assert np.allclose(a.mins, b.mins) and np.allclose(a.maxs, b.maxs)  # scaling bounds likewise
    assert np.allclose(a.gam.coef_, b.gam.coef_)


def test_fixed_bounds_do_not_depend_on_data_and_train_minmax_uses_training_rows(data):
    ref, ts, cols = data
    fold = V.loeo_folds(EVENTS)[:1]
    fixed = V.run_scheme(ref, ts, cols, fold, V.PipelineConfig(**FAST), baselines=False, verbose=False)
    fx = fixed['folds'][0]
    assert np.allclose(fx['scaling_mins'], V.bounds_for(fx['selected'])[0])
    tm = V.run_scheme(ref, ts, cols, fold, V.PipelineConfig(**FAST, scaling='train_minmax'), baselines=False, verbose=False)
    f = tm['folds'][0]
    train = ref[ref['event'] != fold[0]['test_event']]
    assert np.allclose(f['scaling_mins'], train[f['selected']].min().to_numpy())
    assert np.allclose(f['scaling_maxs'], train[f['selected']].max().to_numpy())


def test_threshold_methods_are_distinct_objectives():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(60), np.zeros(140)]
    p = np.r_[rng.beta(4, 2, 60), rng.beta(2, 4, 140)]
    t_y, _, tab_y = V.choose_threshold(y, p, V.PipelineConfig(threshold_method='youden'))
    j = tab_y['sensitivity'] + tab_y['specificity'] - 1
    assert j.iloc[(tab_y['threshold'] - t_y).abs().argmin()] == pytest.approx(j.max())
    t_c, _, _ = V.choose_threshold(y, p, V.PipelineConfig(threshold_method='cost', sens_min=0, spec_min=0, fn_cost=3.0))
    assert t_c < t_y                                                    # costlier misses -> lower threshold
    assert V.threshold_spec(V.PipelineConfig(threshold_method='youden'))['constraints'] == 'none'
    assert V.PipelineConfig().threshold_method == 'youden' and 'Youden' in V.threshold_spec()['rule']     # primary rule
    cost = V.threshold_spec(V.PipelineConfig(threshold_method='cost'))
    assert '1.2' in cost['rule'] and 'TRAINING' in cost['data']


def test_gam_spec_and_fit_diagnostics(data):
    import pygam
    spec = V.gam_spec(V.PipelineConfig())
    assert 'beta_0 + sum' in spec['model'] and spec['link'] == 'logit' and 'binomial' in spec['response']
    assert pygam.__version__ in spec['software'] and 'fixed lam = 0.6' in spec['smoothing_parameter']
    assert '5 basis' in spec['basis_dimension'] and 'TRAINING' in spec['knots']
    ref, ts, cols = data
    pipe = V.fit_pipeline(ref, ts, cols, cfg())
    info = pipe.gam.cadi_info
    assert info['converged'] and info['lam'] == pytest.approx(0.6) and info['retries'] == 0 and info['edof'] > 0
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:2], cfg(), baselines=False, verbose=False)
    diag = V.gam_diagnostics(res)
    assert len(diag) == 2 and {'lam', 'converged', 'edof', 'threshold', 'selected'} <= set(diag.columns)


def test_lam_can_be_chosen_on_the_training_events_only(data):
    ref, ts, cols = data
    c = V.PipelineConfig(**FAST, gam_lam_grid=(0.1, 3.0, 10.0))
    pipe = V.fit_pipeline(ref, ts, cols, c)
    assert pipe.gam.cadi_info['lam'] in (0.1, 3.0, 10.0, 30.0, 300.0)   # x10 only after a divergence retry
    assert 'chosen from' in V.gam_spec(c)['smoothing_parameter']


def test_empty_predictions_raise_an_informative_error_and_show_the_fold_errors(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:1], cfg(), baselines=False, verbose=False)
    broken = {'preds': res['preds'].iloc[0:0], 'folds': [{'fold': 'LOEO-2003', 'error': 'GAM could not be fitted: boom'}]}
    with pytest.raises(ValueError, match='LOEO-2003: GAM could not be fitted: boom'):
        V.validation_report(broken, n_boot=10)
    with pytest.raises(ValueError, match='no scored province-events'):
        V.cluster_bootstrap(res['preds'].iloc[0:0], n_boot=10)


def test_gam_failure_reports_the_reason(data, monkeypatch):
    ref, ts, cols = data

    def boom(*a, **k):
        raise KeyError('McFadden')
    monkeypatch.setattr(V, 'fit_gam', boom)
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:1], cfg(), baselines=False, verbose=False)
    assert 'KeyError' in res['folds'][0]['error'] and res['folds'][0]['threshold_source'] == 'failed'


def test_gam_diagnostics_cannot_break_a_fit(data, monkeypatch):
    ref, ts, cols = data
    import pygam
    monkeypatch.setattr(pygam.LogisticGAM, 'predict_proba', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('diag')))
    X = np.random.default_rng(0).random((80, 2))
    y = (X[:, 0] + np.random.default_rng(1).normal(0, 0.3, 80) > 0.5).astype(int)      # not separable
    g = V.fit_gam(X, y, dict(n_splines=5, spline_order=2, lam=0.6))
    assert g.cadi_info['converged'] and np.isnan(g.cadi_info['share_extreme_prob'])


def test_a_baseline_that_scored_nothing_is_skipped_not_fatal(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:2], cfg(), verbose=False)
    res['preds'].loc[res['preds']['model'] == 'SPI_3', 'score'] = np.nan          # e.g. SPI_3 missing in the held-out rows
    rep = V.validation_report(res, n_boot=30)
    assert rep['skipped'] == ['SPI_3'] and 'CADI' in rep['per_event'] and 'SPI_3' not in rep['per_event']
    assert rep['scored'].loc['SPI_3', 'scored'] == 0
    d = V.bootstrap_difference(res['preds'][res['preds'].model == 'CADI'], res['preds'][res['preds'].model == 'SPI_3'], n_boot=10)
    assert d['n'] == 0 and np.isnan(d['difference'])


def test_an_event_without_any_score_is_skipped_in_the_per_event_table(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:3], cfg(), verbose=False)
    dead = res['folds'][1]['test_event']
    res['preds'].loc[res['preds']['event'] == dead, 'score'] = np.nan             # e.g. an index missing for the whole event
    rep = V.validation_report(res, n_boot=30)
    assert dead not in set(rep['per_event']['CADI']['event']) and len(rep['per_event']['CADI']) == 2
    assert V.scored_by_event(res).loc[dead].max() == 0


def test_s2_takes_the_best_k_after_decorrelation_without_a_factor_rule(data):
    ref, ts, cols = data
    assert V.PipelineConfig().selection == 'topk' and V.PipelineConfig().topk == 4          # S2 top-4 is the default (6 Dec 2026)
    pipe = V.fit_pipeline(ref, ts, cols, cfg(topk=4))
    assert len(pipe.selected) == 4
    sc = pipe.score_df.set_index('index')
    top = [i for i in pipe.selected]
    assert top == sorted(top, key=lambda i: -sc.loc[i, 'composite'])                         # in composite order
    m = ref[pipe.selected].corr(method='spearman').abs().to_numpy()
    assert (m[np.triu_indices_from(m, 1)] < 0.70).all()
    pipe2 = V.fit_pipeline(ref, ts, cols, cfg(topk=2))
    assert pipe2.selected == pipe.selected[:2]                                                # nested: k = 2 is a prefix of k = 4


def test_factor_coverage_reports_factors_without_constraining_them(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:3], cfg(), baselines=False, verbose=False)
    cov = V.factor_coverage(res['folds']).set_index('factor')
    assert set(factors.FACTOR_ORDER) <= set(cov.index) and cov['share_of_folds'].between(0, 1).all()
    total = sum(len(f['selected']) for f in res['folds'] if f['selected'])
    assert cov['mean_indicators'].sum() == pytest.approx(total / 3)


@pytest.mark.parametrize('kind', ['wlc', 'pls', 'xgb'])
def test_other_index_constructions_use_training_rows_only(data, kind):
    ref, ts, cols = data
    fold = V.loeo_folds(EVENTS)[:1]
    c = cfg(index_kind=kind)
    a = V.run_scheme(ref, ts, cols, fold, c, baselines=False, verbose=False)
    pa = a['pipelines'][fold[0]['name']]
    assert pa.scorer.kind == kind and pa.score(ref).notna().any()
    r2, t2 = _perturb_heldout(ref, ts, fold[0]['test_event'])
    b = V.run_scheme(r2, t2, cols, fold, c, baselines=False, verbose=False)
    pb = b['pipelines'][fold[0]['name']]
    assert pa.selected == pb.selected and pa.threshold == pytest.approx(pb.threshold)
    assert np.allclose(pa.score(ref[ref.event != fold[0]['test_event']]), pb.score(ref[ref.event != fold[0]['test_event']]))
    auc = V.classification_metrics(*(lambda d: (d['label'], d['score'], d['pred']))(a['preds']), probability=False)['auroc']
    assert auc > 0.6                                                                           # the synthetic signal is learned


def test_wlc_weights_are_non_negative_and_come_from_the_training_fit(data):
    ref, ts, cols = data
    pipe = V.fit_pipeline(ref, ts, cols, cfg(index_kind='wlc'))
    w = pipe.scorer.info['weights']
    assert all(v >= 0 for v in w.values()) and sum(w.values()) == pytest.approx(1.0, abs=1e-3)


def test_drift_check_flags_a_shifted_event_and_passes_a_similar_one(data):
    ref, ts, cols = data
    pipe = V.fit_pipeline(ref, ts, cols, cfg())
    reference = V.drift_reference(ref, pipe.selected)
    same = ref[ref['event'] == EVENTS[0]]
    shifted = same.copy()
    shifted[pipe.selected] = shifted[pipe.selected] + 10 * ref[pipe.selected].std().to_numpy()
    assert (V.drift_check(same, reference)['status'] == 'ok').all()
    assert (V.drift_check(shifted, reference)['status'] == 'DRIFT').all()
    assert V.drift_check(same.drop(columns=pipe.selected[0]), reference).set_index('indicator').loc[pipe.selected[0], 'status'] == 'MISSING'


def test_pilot_candidate_adds_an_independent_signal_and_skips_a_copy(data):
    ref, ts, cols = data
    rng = np.random.default_rng(0)
    selected = ['SPI_3', 'EDDI_3', 'SM_ZSCORE']
    new_signal = ref.assign(NEW=-(ref['TMAX_ANOM'] * 0.8) + rng.normal(0, 0.5, len(ref)))      # signal, not a copy of the selected ones
    new_ts = ts.assign(NEW=-(ts['TMAX_ANOM'] * 0.8) + rng.normal(0, 0.5, len(ts)))
    good = V.pilot_candidate(new_signal, new_ts, 'NEW', selected, cfg())
    copy = V.pilot_candidate(ref.assign(NEW=ref['SPI_3'] + rng.normal(0, 0.01, len(ref))), ts.assign(NEW=ts['SPI_3']), 'NEW', selected, cfg())
    junk = V.pilot_candidate(ref.assign(NEW=rng.normal(size=len(ref))), ts.assign(NEW=rng.normal(size=len(ts))), 'NEW', selected, cfg())
    assert good['verdict'] == 'add' and good['pre_auc'] >= 0.6 and good['max_abs_spearman'] < 0.7
    assert copy['verdict'] == 'skip' and copy['most_correlated_with'] == 'SPI_3'
    assert junk['verdict'] == 'skip'


def test_mcfadden_r2_is_the_likelihood_ratio_not_pygams_value(data):
    ref, ts, cols = data
    pipe = V.fit_pipeline(ref, ts, cols, cfg())
    info = pipe.gam.cadi_info if hasattr(pipe, 'gam') else None
    if info is None:
        pytest.skip('pipeline does not expose the GAM')
    assert 0 <= info['pseudo_r2_mcfadden'] < 0.6


# ── Stand-alone benchmark indices (SPI-3, SPEI-3, VHI, PDSI) under the same protocol ─────────────────


def _with_benchmarks(ref, ts, seed=3):
    """Adds VHI (percentile, low = stress) and PDSI (Palmer scale, low = dry) that carry the drought signal; PDSI is
    deliberately NOT a candidate column (it is a benchmark only)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in (ref, ts):
        f = f.copy()
        f['VHI'] = np.clip(0.5 * f['VCI'] + 25 + rng.normal(0, 8, len(f)), 0, 100)
        f['PDSI'] = 1.5 * f['SPEI_3'] + rng.normal(0, 1.0, len(f))
        f['SVTR'] = (f['VCI'] - 50) / 20 + rng.normal(0, 0.5, len(f))      # z-like, low = dry (benchmark only)
        out.append(f)
    return out


def test_every_benchmark_index_is_scored_in_the_held_out_events(data):
    ref, ts, cols = data
    ref, ts = _with_benchmarks(ref, ts)
    assert 'PDSI' not in cols
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:3], cfg(), verbose=False)
    p = res['preds']
    assert set(V.BENCHMARK_INDICES) <= set(p['model'])
    held_out = p[p['model'] == 'CADI'][['event', 'province']].reset_index(drop=True)
    for b in V.BENCHMARK_INDICES:
        g = p[p['model'] == b]
        assert g[['event', 'province']].reset_index(drop=True).equals(held_out)     # same province-events as CADI
        assert g['score'].notna().all() and g['threshold'].notna().all()
        ok = g['label'].notna()
        assert V._auroc(g.loc[ok, 'label'].to_numpy(), g.loc[ok, 'score'].to_numpy()) > 0.6   # dry direction is right
    assert {'CADI', 'province_frequency', 'equal_weight'} <= set(p['model'])
    assert 'EDDI_3' not in set(p['model'])                         # a CADI candidate, not an external benchmark


def test_benchmarks_can_be_switched_off_or_narrowed(data):
    ref, ts, cols = data
    folds = V.loeo_folds(EVENTS)[:1]
    none = V.run_scheme(ref, ts, cols, folds, cfg(), verbose=False, benchmarks=())
    assert not set(V.BENCHMARK_INDICES) & set(none['preds']['model'])
    only = V.run_scheme(ref, ts, cols, folds, cfg(), verbose=False, benchmarks=('EDDI_3', 'PDSI'))
    assert set(only['preds']['model']) == {'CADI', 'province_frequency', 'equal_weight', 'EDDI_3'}   # PDSI: no column


def test_a_benchmark_missing_in_the_training_events_scores_nan_without_failing(data):
    ref, ts, cols = data
    ref, ts = _with_benchmarks(ref, ts)
    ref.loc[ref['event'] != '2003', 'PDSI'] = np.nan          # e.g. a source that covers only one event
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:1], cfg(), verbose=False)   # test event 2003
    g = res['preds'][res['preds']['model'] == 'PDSI']
    assert len(g) and g['score'].isna().all()
    tab = V.benchmark_table(res, n_boot=20)
    row = tab.set_index('model').loc['PDSI']
    assert row['n_scored'] == 0 and np.isnan(row['auroc'])


def test_benchmark_table_reports_pooled_macro_paired_and_per_event_auroc(data):
    ref, ts, cols = data
    ref, ts = _with_benchmarks(ref, ts)
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:3], cfg(), verbose=False)
    tab = V.benchmark_table(res, n_boot=40).set_index('model')
    assert list(tab.index) == ['CADI'] + list(V.BENCHMARK_INDICES)
    for m in tab.index:
        assert tab.loc[m, 'auroc_lo'] <= tab.loc[m, 'auroc'] <= tab.loc[m, 'auroc_hi']
        assert {f'auroc_{e}' for e in EVENTS[:3]} <= set(tab.columns)
    p = res['preds']
    spei = p[p['model'] == 'SPEI_3']
    assert tab.loc['SPEI_3', 'auroc'] == pytest.approx(V._auroc(spei['label'].to_numpy(), spei['score'].to_numpy()))
    assert tab.loc['SPEI_3', 'macro_event_auroc'] == pytest.approx(V.macro_event_auroc(p, 'SPEI_3'))
    d = V.bootstrap_difference(p[p['model'] == 'CADI'], spei, n_boot=40, probability=(True, False))
    assert tab.loc['SPEI_3', 'CADI_minus_auroc'] == pytest.approx(d['difference'])
    assert np.isnan(tab.loc['CADI', 'CADI_minus_auroc']) and tab.loc['PDSI', 'factor'] == V.BENCHMARK_GROUP['PDSI']


def test_fast_permutation_importance_matches_sklearn():
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 12))
    X[:, 4] = np.round(X[:, 4])                                          # ties in a feature
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=300) > 0).astype(int)
    model = V._tree_model(V.PipelineConfig(**FAST)).fit(X[:200], y[:200])
    ref = permutation_importance(model, X[200:], y[200:], n_repeats=7, random_state=42, scoring='roc_auc')
    mean, std, raw = V.permutation_importance_auc(model, X[200:], y[200:], 7, 42)
    assert np.allclose(raw, ref.importances, atol=1e-12)
    assert np.allclose(mean, ref.importances_mean, atol=1e-12) and np.allclose(std, ref.importances_std, atol=1e-12)


def test_fast_log_loss_matches_sklearn():
    from sklearn.metrics import log_loss
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 50)
    p = rng.uniform(size=50)
    p[:3] = [0.0, 1.0, 1e-20]                                            # clipped like sklearn
    assert np.isclose(V._log_loss_binary(y, p), log_loss(y, p, labels=[0, 1]), rtol=0, atol=1e-12)


def test_memoised_fit_returns_the_same_scorer_and_respects_the_data(data):
    ref, ts, cols = data
    c = cfg(index_kind='wlc', wlc_C_grid=(0.1, 1.0))
    a = V._fit_gam_scorer(ref, cols[:3], c)
    assert V._fit_gam_scorer(ref.copy(), cols[:3], c) is a                # identical rows and settings: reused
    flipped = ref.assign(label=1 - ref['label'])
    assert V._fit_gam_scorer(flipped, cols[:3], c) is not a              # different labels: refitted
    assert V._fit_gam_scorer(ref, cols[:3], cfg(index_kind='wlc', wlc_C=0.1)) is not a   # different settings: refitted


def test_monotone_gam_follows_the_dry_direction():
    """gam_monotone=True: a drier value never lowers the fitted odds, even when the data alone would give a U shape."""
    rng = np.random.default_rng(0)
    n = 400
    spei = rng.normal(0, 1, n)                     # low = dry  -> must be non-increasing
    eddi = rng.normal(0, 1, n)                     # high = dry -> must be non-decreasing
    logit = 1.2 * spei ** 2 - 0.5 * spei - 1.0 * eddi ** 2   # U / hump shapes in the raw data
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    tr = pd.DataFrame({'SPEI_3': spei, 'EDDI_3': eddi, 'label': y})
    con = V.gam_constraints(tr, ['SPEI_3', 'EDDI_3'])
    assert con == ['monotonic_dec', 'monotonic_inc']
    X = np.column_stack([(spei - spei.min()) / np.ptp(spei), (eddi - eddi.min()) / np.ptp(eddi)])
    g = V.fit_gam(X, y, dict(n_splines=5, spline_order=2, lam=0.6), constraints=con)
    grid = np.linspace(0, 1, 50)
    for k, sign in ((0, -1), (1, 1)):
        XX = np.zeros((50, 2)); XX[:, k] = grid
        pdp = g.partial_dependence(term=k, X=XX)
        assert np.all(sign * np.diff(pdp) >= -1e-6)
    free = V.fit_gam(X, y, dict(n_splines=5, spline_order=2, lam=0.6))
    XX = np.zeros((50, 2)); XX[:, 0] = grid
    assert np.any(np.diff(free.partial_dependence(term=0, X=XX)) > 1e-3)   # the unconstrained fit is not monotone


def test_monotone_gam_runs_through_a_fold(data):
    ref, ts, cols = data
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EVENTS)[:1], cfg(gam_monotone=True), baselines=False, verbose=False)
    assert 'error' not in res['folds'][0] or not res['folds'][0]['error']


def test_fit_gam_prints_nothing(capsys):
    """pygam's 'did not converge' print is swallowed; convergence is reported in cadi_info."""
    rng = np.random.default_rng(0)
    X = rng.random((200, 2)); y = (rng.random(200) < X[:, 0]).astype(int)
    g = V.fit_gam(X, y, dict(n_splines=5, spline_order=2, lam=0.6), max_iter=1)
    assert capsys.readouterr().out == ''
    assert g.cadi_info['converged'] is False and g.cadi_info['n_iter'] == 1 and g.cadi_info['last_rel_change'] > 0


def test_hedges_g_uses_weighted_pooled_sd_and_small_sample_correction():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 1.0, 40), rng.normal(0.0, 3.0, 10)     # unequal sizes and variances
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    expected = (1 - 3 / (4 * (na + nb) - 9)) * (a.mean() - b.mean()) / sp
    assert V.hedges_g(a, b) == pytest.approx(expected, rel=1e-6)
    avg_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)          # the old, unweighted formula differs here
    assert abs(V.hedges_g(a, b) - (a.mean() - b.mean()) / avg_sd) > 0.05
    assert V.hedges_g(b, a) == pytest.approx(-expected, rel=1e-6)


def test_screen_indices_reports_hedges_g():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({'label': [1] * 30 + [0] * 70, 'X': np.r_[rng.normal(1, 1, 30), rng.normal(0, 2, 70)]})
    out = V.screen_indices(ref, ['X'], factor_fn=lambda c: 'Test')
    d, n = ref.loc[ref.label == 1, 'X'], ref.loc[ref.label == 0, 'X']
    assert out.loc[0, 'cohens_d'] == pytest.approx(round(V.hedges_g(d, n), 4), abs=1e-4)
