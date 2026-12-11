import numpy as np
import pandas as pd
import pytest

from common import ablation as A
from common import factors
from common import validation as V
from test_validation import FAST, cfg, make_data

EV5 = ['2003', '2005', '2007', '2010', '2016']


def test_defaults_are_equal_weights_summing_to_one():
    w = V.PipelineConfig().weights
    assert sum(w) == pytest.approx(1.0) and max(w) - min(w) < 1e-12


def test_rank_rescaling_is_not_compressed_by_an_outlier():
    s = pd.Series([0.10, 0.12, 0.15, 50.0])
    mm, rk = V._norm01(s, 'minmax'), V._norm01(s, 'rank')
    assert mm.iloc[:3].max() < 0.01                                 # the three ordinary indices are squashed together
    assert rk.tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])        # rank keeps their spacing
    with pytest.raises(ValueError):
        V._norm01(s, 'zscore')


def _tiny_scores(with_bsi):
    idx = ['SPI_3', 'SMI', 'EDDI_3'] + (['RAW_BSI'] if with_bsi else [])
    stats = pd.DataFrame({'index': idx, 'abs_cohens_d': [1.0, 2.0, 3.0] + ([40.0] if with_bsi else []),
                          'mwu_p': 0.01, 'significant': True})
    pre_auc = pd.Series([0.6, 0.7, 0.8] + ([0.99] if with_bsi else []), index=pd.Index(idx, name='index'), name='pre_auc')
    tfs = pd.DataFrame({'index': idx, 'window': 1, 'coef': [0.01, 0.02, 0.03] + ([0.9] if with_bsi else []),
                        'abs_coef': [0.01, 0.02, 0.03] + ([0.9] if with_bsi else [])})
    return V.score_indices(idx, stats, pre_auc, tfs, V.PipelineConfig())


def test_an_unclassified_index_is_not_selectable_and_cannot_move_other_indices():
    a, b = _tiny_scores(False), _tiny_scores(True)
    assert not b.loc[b['index'] == 'RAW_BSI', 'selectable'].iloc[0] and not b.loc[b['index'] == 'RAW_BSI', 'passes_score'].iloc[0]
    ca = a.set_index('index')['composite']
    cb = b.set_index('index')['composite'].drop('RAW_BSI')
    assert np.allclose(ca.sort_index(), cb.sort_index())


def test_category_assignment():
    assert factors.factor_of('TMAX_ANOM') == 'Thermal' and factors.factor_of('RAW_BSI') == 'Unclassified'
    assert factors.factor_of('VCI') == 'Vegetation'


@pytest.fixture(scope='module')
def fitted():
    ref, ts, cols = make_data(n_prov=60, seed=2)
    ref, ts = ref[ref['event'].isin(EV5)], ts[ts['event'].isin(EV5)]
    ref['RAW_BSI'] = np.random.default_rng(0).normal(0, 0.3, len(ref))
    ts['RAW_BSI'] = np.random.default_rng(1).normal(0, 0.3, len(ts))
    cols = cols + ['RAW_BSI']
    c = cfg()
    folds = V.loeo_folds(EV5)
    res = V.run_scheme(ref, ts, cols, folds, c, baselines=False, verbose=False)
    return ref, folds, res, c


def test_cached_statistics_reproduce_the_validated_predictions_exactly(fitted):
    ref, folds, res, c = fitted
    items = A.fold_inputs(ref, folds, res['pipelines'])
    preds, picks, _ = A.run_variant(items, A.Variant('reference', 'reference'), c)
    base = res['preds'].reset_index(drop=True)
    assert np.allclose(preds['score'].to_numpy(), base['score'].to_numpy(), equal_nan=True)
    assert all(picks[f] == res['pipelines'][f].selected for f in picks)


def test_variants_do_what_they_say(fitted):
    ref, folds, res, c = fitted
    table, sel = A.run_ablation(ref, folds, res['pipelines'], c,
                                variants=[v for v in A.default_variants(c, n_mc=4)
                                          if v.group in ('reference', 'weights', 'normalisation', 'selection_rule',
                                                         'leave_one_factor_out', 'monte_carlo_weights',
                                                         'category_assignment')],
                                n_boot=40, verbose=False)
    t = table.set_index('variant')
    assert t.loc['reference', 'jaccard_vs_reference'] == 1.0 and t.loc['reference', 'folds_same_set'] == len(folds)
    assert all(len(s) <= 4 for s in sel['reference'].values()) and all(len(s) <= 6 for s in sel['topk_6'].values())
    assert 'topk_4' not in sel and 'topk_8' in sel                       # the reference k is not repeated as a variant
    assert all(len({factors.factor_of(i) for i in s}) == len(s) for s in sel['S1_one_per_factor'].values())   # S1: one per factor
    assert all(factors.factor_of(i) != 'Meteorological' for s in sel['drop_Meteorological'].values() for i in s)
    assert 'RAW_BSI' not in {i for s in sel['reference'].values() for i in s}
    mc = A.mc_summary(table)
    assert mc.loc[0, 'draws'] == 4 and 0 <= mc.loc[0, 'share_same_set_in_all_folds'] <= 1
    assert {'auroc', 'balanced_accuracy', 'mcc', 'jaccard_vs_reference', 'composite_rank_corr'} <= set(table.columns)


def test_monte_carlo_weights_lie_on_the_simplex():
    mc = [v for v in A.default_variants(V.PipelineConfig(), n_mc=50) if v.group == 'monte_carlo_weights']
    w = np.array([v.overrides['weights'] for v in mc])
    assert len(w) == 50 and np.allclose(w.sum(1), 1.0) and (w >= 0).all()


def test_a_gam_that_diverges_is_retried_then_recorded_not_fatal(monkeypatch):
    calls = {'n': 0}

    class Boom(Exception):
        pass

    def fail_twice(Xn, y, gam_params, *args, **kwargs):
        calls['n'] += 1
        raise Boom()

    ref, ts, cols = make_data(n_prov=40, seed=4)
    ref, ts = ref[ref['event'].isin(EV5[:3])], ts[ts['event'].isin(EV5[:3])]
    monkeypatch.setattr(V, 'fit_gam', fail_twice)
    res = V.run_scheme(ref, ts, cols, V.loeo_folds(EV5[:3])[:1], cfg(), baselines=False, verbose=False)
    assert res['preds'].empty and res['folds'][0]['threshold_source'] == 'failed' and 'error' in res['folds'][0]
    assert calls['n'] >= 1


def test_fit_gam_raises_regularisation_after_a_divergence(monkeypatch):
    pygam = pytest.importorskip('pygam')
    seen = []
    real = pygam.LogisticGAM

    class Flaky(real):
        def fit(self, X, y, *a, **k):
            seen.append(self.terms[0].lam)
            if len(seen) < 3:
                raise pygam.utils.OptimizationError('diverged')
            return super().fit(X, y, *a, **k)

    monkeypatch.setattr(pygam, 'LogisticGAM', Flaky)
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, 2))
    y = (X[:, 0] + rng.normal(0, .3, 80) > .5).astype(int)
    V.fit_gam(X, y, dict(n_splines=5, spline_order=2, lam=0.6))
    lams = [float(np.ravel(l)[0]) for l in seen]
    assert lams[0] < lams[1] < lams[2]


def _tvdi_scores(cfg_):
    idx = ['SMI', 'TVDI', 'TVDI_ANOM', 'LST_ANOM']
    stats = pd.DataFrame({'index': idx, 'abs_cohens_d': [0.5, 0.9, 0.7, 1.0], 'mwu_p': 0.01, 'significant': True})
    pre_auc = pd.Series([0.62, 0.70, 0.65, 0.72], index=pd.Index(idx, name='index'), name='pre_auc')
    tfs = pd.DataFrame({'index': idx, 'window': 1, 'coef': [0.01, 0.03, 0.02, 0.04], 'abs_coef': [0.01, 0.03, 0.02, 0.04]})
    return V.score_indices(idx, stats, pre_auc, tfs, cfg_).set_index('index')


def test_both_tvdi_forms_are_candidates_by_default():
    assert V.PipelineConfig().exclude_candidates == ()
    sd = _tvdi_scores(V.PipelineConfig())
    for n in ('TVDI', 'TVDI_ANOM'):
        assert sd.loc[n, 'selectable'] and sd.loc[n, 'factor'] == 'Soil Moisture'
    # exclude_candidates still works: the index is scored (reported) but not selectable
    anom_only = _tvdi_scores(V.PipelineConfig(exclude_candidates=('TVDI',)))
    assert not anom_only.loc['TVDI', 'selectable'] and not anom_only.loc['TVDI', 'passes_score']
    assert anom_only.loc['TVDI_ANOM', 'selectable']


def test_tvdi_ablation_rows():
    names = {v.name: v for v in A.default_variants(V.PipelineConfig(), n_mc=1)}
    assert 'tvdi_level_included' not in names
    assert names['tvdi_anom_only'].overrides == {'exclude_candidates': ('TVDI',)}
    assert names['tvdi_level_only'].overrides == {'exclude_candidates': ('TVDI_ANOM',)}
    assert set(names['tvdi_excluded'].overrides['exclude_candidates']) == {'TVDI', 'TVDI_ANOM'}
    # exclusion rows combine: exclude_candidates and factor_overrides both mark indices Excluded
    cfg_ = V.PipelineConfig(exclude_candidates=('TVDI',), factor_overrides={'BSI_ANOM': 'Excluded'})
    assert V._factor_fn_for(cfg_)('TVDI') == 'Excluded' and V._factor_fn_for(cfg_)('BSI_ANOM') == 'Excluded'
    assert V._factor_fn_for(V.PipelineConfig())('TVDI') == 'Soil Moisture'
