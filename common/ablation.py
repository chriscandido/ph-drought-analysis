"""Sensitivity / ablation analysis of the index-selection procedure.

The composite score, the quantile cut, the one-index-per-category rule, the correlation limit and the
category assignment are design choices.  This module asks whether the validated CADI depends on them.

Every variant is evaluated inside the leave-one-event-out protocol: the expensive, choice-independent
statistics of each fold (screening, temporal AUROC, event-grouped importance) are computed once by
``validation.run_scheme`` and reused, and only the choice-dependent steps (score -> selection -> GAM
-> threshold) are repeated.  The held-out event never enters any of them.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import validation as V


@dataclass
class Variant:
    name: str
    group: str
    overrides: dict = field(default_factory=dict)
    note: str = ''
    full: bool = True            # also fit the inner-loop threshold (False: pooled AUROC only, much faster)


def default_variants(base, n_mc=100, seed=0):
    """The reference and every variant reported in the sensitivity analysis.

    The reference is S2 (best ``base.topk`` indicators after de-correlation, no factor constraint); S1 (one per factor)
    is one of the variants."""
    order = tuple(base.factor_order)
    vs = [Variant('reference', 'reference', {}, f'S2 top-{base.topk}, equal weights, min-max, 25th-pct cut, |r| < {base.corr_max}')]

    vs.append(Variant('S1_one_per_factor', 'selection_rule', {'selection': 'per_factor'}, 'baseline: best indicator of each factor'))
    vs.append(Variant('S1_two_per_factor', 'selection_rule', {'selection': 'per_factor', 'slots': {s: 2 for s in order}}))
    for k in sorted({4, 6, 8} - {base.topk}):
        vs.append(Variant(f'topk_{k}', 'selection_rule', {'topk': k}, f'S2 with k = {k}'))

    vs.append(Variant('weights_0.34/0.33/0.33', 'weights', {'weights': (0.34, 0.33, 0.33)}, 'original weights'))
    for name, w in {'auroc_only': (1, 0, 0), 'cohens_d_only': (0, 1, 0), 'importance_only': (0, 0, 1),
                    'auroc+cohens_d': (.5, .5, 0), 'auroc+importance': (.5, 0, .5),
                    'cohens_d+importance': (0, .5, .5)}.items():
        vs.append(Variant(f'components_{name}', 'score_components', {'weights': w}, 'composite from a subset'))

    if base.index_kind == 'gam':
        vs.append(Variant('gam_unconstrained', 'model_shape', {'gam_monotone': False},
                          'GAM smooths free to take any shape (no dry-direction monotonicity)'))
    vs.append(Variant('rank_normalisation', 'normalisation', {'normalization': 'rank'},
                      'components rescaled by rank instead of min-max'))
    for q in (0.0, 0.10, 0.40, 0.50):
        vs.append(Variant(f'quantile_cut_{q:.2f}', 'quantile_cut', {'qualify_quantile': q}))

    for s in order:                                      # factor contribution: the candidates of one factor are removed
        vs.append(Variant(f'drop_{s}', 'leave_one_factor_out',
                          {'factor_order': tuple(x for x in order if x != s)}, f'CADI without {s}'))

    from . import factors as _f
    exc = lambda names: {'factor_overrides': {n: 'Excluded' for n in names}}
    acc = lambda scales: [f'{n}_{k}' for k in scales for n in _f.VEG_BASES]
    vs.append(Variant('vegetation_accumulations_excluded', 'category_assignment', exc(acc(_f.VEG_SCALES)),
                      'vegetation / land-surface anomalies at 1 month only: no 3- or 6-month accumulation'))
    for k in _f.VEG_SCALES:
        vs.append(Variant(f'vegetation_{k}month_excluded', 'category_assignment', exc(acc([k])),
                          f'no {k}-month vegetation / land-surface accumulation'))
    vs.append(Variant('vegetation_anomalies_excluded', 'category_assignment',
                      exc([f'{n}_ANOM' for n in _f.VEG_BASES] + acc(_f.VEG_SCALES)),
                      'no vegetation / land-surface anomaly at any timescale (VCI and VHI stay)'))
    vs.append(Variant('BSI_excluded', 'category_assignment', exc(['BSI_ANOM', 'BSI_STATIC'] + [f'BSI_{k}' for k in _f.VEG_SCALES]),
                      'no bare-soil index at any timescale'))
    vs.append(Variant('VHI_family_excluded', 'category_assignment', exc(['VHI', 'TCI']), 'no VHI / TCI (skin-temperature percentile)'))
    def _tvdi_drop(names):
        return {'exclude_candidates': tuple(sorted(set(base.exclude_candidates) | set(names)))}
    vs.append(Variant('tvdi_anom_only', 'category_assignment', _tvdi_drop(['TVDI']),
                      'raw TVDI level not selectable; only its per-province anomaly TVDI_ANOM (the PR 44 pool, 8 Dec 2026)'))
    vs.append(Variant('tvdi_level_only', 'category_assignment', _tvdi_drop(['TVDI_ANOM']),
                      'TVDI_ANOM not selectable; only the raw TVDI level'))
    vs.append(Variant('pre_expansion_pool', 'category_assignment', _tvdi_drop(list(_f.EXPANSION_2026_12_09)),
                      'the candidate pool before the 9 Dec 2026 expansion (no VSDI, VSMI, CWSI_ANOM)'))
    vs.append(Variant('tvdi_excluded', 'category_assignment', _tvdi_drop(['TVDI', 'TVDI_ANOM']),
                      'no TVDI in any form (neither the level nor the anomaly)'))

    for kind in ('gam', 'wlc', 'pls', 'xgb'):            # the other ways to combine the same indicators (hyperparameters fixed)
        if kind != base.index_kind:
            vs.append(Variant(f'index_{kind}', 'index_construction', {'index_kind': kind, 'gam_lam_grid': None, 'wlc_C_grid': None},
                              f'{kind.upper()} instead of the {base.index_kind.upper()}'))

    for r in (0.5, 0.6, 0.8, 0.9, 1.01):
        vs.append(Variant(f'max_abs_corr_{r:.2f}' if r <= 1 else 'no_decorrelation', 'decorrelation',
                          {'corr_max': r}))

    # threshold rule and scaling (the GAM is refitted; threshold always from the training events' inner out-of-fold scores)
    vs.append(Variant('threshold_cost_floors', 'threshold', {'threshold_method': 'cost'},
                      'cost 1.2:1 with sensitivity >= 0.85 and specificity >= 0.55 (the earlier rule)'))
    vs.append(Variant('threshold_cost_unconstrained', 'threshold', {'threshold_method': 'cost', 'sens_min': 0.0, 'spec_min': 0.0},
                      'cost 1.2:1 without the sensitivity / specificity floors'))
    vs.append(Variant('scaling_train_minmax', 'scaling', {'scaling': 'train_minmax'}, 'min-max of the training rows instead of fixed bounds'))
    if base.index_kind == 'gam':
        base_gp = dict(base.gam_params)
        for lam in (0.1, 3.0, 10.0):
            vs.append(Variant(f'gam_lam_{lam:g}', 'gam', {'gam_params': {**base_gp, 'lam': lam}, 'gam_lam_grid': None}, 'fixed smoothing parameter'))
        for k in (4, 8):
            vs.append(Variant(f'gam_splines_{k}', 'gam', {'gam_params': {**base_gp, 'n_splines': k}}, 'basis dimension'))
        if base.gam_lam_grid is None:
            vs.append(Variant('gam_lam_cv', 'gam', {'gam_lam_grid': (0.1, 0.6, 3.0, 10.0)}, 'lam chosen on training events by inner log-loss'))
    elif base.index_kind == 'wlc':
        vs.append(Variant('wlc_signed', 'wlc', {'wlc_signed': not base.wlc_signed},
                          'signed weights (no clipping)' if not base.wlc_signed else 'weights clipped at 0'))
        for C in (0.1, 1.0, 10.0):
            vs.append(Variant(f'wlc_C_{C:g}', 'wlc', {'wlc_C': C, 'wlc_C_grid': None}, 'fixed L2 strength'))

    w = np.random.default_rng(seed).dirichlet([1, 1, 1], size=n_mc)
    for i, wi in enumerate(w):
        vs.append(Variant(f'mc_weights_{i:03d}', 'monte_carlo_weights', {'weights': tuple(float(x) for x in wi)},
                          'weights drawn uniformly from the simplex', full=False))
    return vs


def fold_inputs(ref, folds, pipelines):
    """(fold name, training rows, test rows, cached statistics) for every fold that was fitted."""
    items = []
    for f in folds:
        pipe = pipelines.get(f['name'])
        if pipe is None:
            continue
        tr = ref[ref['event'].isin(f['train_events'])]
        te = ref[(ref['event'] == f['test_event']) & ref['label'].notna()]
        if f.get('test_provinces') is not None:
            tr, te = tr[~tr['province'].isin(f['test_provinces'])], te[te['province'].isin(f['test_provinces'])]
        items.append((f['name'], tr, te, pipe.stats, pipe))
    return items


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def run_variant(items, variant, base_cfg, factor_fn=None):
    cfg = replace(base_cfg, **variant.overrides)
    preds, picks, comps = [], {}, {}
    failed = 0
    for name, tr, te, stats, _ in items:
        try:
            pipe = V.fit_from_stats(tr, stats, cfg, factor_fn, with_threshold=variant.full)
        except RuntimeError:                                  # e.g. a GAM that cannot be fitted for this selection
            failed += 1
            picks[name], comps[name] = [], pd.Series(dtype=float)
            preds.append(pd.DataFrame({'fold': name, 'model': 'CADI', 'event': te['event'].to_numpy(),
                                       'province': te['province'].to_numpy(), 'label': te['label'].to_numpy(),
                                       'score': np.nan, 'threshold': np.nan, 'pred': np.nan}))
            continue
        s = pipe.score(te)
        thr = pipe.threshold
        pred = np.where(s.isna(), np.nan, (s >= thr).astype(float)) if variant.full else np.full(len(s), np.nan)
        preds.append(pd.DataFrame({'fold': name, 'model': 'CADI', 'event': te['event'].to_numpy(),
                                   'province': te['province'].to_numpy(), 'label': te['label'].to_numpy(),
                                   'score': s.to_numpy(), 'threshold': thr, 'pred': pred}))
        picks[name] = pipe.selected
        sd = pipe.score_df
        comps[name] = sd[sd['selectable']].set_index('index')['composite']
    out = pd.concat(preds, ignore_index=True)
    out.attrs['failed_folds'] = failed
    return out, picks, comps


def run_ablation(ref, folds, pipelines, base_cfg, variants=None, factor_fn=None, n_boot=300, n_mc=100, seed=0,
                 verbose=True):
    """Evaluate every variant; returns (table, selections).  ``pipelines`` is ``run_scheme(...)['pipelines']``
    fitted with ``base_cfg`` (so the cached statistics match)."""
    items = fold_inputs(ref, folds, pipelines)
    variants = variants or default_variants(base_cfg, n_mc, seed)
    ref_variant = next(v for v in variants if v.name == 'reference')
    ref_preds, ref_picks, ref_comp = run_variant(items, ref_variant, base_cfg, factor_fn)
    rows, selections = [], {}
    for v in variants:
        if v.name == 'reference':
            preds, picks, comps = ref_preds, ref_picks, ref_comp
        else:
            preds, picks, comps = run_variant(items, v, base_cfg, factor_fn)
        selections[v.name] = picks
        p = V._valid(preds)
        row = {'variant': v.name, 'group': v.group, 'note': v.note, 'n': int(len(p)),
               'failed_folds': int(preds.attrs.get('failed_folds', 0))}
        if v.full and p['label'].nunique() == 2:
            ci = V.cluster_bootstrap(preds, n_boot=n_boot).set_index('metric')
            for m, key in (('auroc', 'auroc'), ('balanced_accuracy', 'balanced_accuracy'), ('mcc', 'mcc')):
                row[key] = ci.loc[m, 'estimate']
                row[f'{key}_lo'], row[f'{key}_hi'] = ci.loc[m, 'ci_low'], ci.loc[m, 'ci_high']
        else:
            row['auroc'] = V._auroc(p['label'].to_numpy().astype(int), p['score'].to_numpy()) \
                if p['label'].nunique() == 2 else np.nan
        row['jaccard_vs_reference'] = float(np.mean([_jaccard(picks[f], ref_picks[f]) for f in picks])) if picks else np.nan
        row['folds_same_set'] = int(sum(set(picks[f]) == set(ref_picks[f]) for f in picks))
        row['n_folds'] = len(picks)
        rc = []
        for f in picks:
            a, b = comps[f].align(ref_comp[f], join='inner')
            if len(a) > 3 and a.nunique() > 1 and b.nunique() > 1:
                rc.append(spearmanr(a, b)[0])
        row['composite_rank_corr'] = float(np.mean(rc)) if rc else np.nan
        rows.append(row)
        if verbose and not v.name.startswith('mc_weights_'):
            print(f"  {v.group:<24} {v.name:<28} AUROC {row.get('auroc', np.nan):.3f}  "
                  f"same set in {row['folds_same_set']}/{row['n_folds']} folds")
    return pd.DataFrame(rows), selections


def mc_summary(table):
    """Distribution over the Monte-Carlo weight draws."""
    mc = table[table['group'] == 'monte_carlo_weights']
    if mc.empty:
        return pd.DataFrame()
    q = lambda s, x: float(np.nanquantile(s, x))
    return pd.DataFrame([{
        'draws': len(mc), 'auroc_median': q(mc['auroc'], .5), 'auroc_p05': q(mc['auroc'], .05),
        'auroc_p95': q(mc['auroc'], .95), 'jaccard_median': q(mc['jaccard_vs_reference'], .5),
        'share_same_set_in_all_folds': float((mc['folds_same_set'] == mc['n_folds']).mean()),
        'share_same_set_in_most_folds': float((mc['folds_same_set'] >= 0.7 * mc['n_folds']).mean())}])


def category_table(columns, factor_fn):
    """Which indicator belongs to which category (for the Methods table)."""
    s = pd.Series({c: factor_fn(c) for c in columns}, name='category')
    return s.groupby(s).apply(lambda g: ', '.join(sorted(g.index))).rename('indicators').reset_index()


def factor_contribution(table):
    """Drop-one-factor rows of an ablation table as the change from the reference (a larger loss = a more important factor)."""
    ref = table[table['variant'] == 'reference'].iloc[0]
    d = table[table['group'] == 'leave_one_factor_out'].copy()
    d['factor'] = d['variant'].str.replace('drop_', '', regex=False)
    for m in ('auroc', 'balanced_accuracy', 'mcc'):
        d[f'delta_{m}'] = d[m] - ref[m]
    return d[['factor', 'auroc', 'delta_auroc', 'delta_balanced_accuracy', 'delta_mcc']].sort_values('delta_auroc').reset_index(drop=True)
