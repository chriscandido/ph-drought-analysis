"""GAM versus WLC, and raw versus anomaly indices: the tables, the decision and the figures.

Both indices combine the SAME selected indicators in every fold (the selection does not depend on how the indicators are
combined), so the comparison isolates the index construction.  Each model gets its own hyperparameter, chosen on the
training events only (GAM smoothing ``lam``, WLC L2 strength ``C``); the fixed-hyperparameter versions are reported as
reference rows and are not eligible for the decision.

Decision rule, fixed before looking at any result: the index with the higher **macro-event AUROC** (mean of the per-event
AUROCs; every event ranks only its own provinces) under leave-one-event-out is adopted.  The paired cluster-bootstrap
difference says how decisive it is; both indices are reported in full either way.
"""
import numpy as np
import pandas as pd

from . import ablation as A
from . import drought_features as dfeat
from . import factors
from . import validation as V

KINDS = {                                                   # eligible for the decision
    'GAM': dict(index_kind='gam', gam_lam_grid=(0.1, 0.6, 3.0, 10.0)),
    'WLC': dict(index_kind='wlc', wlc_C_grid=(0.01, 0.1, 1.0, 10.0)),
}
FIXED = {                                                   # reference rows, not eligible for the decision
    'GAM (lam 0.6)': dict(index_kind='gam'),
    'GAM (unconstrained)': dict(index_kind='gam', gam_lam_grid=(0.1, 0.6, 3.0, 10.0), gam_monotone=False),
    'WLC (C 1)': dict(index_kind='wlc'),
    'WLC (signed)': dict(index_kind='wlc', wlc_signed=True, wlc_C_grid=(0.01, 0.1, 1.0, 10.0)),
}
PRIMARY_SCHEME = 'leave-one-event-out'
TIE = 0.002                                                 # macro-event AUROC difference below this counts as a tie -> WLC (fewer parameters)


def replace_cfg(base_cfg, kind):
    """``base_cfg`` with the settings of one compared index (``'GAM'`` or ``'WLC'``)."""
    from dataclasses import replace
    return replace(base_cfg, **KINDS[kind])


def _is_prob(name):
    """GAM scores are probabilities; WLC / PLS scores are too once they are Platt-calibrated (``PipelineConfig.calibrate``)."""
    return name.startswith(('GAM', 'WLC', 'PLS', 'XGB'))


def run_kinds(ref, folds, pipelines, base_cfg, kinds, factor_fn=None):
    """{name: predictions} of every index kind on one scheme, from the cached per-fold statistics."""
    items = A.fold_inputs(ref, folds, pipelines)
    out = {}
    for name, overrides in kinds.items():
        preds, _, _ = A.run_variant(items, A.Variant(name, 'index_kind', overrides), base_cfg, factor_fn)
        out[name] = preds.assign(model=name)
    return out


def _event_aurocs(preds):
    g = V._valid(preds)
    return {e: V._auroc(d['label'].to_numpy().astype(int), d['score'].to_numpy())
            for e, d in g.groupby('event') if d['label'].nunique() == 2}


def macro_difference(preds_a, preds_b, n_boot=1000, seed=0, cluster='province'):
    """Paired cluster bootstrap of macro-event AUROC(A) - macro-event AUROC(B) on the province-events both scored."""
    a = V._valid(preds_a)[['province', 'event', 'label', 'score']]
    b = V._valid(preds_b)[['province', 'event', 'score']]
    m = a.merge(b, on=['province', 'event'], suffixes=('_a', '_b')).reset_index(drop=True)
    if m.empty:
        return {'metric': 'macro_event_auroc', 'difference': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'n': 0}
    y = m['label'].to_numpy().astype(int)
    sa, sb, ev = m['score_a'].to_numpy(), m['score_b'].to_numpy(), m['event'].to_numpy()
    events = sorted(set(ev))

    def stat(take):
        d = []
        for e in events:
            t = take[ev[take] == e]
            if len(np.unique(y[t])) == 2:
                d.append(V._auroc(y[t], sa[t]) - V._auroc(y[t], sb[t]))
        return float(np.mean(d)) if d else np.nan

    codes, uniq = pd.factorize(m[cluster])
    idx = [np.where(codes == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.array([stat(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])) for _ in range(n_boot)])
    draws = draws[~np.isnan(draws)]
    return {'metric': 'macro_event_auroc', 'difference': stat(np.arange(len(m))),
            'ci_low': float(np.quantile(draws, 0.025)), 'ci_high': float(np.quantile(draws, 0.975)), 'n': int(len(m))}


def wlc_weights(ref, folds, pipelines, base_cfg, factor_fn=None):
    """Fold x indicator table of the WLC weights (NaN = the indicator was not selected in that fold)."""
    from dataclasses import replace
    cfg = replace(base_cfg, **KINDS['WLC'])
    rows = {}
    for name, tr, te, stats, _ in A.fold_inputs(ref, folds, pipelines):
        pipe = V.fit_from_stats(tr, stats, cfg, factor_fn, with_threshold=False)
        rows[name] = pd.Series(pipe.scorer.info['weights'], dtype=float)
    return pd.DataFrame(rows).T


def compare_kinds(ref, schemes, base_cfg, kinds=None, fixed=None, n_boot=1000, seed=0, factor_fn=None):
    """GAM versus WLC on every scheme.

    ``schemes`` : {name: {'folds': folds, 'result': run_scheme result (with 'pipelines')}}; the primary scheme is
    ``PRIMARY_SCHEME``.  Returns a dict of tables (``pooled``, ``per_event``, ``difference``, ``wins``, ``weights``,
    ``decision``) and the predictions."""
    kinds = KINDS if kinds is None else kinds
    fixed = FIXED if fixed is None else fixed
    allk = {**kinds, **fixed}
    preds, pooled, per_event, diffs, wins = {}, [], [], [], []
    for sname, sc in schemes.items():
        pr = run_kinds(ref, sc['folds'], sc['result']['pipelines'], base_cfg, allk, factor_fn)
        preds[sname] = pr
        for k, p in pr.items():
            if V._valid(p).empty or V._valid(p)['label'].nunique() < 2:
                continue
            ci = V.cluster_bootstrap(p, n_boot=n_boot, seed=seed, probability=_is_prob(k)).set_index('metric')
            row = {'scheme': sname, 'model': k, 'eligible': k in kinds, 'n': int(len(V._valid(p))),
                   'macro_event_auroc': V.macro_event_auroc(p.assign(model='CADI'), 'CADI')}
            for m in ('auroc', 'pr_auc', 'balanced_accuracy', 'mcc'):
                row[m], row[f'{m}_lo'], row[f'{m}_hi'] = ci.loc[m, ['estimate', 'ci_low', 'ci_high']]
            pooled.append(row)
            pe = V.per_event_metrics(p.assign(model='CADI'), 'CADI', n_boot=min(n_boot, 500), seed=seed,
                                     probability=_is_prob(k))
            per_event.append(pe.assign(scheme=sname, model=k))
        a, b = pr['GAM'], pr['WLC']
        for metric in ('auroc', 'balanced_accuracy', 'mcc'):
            d = V.bootstrap_difference(a, b, metric=metric, n_boot=n_boot, seed=seed, probability=(True, False))
            diffs.append({'scheme': sname, **d})
        diffs.append({'scheme': sname, **macro_difference(a, b, n_boot=n_boot, seed=seed)})
        ea, eb = _event_aurocs(a), _event_aurocs(b)
        common = sorted(set(ea) & set(eb))
        wins.append({'scheme': sname, 'events': len(common), 'GAM_better': int(sum(ea[e] > eb[e] for e in common)),
                     'WLC_better': int(sum(eb[e] > ea[e] for e in common))})
    pooled, per_event = pd.DataFrame(pooled), pd.concat(per_event, ignore_index=True)
    diffs, wins = pd.DataFrame(diffs), pd.DataFrame(wins)
    primary = PRIMARY_SCHEME if PRIMARY_SCHEME in schemes else next(iter(schemes))
    out = {'preds': preds, 'pooled': pooled, 'per_event': per_event, 'difference': diffs, 'wins': wins,
           'primary_scheme': primary}
    sc = schemes[primary]
    out['weights'] = wlc_weights(ref, sc['folds'], sc['result']['pipelines'], base_cfg, factor_fn)
    out['decision'] = decide(out)
    return out


def decide(cmp):
    """Adopt the index with the higher macro-event AUROC under ``PRIMARY_SCHEME`` (ties go to the WLC)."""
    pooled, diffs = cmp['pooled'], cmp['difference']
    s = cmp['primary_scheme']
    g = pooled[(pooled['scheme'] == s) & pooled['eligible']].set_index('model')['macro_event_auroc']
    d = diffs[(diffs['scheme'] == s) & (diffs['metric'] == 'macro_event_auroc')].iloc[0]
    delta = float(g['GAM'] - g['WLC'])
    winner = 'GAM' if delta > TIE else 'WLC'
    decisive = bool(d['ci_low'] > 0 or d['ci_high'] < 0)
    w = cmp['wins'][cmp['wins']['scheme'] == s].iloc[0]
    other = 'WLC' if winner == 'GAM' else 'GAM'
    return {'adopted': winner, 'rule': f'higher macro-event AUROC under {s} (ties go to WLC)', 'scheme': s,
            'macro_event_auroc': g.round(4).to_dict(), 'difference_GAM_minus_WLC': round(delta, 4),
            'ci_low': round(float(d['ci_low']), 4), 'ci_high': round(float(d['ci_high']), 4), 'decisive': decisive,
            'events_won': {'GAM': int(w['GAM_better']), 'WLC': int(w['WLC_better'])},
            'statement': (f'{winner} is adopted: macro-event AUROC {g[winner]:.3f} against {g[other]:.3f} for {other} '
                          f'(GAM minus WLC {delta:+.3f}, 95 % CI {d["ci_low"]:+.3f} to {d["ci_high"]:+.3f}; '
                          f'{"the CI excludes zero" if decisive else "the CI includes zero, so the difference is not decisive"}; '
                          f'GAM better in {int(w["GAM_better"])} and WLC in {int(w["WLC_better"])} of {int(w["events"])} events). '
                          f'Both equations are reported.')}


def summary_table(cmp):
    """One row per scheme x model, ready for the paper."""
    t = cmp['pooled'].copy()
    cols = ['scheme', 'model', 'eligible', 'macro_event_auroc', 'auroc', 'auroc_lo', 'auroc_hi', 'pr_auc',
            'balanced_accuracy', 'mcc', 'n']
    return t[cols].round(3)


# ──────────────────────────────────────────────────────────────────────────────
# Static province level versus anomaly
# ──────────────────────────────────────────────────────────────────────────────
def static_signal_diagnostics(ref, cols, province_col='province', event_col='event'):
    """How much of each candidate's variance is between provinces, and how much skill it has inside an event.  Descriptive
    (uses every event; nothing is fitted); the nested validation is the test.

    between_province_share  share of the variance of the province-event values that is between provinces (1 = a province
                            label such as a ``*_STATIC`` level, 0 = varies only through time)
    auroc_pooled            direction-agnostic AUROC over all province-events (can be carried by differences between events)
    auroc_macro_event       mean over events of the direction-agnostic AUROC within the event (cannot)
    auroc_demeaned          AUROC after subtracting each province's own mean over its events (NaN for a constant level)
    """
    rows = []
    for c in cols:
        if c not in ref.columns or c.startswith(dfeat.RUN_PREFIXES):
            continue
        d = ref[[province_col, event_col, 'label', c]].dropna()
        if d['label'].nunique() < 2 or d[c].nunique() < 3:
            continue
        y, x = d['label'].to_numpy().astype(int), d[c].to_numpy(float)
        auc = lambda yy, xx: (lambda a: max(a, 1 - a))(V._auroc(yy, xx))
        gm = d.groupby(province_col)[c].transform('mean').to_numpy()
        n_prov = d.groupby(province_col)[c].transform('count').to_numpy()
        ss_tot = ((x - x.mean()) ** 2).sum()
        between = float(((gm - x.mean()) ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan
        keep = n_prov >= 2
        dm = (x - gm)[keep]
        auc_dm = auc(y[keep], dm) if len(np.unique(y[keep])) == 2 and np.nanstd(dm) > 1e-12 else np.nan
        per_ev = [auc(g['label'].to_numpy().astype(int), g[c].to_numpy(float)) for _, g in d.groupby(event_col)
                  if g['label'].nunique() == 2 and g[c].nunique() > 1]
        family = (c[:-len(dfeat.STATIC_SUFFIX)] if c.endswith(dfeat.STATIC_SUFFIX) else c[:-5] if c.endswith('_ANOM')
                  else dfeat.veg_accumulation_base(c) or c)
        rows.append({'index': c, 'factor': factors.factor_of(c),
                     'kind': ('static' if c.endswith(dfeat.STATIC_SUFFIX) else 'accumulated' if dfeat.veg_accumulation_base(c) else
                              'anomaly' if c.endswith('_ANOM') else 'other'),
                     'timescale': (int(c.rsplit('_', 1)[1]) if dfeat.veg_accumulation_base(c) else 1 if c.endswith('_ANOM') else np.nan),
                     'family': family, 'between_province_share': between, 'auroc_pooled': auc(y, x),
                     'auroc_macro_event': float(np.mean(per_ev)) if per_ev else np.nan, 'auroc_demeaned': auc_dm})
    out = pd.DataFrame(rows)
    return out.sort_values(['kind', 'between_province_share'], ascending=[True, False]).reset_index(drop=True)


def static_vs_anomaly(diag):
    """Paired table: each fixed province level (``*_STATIC``) next to its 1-month anomaly (empty when ``diag`` has no fixed
    level: they are diagnostics only, ``factors.STATIC_CANDIDATES``)."""
    cols = ['between_province_share', 'auroc_pooled', 'auroc_macro_event']
    st = diag[diag['kind'] == 'static'].set_index('family')
    ano = diag[(diag['kind'] == 'anomaly') & diag['family'].isin(factors.VEG_BASES)].set_index('family')
    both = st[cols].join(ano[cols], lsuffix='_static', rsuffix='_anomaly', how='inner')
    return both.reset_index().rename(columns={'family': 'index'})


def vegetation_timescales(diag):
    """One row per vegetation / land-surface index and timescale (1 = ``*_ANOM``, 3, 6 = ``*_3``, ``*_6``): between-province
    share, pooled and within-event AUROC.  Descriptive (every event); the nested validation is the test."""
    v = diag[diag['kind'].isin(['anomaly', 'accumulated']) & diag['family'].isin(factors.VEG_BASES)]
    cols = ['family', 'timescale', 'index', 'between_province_share', 'auroc_pooled', 'auroc_macro_event']
    return v[cols].rename(columns={'family': 'base'}).sort_values(['base', 'timescale']).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Headline metrics
# ──────────────────────────────────────────────────────────────────────────────
def macro_auroc_ci(preds, model='CADI', n_boot=1000, seed=0, cluster='province'):
    """Macro-event AUROC with a province-cluster bootstrap CI (whole provinces are resampled, every event is re-ranked)."""
    g = preds[(preds['model'] == model)]
    g = V._valid(g)[['province', 'event', 'label', 'score']].reset_index(drop=True)
    if g.empty:
        return {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}
    y, s, ev = g['label'].to_numpy().astype(int), g['score'].to_numpy(), g['event'].to_numpy()
    events = sorted(set(ev))

    def stat(take):
        v = [V._auroc(y[t], s[t]) for e in events for t in [take[ev[take] == e]] if len(np.unique(y[t])) == 2]
        return float(np.mean(v)) if v else np.nan

    codes, uniq = pd.factorize(g[cluster])
    idx = [np.where(codes == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.array([stat(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])) for _ in range(n_boot)])
    draws = draws[~np.isnan(draws)]
    return {'estimate': stat(np.arange(len(g))), 'ci_low': float(np.quantile(draws, 0.025)),
            'ci_high': float(np.quantile(draws, 0.975))}


def headline_table(schemes, model='CADI', from_event='2010', n_boot=1000, seed=0):
    """The numbers to quote: macro-event AUROC (with CI) first, pooled AUROC (with CI) beside it, and the same two for the
    events from ``from_event`` on (co-primary: all anchored at the same February-April window, whereas the 2003-2007
    episodes end before April and their pre-registered window falls at the episode's tail).  ``schemes`` : {name: result}."""
    rows = []
    for name, res in schemes.items():
        p = res['preds']
        p = p[p['model'] == model]
        if V._valid(p).empty:
            continue
        mac = macro_auroc_ci(p, model, n_boot, seed)
        pooled = V.cluster_bootstrap(p, n_boot=n_boot, seed=seed).set_index('metric').loc['auroc']
        late = p[p['event'].astype(str) >= str(from_event)]
        has_late = not V._valid(late).empty and V._valid(late)['label'].nunique() == 2
        lmac = macro_auroc_ci(late, model, n_boot, seed) if has_late else {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}
        lpool = (V.cluster_bootstrap(late, n_boot=n_boot, seed=seed).set_index('metric').loc['auroc'] if has_late
                 else pd.Series({'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan}))
        f = f'{from_event}_on'
        rows.append({'scheme': name, 'n': int(len(V._valid(p))),
                     'macro_event_auroc': mac['estimate'], 'macro_lo': mac['ci_low'], 'macro_hi': mac['ci_high'],
                     'pooled_auroc': pooled['estimate'], 'pooled_lo': pooled['ci_low'], 'pooled_hi': pooled['ci_high'],
                     f'n_{f}': int(len(V._valid(late))),
                     f'macro_event_auroc_{f}': lmac['estimate'], f'macro_{f}_lo': lmac['ci_low'], f'macro_{f}_hi': lmac['ci_high'],
                     f'pooled_auroc_{f}': lpool['estimate'], f'pooled_{f}_lo': lpool['ci_low'], f'pooled_{f}_hi': lpool['ci_high']})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Figures
# ──────────────────────────────────────────────────────────────────────────────
def plot_comparison(cmp, ps):
    """GAM versus WLC: per-event AUROC, pooled and macro-event AUROC by scheme, paired differences, WLC weights."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    colors = {'GAM': ps.DROUGHT, 'WLC': ps.NORMAL}
    pe, pooled, diffs, dec = cmp['per_event'], cmp['pooled'], cmp['difference'], cmp['decision']
    s0 = cmp['primary_scheme']
    fig = plt.figure(figsize=(21, 13))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])                                              # (a) AUROC per held-out event
    g = pe[pe['scheme'] == s0]
    events = sorted(g['event'].unique())
    x = np.arange(len(events))
    for off, k in ((-0.12, 'GAM'), (0.12, 'WLC')):
        d = g[g['model'] == k].set_index('event').reindex(events)
        ax.errorbar(x + off, d['auroc'], yerr=[(d['auroc'] - d['auroc_lo']).clip(lower=0), (d['auroc_hi'] - d['auroc']).clip(lower=0)],
                    fmt='o' if k == 'GAM' else 's', color=colors[k], capsize=3, label=k)
    ax.axhline(0.5, color=ps.GRID, lw=1)
    ax.set_xticks(x)
    prev = g[g['model'] == 'GAM'].set_index('event')['prevalence'].reindex(events)
    ax.set_xticklabels([f'{e}\n{p:.0%}' for e, p in zip(events, prev)], fontsize=ps.FS['small'])
    ax.set_xlabel('Held-out event (prevalence)')
    ax.set_ylabel('AUROC')
    ax.legend(loc='lower right')
    ps.panel_label(ax, f'(a) AUROC per held-out event ({s0})')

    ax = fig.add_subplot(gs[0, 1])                                              # (b) pooled and macro-event AUROC by scheme
    schemes = list(pooled['scheme'].unique())
    pos = 0
    ticks, labels = [], []
    for sname in schemes:
        for metric, ttl in (('auroc', 'pooled'), ('macro_event_auroc', 'macro-event')):
            for off, k in ((-0.14, 'GAM'), (0.14, 'WLC')):
                r = pooled[(pooled['scheme'] == sname) & (pooled['model'] == k)]
                if r.empty:
                    continue
                r = r.iloc[0]
                err = [[r['auroc'] - r['auroc_lo']], [r['auroc_hi'] - r['auroc']]] if metric == 'auroc' else None
                ax.errorbar([pos + off], [r[metric]], yerr=err, fmt='o' if k == 'GAM' else 's', color=colors[k], capsize=3,
                            label=k if (sname == schemes[0] and metric == 'auroc') else None)
            ticks.append(pos)
            labels.append(f'{sname.replace("leave-", "").replace("-event", "")}\n{ttl}')
            pos += 1
        pos += 0.6
    ax.axhline(0.5, color=ps.GRID, lw=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=ps.FS['small'])
    ax.set_ylabel('AUROC')
    ax.legend(loc='upper right')
    ps.panel_label(ax, '(b) Pooled (95 % CI) and macro-event AUROC by scheme')

    ax = fig.add_subplot(gs[1, 0])                                              # (c) paired differences GAM - WLC
    labs = {'auroc': 'pooled AUROC', 'macro_event_auroc': 'macro-event AUROC', 'balanced_accuracy': 'balanced accuracy',
            'mcc': 'MCC'}
    d = diffs.copy()
    d['row'] = d['scheme'].str.replace('leave-', '', regex=False) + ' | ' + d['metric'].map(labs)
    d = d.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    ok = d['difference'].notna()
    ax.errorbar(d.loc[ok, 'difference'], y[ok.to_numpy()],
                xerr=[d.loc[ok, 'difference'] - d.loc[ok, 'ci_low'], d.loc[ok, 'ci_high'] - d.loc[ok, 'difference']],
                fmt='o', color=ps.INK, ecolor=ps.GRID, capsize=3)
    ax.axvline(0, color='black', lw=1, ls='--')
    ax.set_yticks(y)
    ax.set_yticklabels(d['row'], fontsize=ps.FS['small'])
    ax.set_xlabel('GAM minus WLC (paired cluster bootstrap, 95 % CI)')
    lo, hi = ax.get_xlim()
    ax.text(hi, len(d) - 0.4, 'GAM better →', ha='right', va='bottom', fontsize=ps.FS['small'], color=ps.DROUGHT)
    ax.text(lo, len(d) - 0.4, '← WLC better', ha='left', va='bottom', fontsize=ps.FS['small'], color=ps.NORMAL)
    ps.panel_label(ax, '(c) Paired difference')

    ax = fig.add_subplot(gs[1, 1])                                              # (d) WLC weights across folds
    w = cmp['weights']
    order = w.mean().sort_values(ascending=True).index
    yy = np.arange(len(order))
    for i, c in enumerate(order):
        v = w[c].dropna()
        ax.barh(i, float(w[c].fillna(0).mean()), color=ps.factor_color(c), alpha=0.85)
        ax.scatter(v.to_numpy(), np.full(len(v), i), color='black', s=14, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels([f'{c}  ({int(w[c].notna().sum())}/{len(w)})' for c in order], fontsize=ps.FS['small'])
    ax.set_xlabel('WLC weight (bar: mean over folds, dots: folds; unselected = 0)')
    ps.factor_legend(ax, [factors.factor_of(c) for c in order], loc='lower right')
    ps.panel_label(ax, '(d) WLC weights per fold')
    fig.suptitle(f'GAM versus WLC: {dec["adopted"]} adopted')
    return fig


def plot_vegetation_signal(diag, ps):
    """Vegetation and land-surface anomalies at 1, 3 and 6 months: pooled against within-event AUROC for every candidate,
    the share of variance that is between provinces, and the within-event AUROC of each index by timescale."""
    import matplotlib.pyplot as plt
    tab = vegetation_timescales(diag)
    scales = sorted(tab['timescale'].dropna().unique().astype(int)) if len(tab) else []
    fig, axes = plt.subplots(1, 3, figsize=(22, 7.5), gridspec_kw={'width_ratios': [1.1, 1.0, 1.0]})
    ax = axes[0]
    for _, r in diag.iterrows():
        acc = r['kind'] == 'accumulated'
        ax.scatter(r['auroc_pooled'], r['auroc_macro_event'], s=110 if acc else 55, marker='s' if acc else 'o',
                   color=ps.factor_color(r['index']), edgecolor='black' if acc else 'none', linewidth=1.0, alpha=0.9, zorder=3)
    vals = diag[['auroc_pooled', 'auroc_macro_event']].to_numpy(float)
    lim = [0.48, max(0.82, (np.nanmax(vals) if np.isfinite(vals).any() else 0.8) + 0.02)]
    ax.plot(lim, lim, color=ps.GRID, lw=1, ls='--')
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Pooled AUROC (all province-events)')
    ax.set_ylabel('Within-event AUROC (mean over events)')
    ps.panel_label(ax, '(a) Pooled against within-event skill')
    ax.text(0.99, 0.02, 'squares: 3- and 6-month vegetation anomalies; circles: other candidates\nbelow the dashed line: pooled skill is carried by differences between events',
            transform=ax.transAxes, ha='right', fontsize=ps.FS['small'], color=ps.NEUTRAL)

    bases = [b for b in factors.VEG_BASES if b in set(tab['base'])]
    y = np.arange(len(bases))
    h = 0.8 / max(len(scales), 1)
    shades = dict(zip(scales, ['#9ECAE1', '#4A7FC1', '#1F3F73'][:len(scales)] if len(scales) <= 3 else [ps.NORMAL] * len(scales)))
    for col, ax, ttl, xl in (('between_province_share', axes[1], '(b) How much is a province label?', 'Share of variance that is between provinces'),
                             ('auroc_macro_event', axes[2], '(c) Within-event skill by timescale', 'Within-event AUROC (mean over events)')):
        for j, k in enumerate(scales):
            t = tab[tab['timescale'] == k].set_index('base').reindex(bases)
            ax.barh(y - 0.4 + h * (j + 0.5), t[col], height=h, color=shades[k], label=f'{k} month' + ('s' if k > 1 else ''))
        ax.set_yticks(y); ax.set_yticklabels(bases)
        ax.set_xlabel(xl)
        ps.panel_label(ax, ttl)
        ax.legend(loc='lower right')
    axes[1].set_xlim(0, 1.02)
    axes[2].axvline(0.5, color='black', lw=1, ls='--')
    top = tab['auroc_macro_event'].to_numpy(float)
    axes[2].set_xlim(0.4, max(0.75, (np.nanmax(top) if np.isfinite(top).any() else 0.7) + 0.03))
    fig.suptitle('Vegetation and land-surface anomalies at 1, 3 and 6 months')
    fig.tight_layout()
    return fig
