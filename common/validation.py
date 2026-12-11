"""Nested, event-held-out validation of the CADI pipeline.

Every label-dependent step of the pipeline lives in :func:`fit_pipeline` and sees ONLY the events (and,
for block validation, the provinces) it is given:

    effect-size screening -> temporal AUC -> event-grouped feature importance (TFS) -> composite score
    -> top-k selection with de-correlation -> GAM on fixed-bound scaling -> operating threshold

Label-free steps (baseline climatology, percentile / z conversion, fixed GAM bounds, crop calendar) are
computed once upstream and need no nesting.

Data conventions
    ref : one row per province-event: province, event, label (1/0/NaN), index columns
    ts  : one row per province-event-month: province, event, event_id, t, label, index columns
"""
from dataclasses import dataclass, field

import contextlib
import io
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pointbiserialr, rankdata
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

from common import drought_features as dfeat, factors

try:                                              # same model as the notebook; sklearn fallback keeps tests light
    import xgboost as xgb
except ImportError:                               # pragma: no cover
    xgb = None

FACTOR_ORDER = factors.FACTOR_ORDER
REGION_TO_ISLAND = {
    'CAR': 'Luzon', 'RFO I': 'Luzon', 'RFO II': 'Luzon', 'RFO III': 'Luzon', 'RFO IVA': 'Luzon',
    'RFO IVB': 'Luzon', 'RFO V': 'Luzon', 'NCR': 'Luzon',
    'RFO VI': 'Visayas', 'RFO VII': 'Visayas', 'RFO VIII': 'Visayas', 'NIR': 'Visayas',
    'RFO IX': 'Mindanao', 'RFO X': 'Mindanao', 'RFO XI': 'Mindanao', 'RFO XII': 'Mindanao',
    'RFO XIII': 'Mindanao', 'BARMM': 'Mindanao',
}


@dataclass
class PipelineConfig:
    factor_order: tuple = FACTOR_ORDER
    slots: dict = field(default_factory=lambda: {s: 1 for s in FACTOR_ORDER})   # one index per factor
    corr_max: float = 0.70               # |Spearman| between selected indices must stay below this
    weights: tuple = (1 / 3, 1 / 3, 1 / 3)   # pre-event AUROC, Cohen's d, permutation importance (equal by default)
    normalization: str = 'minmax'        # how each component is rescaled across candidates: 'minmax' | 'rank'
    qualify_quantile: float = 0.25       # candidates below this composite quantile are not eligible
    selection: str = 'topk'               # 'topk' (S2: best k, same de-correlation; factors are reported, not constrained) | 'per_factor' (S1)
    topk: int = 4                        # primary since 6 Dec 2026 (Space; top-4 beat top-6 in the 6 Dec ablation); 6 and 8 are sensitivity runs
    factor_overrides: dict = field(default_factory=dict)   # {index: category}; used by the ablations
    # indices that are computed and screened (reported) but never selected.  Empty in the primary run: both the raw TVDI
    # level and its per-province anomaly TVDI_ANOM are candidates (Space, 9 Dec 2026, restoring the pre-8-Dec pool);
    # the ablation rows tvdi_anom_only / tvdi_level_only / tvdi_excluded use it to drop one or both forms
    exclude_candidates: tuple = ()
    pre_months: int = 3                  # pre-event window: this many months ending at the report month (t = -(n-1) .. 0)
    ma_windows: tuple = (1, 2, 3)
    tfs_max_folds: int = 10              # event-grouped folds (capped at the number of events)
    n_perm: int = 30
    tree_params: dict = field(default_factory=lambda: dict(
        n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=2.0, reg_alpha=0.5,
        subsample=0.7, colsample_bytree=0.7, min_child_weight=10))
    gam_params: dict = field(default_factory=lambda: dict(n_splines=5, spline_order=2, lam=0.6))
    index_kind: str = 'gam'              # how the selected indicators are combined: 'gam' | 'wlc' | 'pls' | 'xgb'
    wlc_C: float = 1.0                   # L2 strength of the logistic fit that gives the WLC weights (training events only)
    wlc_C_grid: tuple = None             # None: wlc_C is fixed; else C is chosen on the TRAINING events (inner leave-one-event-out log-loss)
    calibrate: bool = True               # WLC / PLS: Platt-calibrate the rank score to a probability on the training rows, so the
                                         # inner out-of-fold scores (threshold) and the fold model share one scale
    wlc_signed: bool = False             # False: weights = coefficients clipped at 0 and normalised (a weighted sum of stress indicators); True: signed weights, normalised by sum |coef|
    pls_components: int = 2
    gam_max_iter: int = 300
    gam_tol: float = 1e-4
    gam_lam_grid: tuple = None           # None: lam is fixed; else lam is chosen on the TRAINING events (inner leave-one-event-out log-loss)
    gam_monotone: bool = True            # True (primary, decided 4 Dec 2026): each smooth is monotone in the a-priori dry direction
                                         # (the same signs the WLC uses), so a drier value can never lower the odds;
                                         # False: unconstrained shapes (sensitivity run 'gam_unconstrained')
    scaling: str = 'fixed'               # 'fixed': a-priori bounds per index type | 'train_minmax': min / max of the TRAINING rows only
    threshold_method: str = 'youden'     # 'youden': max sens + spec - 1 (primary) | 'cost': min c_FN*FNR + c_FP*FPR s.t. sens/spec floors
    sens_min: float = 0.85
    spec_min: float = 0.55
    fn_cost: float = 1.2                 # the previous code printed 1.2:1 but weighted FP twice as much
    fp_cost: float = 1.0
    seed: int = 42

    @property
    def pre_range(self):
        return (-(self.pre_months - 1), 0)


# ──────────────────────────────────────────────────────────────────────────────
# Screening, temporal AUC, feature importance
# ──────────────────────────────────────────────────────────────────────────────
def _stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def hedges_g(a, b):
    """Hedges' g of ``a`` minus ``b``: standardised mean difference with the sample-size-weighted pooled SD
    s_p = sqrt(((n_a - 1) s_a^2 + (n_b - 1) s_b^2) / (n_a + n_b - 2)) and the small-sample correction
    J = 1 - 3 / (4 (n_a + n_b) - 9)  (Hedges 1981; Hedges & Olkin 1985).  Replaces (6 Dec 2026, reviewer comment 6)
    the unweighted average-variance SD sqrt((s_a^2 + s_b^2) / 2), which is not the pooled SD when the classes differ
    in size."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    j = 1 - 3 / (4 * (na + nb) - 9)
    return j * (a.mean() - b.mean()) / (sp + 1e-9)


def screen_indices(ref, cols, factor_fn=None, seed=42):
    """Effect size (Hedges' g, kept in the ``cohens_d`` columns), Mann-Whitney (BH-FDR corrected), point-biserial r
    and mutual information per index."""
    factor_fn = factor_fn or factors.factor_of
    recs = []
    for col in cols:
        if col not in ref.columns:
            continue
        sub = ref[['label', col]].dropna()
        if sub['label'].nunique() < 2 or len(sub) < 10 or sub[col].nunique() < 2:
            continue
        d = sub.loc[sub['label'] == 1, col].to_numpy()
        n = sub.loc[sub['label'] == 0, col].to_numpy()
        if len(d) < 2 or len(n) < 2:
            continue
        pb_r, _ = pointbiserialr(sub['label'], sub[col])
        _, p = mannwhitneyu(d, n, alternative='two-sided')
        cd = hedges_g(d, n)
        mi = mutual_info_classif(sub[[col]].to_numpy(), sub['label'].to_numpy(), random_state=seed)[0]
        recs.append({'index': col, 'factor': factor_fn(col), 'cohens_d': round(cd, 4),
                     'abs_cohens_d': round(abs(cd), 4), 'pb_r': round(pb_r, 4), 'mwu_p': p,
                     'mi_score': round(mi, 4), 'direction': 'drought lower' if cd < 0 else 'drought higher',
                     'n_drought': len(d), 'n_normal': len(n)})
    out = pd.DataFrame(recs)
    if out.empty:
        return pd.DataFrame(columns=['index', 'factor', 'abs_cohens_d', 'mwu_p', 'mwu_p_fdr', 'significant'])
    rej, padj, _, _ = multipletests(out['mwu_p'], alpha=0.05, method='fdr_bh')
    out['mwu_p_fdr'], out['significant'] = padj, rej
    out['stars'] = out['mwu_p_fdr'].map(_stars)
    return out.sort_values('abs_cohens_d', ascending=False).reset_index(drop=True)


def temporal_auc(ts, cols, pre=(-2, 0)):
    """Direction-agnostic AUROC per index and relative month, and its mean over the pre-event months."""
    recs = []
    for col in cols:
        if col not in ts.columns:
            continue
        for t, g in ts.groupby('t'):
            sub = g[['label', col]].dropna()
            if sub['label'].nunique() < 2 or sub[col].nunique() < 2:
                continue
            a = roc_auc_score(sub['label'], sub[col])
            recs.append({'index': col, 't': t, 'auc': max(a, 1 - a)})
    auc_df = pd.DataFrame(recs, columns=['index', 't', 'auc'])
    if auc_df.empty:
        return auc_df, pd.Series(dtype=float, name='pre_auc')
    pre_auc = (auc_df[(auc_df['t'] >= pre[0]) & (auc_df['t'] <= pre[1])]
               .groupby('index')['auc'].mean().sort_values(ascending=False).rename('pre_auc'))
    return auc_df, pre_auc


def ma_features(ts, cols, windows):
    """Moving averages ending at the report month (t = 0), from the pre-report history only."""
    recs = []
    for eid, grp in ts.groupby('event_id'):
        grp = grp.sort_values('t')
        row = {'event_id': eid, 'event': grp['event'].iloc[0], 'province': grp['province'].iloc[0],
               'label': grp['label'].iloc[0]}
        hist = grp[grp['t'] <= 0]
        for col in cols:
            vals = hist[col].to_numpy(dtype=float) if col in hist else np.array([])
            for w in windows:
                tail = vals[-w:] if len(vals) >= w else np.array([])
                tail = tail[~np.isnan(tail)]
                row[f'{col}__MA{w}'] = tail.mean() if len(tail) else np.nan
        recs.append(row)
    return pd.DataFrame(recs)


def _tree_model(cfg):
    if xgb is not None:
        return xgb.XGBClassifier(random_state=cfg.seed, n_jobs=-1, eval_metric='logloss', **cfg.tree_params)
    from sklearn.ensemble import HistGradientBoostingClassifier       # pragma: no cover
    return HistGradientBoostingClassifier(max_iter=cfg.tree_params['n_estimators'], max_depth=3,
                                          learning_rate=cfg.tree_params['learning_rate'],
                                          random_state=cfg.seed)


def _auroc_rows(y, scores):
    """AUROC of every row of ``scores`` (n_rows x n_samples) against the binary ``y``: the Mann-Whitney form with
    average ranks for ties, which is the same quantity as ``roc_auc_score`` (trapezoidal ROC area)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    ranks = rankdata(scores, axis=1)
    return (ranks[:, y].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def permutation_importance_auc(model, X, y, n_repeats, random_state):
    """``sklearn.inspection.permutation_importance(model, X, y, scoring='roc_auc', n_repeats, random_state)``, faster.

    The same permutations are drawn in the same order (sklearn draws one seed from ``random_state`` and restarts a
    RandomState from it for every column, shuffling that column cumulatively), so the importances are the same numbers.
    The speed comes from predicting the ``n_repeats`` permuted copies of a column in one call and computing their
    AUROCs together: sklearn's scorer validates its inputs on every one of the n_columns x n_repeats calls, which was
    about 95 % of the run time of the whole pipeline (2 min per fold, 4-5 h for the sensitivity and ablation cells).
    Returns (importances_mean, importances_std, importances)."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    seed = np.random.RandomState(random_state).randint(np.iinfo(np.int32).max + 1)
    base = _auroc_rows(y, model.predict_proba(X)[:, 1][None, :])[0]
    imp = np.empty((p, n_repeats))
    stack = np.empty((n_repeats, n, p))
    for j in range(p):
        rs = np.random.RandomState(seed)
        Xp = X.copy()
        idx = np.arange(n)
        for k in range(n_repeats):
            rs.shuffle(idx)
            Xp[:, j] = Xp[idx, j]
            stack[k] = Xp
        scores = model.predict_proba(stack.reshape(-1, p))[:, 1].reshape(n_repeats, n)
        imp[j] = base - _auroc_rows(y, scores)
    return imp.mean(axis=1), imp.std(axis=1), imp


def tfs_importance(ts, cols, cfg, factor_fn=None):
    """Permutation importance with folds grouped by EVENT (validation events are never seen in training).

    The previous version used random stratified folds, so the same event and the same provinces were on
    both sides of every split.
    """
    factor_fn = factor_fn or factors.factor_of
    feats = ma_features(ts, cols, cfg.ma_windows)
    feature_cols = [c for c in feats.columns if '__MA' in c]
    clean = feats.dropna(subset=['label']).reset_index(drop=True)
    X = clean[feature_cols]
    X = X.fillna(X.median()).fillna(0.0)
    y = clean['label'].astype(int).to_numpy()
    groups = clean['event'].to_numpy()
    n_splits = min(cfg.tfs_max_folds, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError('feature importance needs at least two events')
    fold_imp = np.full((n_splits, len(feature_cols)), np.nan)
    fold_aucs = []
    for k, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue
        model = _tree_model(cfg).fit(X.to_numpy()[tr], y[tr])
        fold_aucs.append(roc_auc_score(y[va], model.predict_proba(X.to_numpy()[va])[:, 1]))
        fold_imp[k] = permutation_importance_auc(model, X.to_numpy()[va], y[va], cfg.n_perm, cfg.seed)[0]
    with np.errstate(all='ignore'):
        mean_imp = np.nanmean(fold_imp, axis=0) if np.isfinite(fold_imp).any() else np.zeros(len(feature_cols))
        std_imp = np.nanstd(fold_imp, axis=0) if np.isfinite(fold_imp).any() else np.zeros(len(feature_cols))
    imp = pd.DataFrame({'feature': feature_cols, 'importance_mean': np.nan_to_num(mean_imp),
                        'importance_std': np.nan_to_num(std_imp)})
    imp[['index', 'window']] = imp['feature'].str.extract(r'^(.*)__MA(\d+)$')
    imp['window'] = imp['window'].astype(int)
    imp['factor'] = imp['index'].map(factor_fn)
    imp['stable'] = (imp['importance_mean'] - imp['importance_std']) > 0
    sel = imp[imp['importance_mean'] > 0].copy()
    sel['abs_coef'] = sel['importance_mean']
    sel['coef'] = sel['importance_mean']
    sel = sel.sort_values('abs_coef', ascending=False).reset_index(drop=True)
    return {'tfs_features': feats, 'feature_cols': feature_cols, 'fold_aucs': fold_aucs,
            'fold_importances': fold_imp, 'importance_df': imp, 'selected': sel}


# ──────────────────────────────────────────────────────────────────────────────
# Composite score and one-index-per-factor selection with de-correlation
# ──────────────────────────────────────────────────────────────────────────────
def _norm01(s, how='minmax'):
    """Rescale a component to [0, 1] across candidates.

    'minmax' keeps the spacing but one outlier compresses everybody else; 'rank' uses the (average)
    rank, so the result depends only on the ordering of the candidates.
    """
    if how == 'rank':
        n = len(s)
        return pd.Series((rankdata(s.to_numpy(), method='average') - 1) / max(n - 1, 1), index=s.index)
    if how != 'minmax':
        raise ValueError("normalization must be 'minmax' or 'rank'")
    r = s.max() - s.min()
    return (s - s.min()) / (r if r > 0 else 1.0)


def _factor_fn_for(cfg, factor_fn=None):
    base = factor_fn or factors.factor_of
    overrides = {**{n: 'Excluded' for n in cfg.exclude_candidates}, **cfg.factor_overrides}
    if not overrides:
        return base
    return lambda name: overrides.get(name, base(name))


def score_indices(cols, stats_df, pre_auc, tfs_selected, cfg, factor_fn=None):
    """Composite score  C_i = w1*A_i + w2*d_i + w3*I_i  over the SELECTABLE candidates.

    A_i  mean pre-event AUROC (t = -3..0)          lead-time discrimination, univariate
    d_i  |Hedges' g| of the pre-window mean        event-level effect size, univariate
    I_i  permutation importance (best window)      multivariate contribution, conditional on the others
    Each component is rescaled across candidates (``cfg.normalization``).  Indices whose category is not
    one of the selectable categories (e.g. BSI, a land-surface characteristic) are scored for reference
    but do not enter the rescaling, the quantile cut or the selection, so they cannot move anybody else.
    """
    factor_fn = _factor_fn_for(cfg, factor_fn)
    if len(tfs_selected) > 0:
        i = tfs_selected.groupby('index')['abs_coef'].idxmax()
        summ = (tfs_selected.loc[i, ['index', 'window', 'coef', 'abs_coef']]
                .rename(columns={'window': 'best_window', 'coef': 'tfs_coef', 'abs_coef': 'tfs_score'}))
    else:
        summ = pd.DataFrame(columns=['index', 'best_window', 'tfs_coef', 'tfs_score'])
    full = pd.DataFrame({'index': list(cols)}).merge(summ, on='index', how='left')
    full['tfs_score'] = full['tfs_score'].fillna(0.0)
    full['selected_by_l1'] = full['index'].isin(tfs_selected['index'].unique()) if len(tfs_selected) else False
    sd = full.assign(factor=full['index'].map(factor_fn))
    sd = sd.merge(pre_auc.reset_index(), on='index', how='left')
    sd = sd.merge(stats_df[['index', 'abs_cohens_d', 'mwu_p', 'significant']], on='index', how='left')
    sd['selectable'] = sd['factor'].isin(cfg.factor_order)
    for out, src in (('score_auc', 'pre_auc'), ('score_cohens', 'abs_cohens_d'), ('score_tfs', 'tfs_score')):
        sd[out] = np.nan
        sd.loc[sd['selectable'], out] = _norm01(sd.loc[sd['selectable'], src].fillna(0), cfg.normalization)
    w = cfg.weights
    sd['composite'] = w[0] * sd['score_auc'] + w[1] * sd['score_cohens'] + w[2] * sd['score_tfs']
    sd = sd.sort_values('composite', ascending=False, na_position='last').reset_index(drop=True)
    cut = sd.loc[sd['selectable'], 'composite'].quantile(cfg.qualify_quantile)
    sd['passes_score'] = sd['selectable'] & (sd['composite'] >= cut)
    return sd


def _max_abs_corr(ref, cand, chosen):
    if not chosen:
        return 0.0
    vals = []
    for other in chosen:
        pair = ref[[cand, other]].dropna()
        if len(pair) < 10 or pair[cand].nunique() < 2 or pair[other].nunique() < 2:
            continue
        vals.append(abs(pair[cand].corr(pair[other], method='spearman')))
    return max(vals) if vals else 0.0


def select_indices(score_df, ref, cfg):
    """Choose the indicators that enter the CADI.

    selection='per_factor' (default): one index per category.  Categories are processed in
    ``cfg.factor_order`` (upstream to downstream); within a category the best-scoring qualified index is
    taken unless its |Spearman| with an already-chosen index is >= ``cfg.corr_max`` (computed on the training
    rows only).  If every candidate of a category is too correlated, the least correlated one is kept and
    flagged 'relaxed'.  The processing order only matters when two categories offer highly correlated
    indicators; it is varied in the ablations.

    selection='topk': the same de-correlation, but the ``cfg.topk`` best-scoring qualified indices
    regardless of category (the data-driven alternative the category rule is compared with).
    """
    qualified = score_df[score_df['passes_score'] & score_df['index'].isin(ref.columns)]
    chosen, log = [], []

    if cfg.selection == 'topk':
        for _, row in qualified.sort_values('composite', ascending=False).iterrows():
            if len(chosen) >= cfg.topk:
                break
            mc = _max_abs_corr(ref, row['index'], chosen)
            ok = mc < cfg.corr_max
            if ok:
                chosen.append(row['index'])
            log.append({'factor': row['factor'], 'index': row['index'], 'composite': row['composite'],
                        'max_abs_corr': mc, 'status': 'selected' if ok else 'skipped_correlated'})
        return chosen, pd.DataFrame(log)

    for factor in cfg.factor_order:
        n_slots = cfg.slots.get(factor, 1)
        pool = qualified[qualified['factor'] == factor].sort_values('composite', ascending=False)
        filled, skipped = 0, []
        for _, row in pool.iterrows():
            if filled >= n_slots:
                break
            mc = _max_abs_corr(ref, row['index'], chosen)
            if mc < cfg.corr_max:
                chosen.append(row['index'])
                filled += 1
                log.append({'factor': factor, 'index': row['index'], 'composite': row['composite'],
                            'max_abs_corr': mc, 'status': 'selected'})
            else:
                skipped.append((row['index'], row['composite'], mc))
                log.append({'factor': factor, 'index': row['index'], 'composite': row['composite'],
                            'max_abs_corr': mc, 'status': 'skipped_correlated'})
        while filled < n_slots and skipped:
            skipped.sort(key=lambda r: r[2])
            idx, comp, mc = skipped.pop(0)
            chosen.append(idx)
            filled += 1
            log.append({'factor': factor, 'index': idx, 'composite': comp, 'max_abs_corr': mc, 'status': 'relaxed'})
        if filled < n_slots:
            log.append({'factor': factor, 'index': None, 'composite': np.nan, 'max_abs_corr': np.nan,
                        'status': 'unfilled'})
    return chosen, pd.DataFrame(log)


# ──────────────────────────────────────────────────────────────────────────────
# GAM, threshold, fitted pipeline
# ──────────────────────────────────────────────────────────────────────────────
def bounds_for(cols):
    return (np.array([dfeat.index_bounds(c)[0] for c in cols], dtype=float),
            np.array([dfeat.index_bounds(c)[1] for c in cols], dtype=float))


def scale_fixed(frame, cols, mins, maxs):
    X = frame[cols].to_numpy(dtype=float)
    return np.clip((X - mins) / (maxs - mins), 0.0, 1.0)


def gam_constraints(tr, cols):
    """pygam constraint per column: 'monotonic_dec' where low = dry (sign +1), 'monotonic_inc' where high = dry (-1).
    Signs are the WLC's (a priori, or learned on the TRAINING rows for the raw vegetation / land-surface indices)."""
    return ['monotonic_dec' if s > 0 else 'monotonic_inc' for s in _learned_signs(tr, cols)]


def fit_gam(Xn, y, gam_params, max_retries=3, max_iter=300, tol=1e-4, constraints=None):
    """Logistic GAM  logit(mu) = beta_0 + sum_i f_i(x_i)  (binomial response, logit link), penalised B-splines.

    The smoothing parameter ``lam`` is fixed (``gam_params['lam']``), not estimated.  If PIRLS diverges (near-complete
    separation) lam is raised tenfold and the fit retried, up to ``max_retries`` times.  Diagnostics of the fit that was
    kept are attached as ``gam.cadi_info`` (lam used, retries, iterations, convergence, effective df, separation flag).
    """
    from pygam import LogisticGAM, s
    params = dict(gam_params)
    for attempt in range(max_retries + 1):
        con = constraints or [None] * Xn.shape[1]
        terms = s(0, constraints=con[0], **params)
        for i in range(1, Xn.shape[1]):
            terms += s(i, constraints=con[i], **params)
        try:
            with contextlib.redirect_stdout(io.StringIO()):     # pygam prints 'did not converge'; it is recorded in
                gam = LogisticGAM(terms, max_iter=max_iter, tol=tol).fit(Xn, y)   # cadi_info['converged'] instead
        except Exception:                                    # pygam OptimizationError / singular systems
            if attempt == max_retries:
                raise
            params['lam'] = params.get('lam', 0.6) * 10
            continue
        gam.cadi_info = _gam_info(gam, Xn, y, params, attempt, tol)
        return gam


def _gam_info(gam, Xn, y, params, attempt, tol):
    """Fit diagnostics; each entry is best-effort so that a diagnostic can never turn a good fit into a failure."""
    info = {'lam': float(np.ravel(params.get('lam', 0.6))[0]), 'retries': attempt, 'n_samples': int(len(y)),
            'prevalence': float(np.mean(y))}

    def put(key, fn):
        try:
            info[key] = fn()
        except Exception:
            info[key] = np.nan

    diffs = getattr(gam, 'logs_', {}).get('diffs', [np.inf])
    info['n_iter'], info['converged'] = len(diffs), bool(diffs[-1] < tol)
    info['last_rel_change'] = float(diffs[-1])          # relative coefficient change at the last PIRLS step (tol = 1e-4)
    put('edof', lambda: float(gam.statistics_['edof']))
    put('max_abs_coef', lambda: float(np.max(np.abs(gam.coef_))))
    put('share_extreme_prob', lambda: float(np.mean((lambda p: (p < 1e-3) | (p > 1 - 1e-3))(gam.predict_proba(Xn)))))
    def mcfadden():                                          # pygam's own statistics_['pseudo_r2']['McFadden'] is wrong (0.83 vs 0.17 on a check fit)
        p = np.clip(gam.predict_proba(Xn), 1e-12, 1 - 1e-12)
        y1 = np.asarray(y, float)
        p0 = np.clip(y1.mean(), 1e-12, 1 - 1e-12)
        return float(1 - np.sum(y1 * np.log(p) + (1 - y1) * np.log(1 - p)) / (len(y1) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))))
    put('pseudo_r2_mcfadden', mcfadden)
    return info


def gam_spec(cfg=None):
    """Everything needed to reproduce the GAM, as an ordered mapping (also written to the report)."""
    import pygam
    cfg = cfg or PipelineConfig()
    gp = cfg.gam_params
    return {
        'model': 'logit(mu) = beta_0 + sum_i f_i(I_i)',
        'response': 'binomial (1 = drought-affected province-event, 0 = normal)',
        'link': 'logit',
        'inputs': 'one smooth per selected indicator (one per drought factor), no interactions',
        'scaling': ('fixed a-priori bounds per index type (percentile 0-100, z +-3, ...); no data enter the bounds'
                    if cfg.scaling == 'fixed' else 'min-max of the training rows only; held-out data clipped to [0, 1]'),
        'basis': 'penalised B-spline (P-spline), pygam basis="ps"',
        'basis_dimension': f"{gp.get('n_splines')} basis functions per smooth",
        'spline_degree': f"{gp.get('spline_order')} (B-spline order as defined by pygam)",
        'knots': 'evenly spaced between the minimum and maximum of the TRAINING inputs (pygam default); held-out values outside that range are extrapolated by the end basis functions',
        'penalty': 'second-derivative (curvature) penalty on each smooth, pygam penalties="auto"',
        'shape_constraint': ('each smooth monotone in the a-priori dry direction (non-increasing where low = dry, '
                             'non-decreasing where high = dry; the WLC signs, learned on the training rows for the raw '
                             'vegetation / land-surface indices)' if cfg.gam_monotone else 'none (unconstrained shapes)'),
        'smoothing_parameter': (f"fixed lam = {gp.get('lam')} for every smooth (not estimated); raised x10 and refitted "
                                'only if PIRLS diverges (near-complete separation)' if cfg.gam_lam_grid is None else
                                f'lam chosen from {tuple(cfg.gam_lam_grid)} on the training events by inner leave-one-event-out log-loss'),
        'estimation': f'penalised iteratively re-weighted least squares, max_iter={cfg.gam_max_iter}, tol={cfg.gam_tol}',
        'dispersion': 'fixed at 1 (binomial)',
        'software': f'pygam {pygam.__version__} (LogisticGAM)',
        'diagnostics': 'per fit: lam used, retries, PIRLS iterations, convergence, effective df, McFadden pseudo-R2, '
                       'near-separation share, maximum |coefficient|; out-of-sample Brier score and calibration are reported',
    }


def wlc_spec(cfg=None):
    """Everything needed to reproduce the weighted linear combination, as an ordered mapping (also written to the report)."""
    cfg = cfg or PipelineConfig()
    return {
        'model': 'CADI = sum_i w_i x_i, x_i the indicator scaled to [0, 1] and oriented so that 1 is its driest end; sum_i w_i = 1',
        'scaling': ('fixed a-priori bounds per index type (percentile 0-100, z +-3, ...); no data enter the bounds'
                    if cfg.scaling == 'fixed' else 'min-max of the training rows only; held-out data clipped to [0, 1]'),
        'orientation': 'a-priori dry direction for the anomaly and condition indices; learned on the training events for '
                       'the raw vegetation / land-surface indices (sign of the drought-minus-normal difference)',
        'weights': ('w_i = beta_i / sum_j |beta_j| (signed weights)' if cfg.wlc_signed else
                    'w_i = max(beta_i, 0) / sum_j max(beta_j, 0)') +
                   '; beta from an L2-penalised logistic regression of the label on the oriented indicators, fitted on the '
                   'training events only (equal weights if no usable coefficient)',
        'regularisation': (f'C = {cfg.wlc_C} (fixed)' if cfg.wlc_C_grid is None else
                           f'C chosen from {tuple(cfg.wlc_C_grid)} on the training events by inner leave-one-event-out log-loss'),
        'output': ('rank score s = sum_i w_i x_i, Platt-calibrated on the training rows of each fit: p = 1 / (1 + exp(-(a + b s))), '
                   'so every inner and outer model reports a probability on the same scale; the operating threshold is the Youden '
                   'threshold of the inner out-of-fold probabilities' if cfg.calibrate else
                   'rank score (in [0, 1] for non-negative weights), not a probability; the operating threshold is the Youden '
                   'threshold of the inner out-of-fold scores'),
    }


def threshold_spec(cfg=None):
    """The single operating-point rule, stated exactly."""
    cfg = cfg or PipelineConfig()
    if cfg.threshold_method == 'youden':
        return {'rule': "Youden's J: t* = argmax_t [sens(t) + spec(t) - 1]", 'constraints': 'none',
                'data': 'out-of-fold scores of the TRAINING events only (inner leave-one-event-out)'}
    return {'rule': (f't* = argmin_t [ {cfg.fn_cost} * FNR(t) + {cfg.fp_cost} * FPR(t) ], '
                     f'cost ratio FN:FP = {cfg.fn_cost}:{cfg.fp_cost}'),
            'constraints': f'sensitivity >= {cfg.sens_min} and specificity >= {cfg.spec_min}; if none is feasible, the threshold '
                           'that violates the constraints least',
            'data': 'out-of-fold scores of the TRAINING events only (inner leave-one-event-out)',
            'note': "equal costs and no constraints would reduce this to Youden's J"}


def choose_threshold(y, p, cfg, n_grid=200):
    """The operating point (see :func:`threshold_spec`).

    'youden' (default): maximum of sens + spec - 1.  'cost': lowest c_FN*FNR + c_FP*FPR among thresholds with sens >= sens_min and spec >= spec_min, else the
    threshold that violates the constraints least.  ``p`` must be scores that
    were NOT produced by a model that saw ``y`` (the caller passes inner out-of-fold scores)."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    ts_ = np.linspace(p.min(), p.max(), n_grid)
    pred = p[None, :] >= ts_[:, None]
    tp = (pred & y).sum(1)
    fn = (~pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    tn = (~pred & ~y).sum(1)
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    cost = cfg.fn_cost * (1 - sens) + cfg.fp_cost * (1 - spec)
    if cfg.threshold_method == 'youden':
        k = int(np.argmax(sens + spec - 1))
        return float(ts_[k]), True, pd.DataFrame({'threshold': ts_, 'sensitivity': sens, 'specificity': spec,
                                                  'cost': 1 - (sens + spec - 1)})
    ok = (sens >= cfg.sens_min) & (spec >= cfg.spec_min)
    if ok.any():
        k = np.where(ok)[0][np.argmin(cost[ok])]
        feasible = True
    else:
        viol = np.maximum(np.maximum(cfg.sens_min - sens, 0), np.maximum(cfg.spec_min - spec, 0))
        k = int(np.argmin(viol))
        feasible = False
    table = pd.DataFrame({'threshold': ts_, 'sensitivity': sens, 'specificity': spec, 'cost': cost})
    return float(ts_[k]), feasible, table


def _complete(frame, cols):
    return frame[cols].notna().all(axis=1)


def _bounds(tr, cols, cfg):
    if cfg.scaling == 'fixed':
        return bounds_for(cols)
    if cfg.scaling != 'train_minmax':
        raise ValueError(f'unknown scaling {cfg.scaling!r}')
    mins, maxs = tr[cols].min().to_numpy(dtype=float), tr[cols].max().to_numpy(dtype=float)
    return mins, np.where(maxs - mins > 1e-12, maxs, mins + 1.0)       # constant column -> avoid division by zero


def _log_loss_binary(y, p):
    """``sklearn.metrics.log_loss(y, p, labels=[0, 1])`` for a binary y and P(y = 1), without the input validation that
    made it the slowest step of the ablation (probabilities clipped to [eps, 1 - eps] as sklearn does)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    eps = np.finfo(p.dtype).eps
    p1, p0 = np.clip(p, eps, 1 - eps), np.clip(1.0 - p, eps, 1 - eps)
    return float(-np.mean(np.where(y == 1, np.log(p1), np.log(p0))))


def _select_lam(tr, cols, mins, maxs, cfg):
    """Smoothing parameter chosen on the training events only: inner leave-one-event-out log-loss."""
    best, best_loss = None, np.inf
    events = sorted(tr['event'].unique())
    for lam in cfg.gam_lam_grid:
        gp = {**cfg.gam_params, 'lam': lam}
        losses = []
        for e in events:
            a, b = tr[tr['event'] != e], tr[tr['event'] == e]
            if a['label'].nunique() < 2 or b['label'].nunique() < 2:
                continue
            try:
                con = gam_constraints(a, cols) if cfg.gam_monotone else None
                g = fit_gam(scale_fixed(a, cols, mins, maxs), a['label'].astype(int).to_numpy(), gp, 0, cfg.gam_max_iter,
                            cfg.gam_tol, con)
                losses.append(_log_loss_binary(b['label'].astype(int), g.predict_proba(scale_fixed(b, cols, mins, maxs))))
            except Exception:
                losses.append(np.inf)
        if losses and np.mean(losses) < best_loss:
            best, best_loss = lam, float(np.mean(losses))
    return best if best is not None else cfg.gam_params.get('lam', 0.6)


def _learned_signs(tr, cols):
    """Dry-direction signs (+1: high = healthy, -1: high = stressed) of ``cols``: fixed a priori for the anomalies and
    the other indices, learned from the TRAINING rows for the raw vegetation / land-surface indices (the direction of
    the difference between drought-affected and normal province-events)."""
    signs = np.array([dfeat.dry_sign(c) for c in cols], dtype=float)
    y = tr['label'].astype(int).to_numpy()
    for k, c in enumerate(cols):
        if dfeat.has_learned_direction(c) and len(np.unique(y)) == 2:
            x = tr[c].to_numpy(dtype=float)
            ok = ~np.isnan(x)
            if ok.sum() > 5 and len(np.unique(y[ok])) == 2:
                signs[k] = -1.0 if x[ok][y[ok] == 1].mean() > x[ok][y[ok] == 0].mean() else 1.0
    return signs


def _select_wlc_C(tr, cols, signs, mins, maxs, cfg):
    """L2 strength chosen on the training events only: inner leave-one-event-out log-loss of the logistic fit that gives
    the WLC weights."""
    from sklearn.linear_model import LogisticRegression

    X = scale_fixed(tr, cols, mins, maxs)                  # scaled and aligned once; the folds are row subsets of it
    X = np.where(signs > 0, 1.0 - X, X)
    y = tr['label'].astype(int).to_numpy()
    ev = tr['event'].to_numpy()

    best, best_loss = None, np.inf
    events = sorted(tr['event'].unique())
    for C in cfg.wlc_C_grid:
        losses = []
        for e in events:
            ia, ib = ev != e, ev == e
            if len(np.unique(y[ia])) < 2 or len(np.unique(y[ib])) < 2:
                continue
            try:
                m = LogisticRegression(C=C, max_iter=1000).fit(X[ia], y[ia])
                losses.append(_log_loss_binary(y[ib], m.predict_proba(X[ib])[:, 1]))
            except Exception:
                losses.append(np.inf)
        if losses and np.mean(losses) < best_loss:
            best, best_loss = C, float(np.mean(losses))
    return best if best is not None else cfg.wlc_C


def _platt(predict, Xtr, y, info):
    """Platt scaling of a rank score on the training rows it was fitted on: p = sigmoid(a + b * s).

    A rank score (WLC, PLS) has a different range in every fit, so a threshold placed on the inner out-of-fold scores
    does not transfer to the fold model (2 Dec run: thresholds 0.51-0.62, sensitivity 0.41).  The logistic map is
    monotone (b > 0), so it leaves every AUROC unchanged and only puts all fits on one probability scale.  If the
    slope is not positive (no signal on the training rows) the rank score is kept."""
    from sklearn.linear_model import LogisticRegression
    s = predict(Xtr).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(s, y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    if not np.isfinite(b) or b <= 0:
        info.update(calibration='none (slope <= 0)')
        return predict
    info.update(calibration='platt', platt_a=round(a, 4), platt_b=round(b, 4))
    return lambda X: 1.0 / (1.0 + np.exp(-(a + b * predict(X))))


def _fit_other_scorer(tr, cols, cfg, strict):
    """WLC / PLS / XGBoost on the same selected indicators.  Scaling, the dry-direction alignment, every weight and
    every hyperparameter are estimated from ``tr`` (the training rows) only.  Scores are ordered so that a higher score
    means drier.  WLC and PLS are rank scores, Platt-calibrated to probabilities on ``tr`` when ``cfg.calibrate``."""
    if tr['label'].nunique() < 2 or len(tr) < 10:
        if strict:
            raise RuntimeError(f'{cfg.index_kind} could not be fitted: only {len(tr)} complete training rows with '
                               f'{tr["label"].nunique()} class(es)')
        return None
    mins, maxs = _bounds(tr, cols, cfg)
    signs = _learned_signs(tr, cols)
    y = tr['label'].astype(int).to_numpy()

    def aligned(frame):
        X = scale_fixed(frame, cols, mins, maxs)
        return np.where(signs > 0, 1.0 - X, X)               # 1 = driest end of every indicator

    Xtr = aligned(tr)
    info = {'kind': cfg.index_kind, 'n_samples': int(len(y)), 'prevalence': float(y.mean())}
    try:
        if cfg.index_kind == 'wlc':
            from sklearn.linear_model import LogisticRegression
            C = _select_wlc_C(tr, cols, signs, mins, maxs, cfg) if cfg.wlc_C_grid else cfg.wlc_C
            coef = LogisticRegression(C=C, max_iter=1000).fit(Xtr, y).coef_[0]
            if cfg.wlc_signed:                                   # suppressors keep their negative weight
                w = coef / np.abs(coef).sum() if np.abs(coef).sum() > 0 else np.full(len(cols), 1.0 / len(cols))
            else:
                w = np.clip(coef, 0.0, None)
                w = w / w.sum() if w.sum() > 0 else np.full(len(cols), 1.0 / len(cols))    # no positive coefficient: equal weights
            info.update(weights=dict(zip(cols, np.round(w, 4))), raw_coef=dict(zip(cols, np.round(coef, 3))), C=float(C),
                        signs=dict(zip(cols, signs.tolist())))
            predict = lambda X: X @ w
        elif cfg.index_kind == 'pls':
            from sklearn.cross_decomposition import PLSRegression
            pls = PLSRegression(n_components=max(1, min(cfg.pls_components, len(cols))), scale=False).fit(Xtr, y)
            raw = pls.predict(Xtr).ravel()
            lo, hi = float(raw.min()), float(raw.max())
            info.update(n_components=int(pls.n_components), x_weights=pls.x_weights_.round(3).tolist())
            predict = lambda X: np.clip((pls.predict(X).ravel() - lo) / (hi - lo + 1e-12), 0.0, 1.0)
        elif cfg.index_kind == 'xgb':
            model = _tree_model(cfg).fit(Xtr, y)
            predict = lambda X: model.predict_proba(X)[:, 1]
        else:
            raise ValueError(f'unknown index_kind {cfg.index_kind!r}')
    except Exception as err:
        if strict:
            raise RuntimeError(f'{cfg.index_kind} could not be fitted: {type(err).__name__}: {err}') from err
        return None
    if cfg.calibrate and cfg.index_kind in ('wlc', 'pls'):
        predict = _platt(predict, Xtr, y, info)

    def score(frame):
        out = pd.Series(np.nan, index=frame.index)
        ok = _complete(frame, cols)
        if ok.any():
            out[ok] = predict(aligned(frame[ok]))
        return out
    score.gam, score.mins, score.maxs, score.kind, score.info = None, mins, maxs, cfg.index_kind, info
    return score


#: settings of PipelineConfig that change a fitted scorer (the selection settings act before it)
_SCORER_FIELDS = ('index_kind', 'wlc_C', 'wlc_C_grid', 'wlc_signed', 'calibrate', 'pls_components', 'tree_params',
                  'gam_params', 'gam_lam_grid', 'gam_monotone', 'gam_max_iter', 'gam_tol', 'scaling', 'seed')
_SCORER_CACHE = {}
SCORER_CACHE_SIZE = 20000


def _scorer_key(tr, cols, cfg):
    """Content key of a scorer fit: the exact training rows (index, event, label, indicator values), the indicators and
    every setting that enters the fit.  The same key always gives the same fitted scorer, so it is reused (the ablation
    variants and the inner threshold folds refit the same selection on the same rows many times)."""
    data = tr[['event', 'label'] + list(cols)]
    h = pd.util.hash_pandas_object(data, index=True).to_numpy()
    return (tuple(cols), tuple(repr(getattr(cfg, f)) for f in _SCORER_FIELDS), len(h),
            int(h.sum() & 0xFFFFFFFFFFFF), int((h * np.arange(1, len(h) + 1, dtype=np.uint64)).sum() & 0xFFFFFFFFFFFF))


def clear_scorer_cache():
    _SCORER_CACHE.clear()


def _fit_gam_scorer(train, cols, cfg, strict=False):
    """Return score(frame) fitted on `train` for fixed `cols` (NaN rows score NaN).

    Every parameter of the scorer (scaling bounds, smoothing parameter, spline coefficients) is estimated from
    ``train`` only, so the caller controls leakage by choosing what ``train`` contains.  Fits are memoised by content
    (:func:`_scorer_key`): a repeated fit returns the scorer already fitted on identical rows and settings."""
    tr = train[_complete(train, cols) & train['label'].notna()]
    key = _scorer_key(tr, cols, cfg)
    hit = _SCORER_CACHE.get(key)
    if hit is not None:
        return hit
    scorer = _fit_scorer_uncached(tr, train, cols, cfg, strict)
    if scorer is not None:
        if len(_SCORER_CACHE) >= SCORER_CACHE_SIZE:
            _SCORER_CACHE.clear()
        _SCORER_CACHE[key] = scorer
    return scorer


def _fit_scorer_uncached(tr, train, cols, cfg, strict):
    if cfg.index_kind != 'gam':
        return _fit_other_scorer(tr, cols, cfg, strict)
    if tr['label'].nunique() < 2 or len(tr) < 10:
        if strict:
            raise RuntimeError(f'GAM could not be fitted: only {len(tr)} complete training rows with '
                               f'{tr["label"].nunique()} class(es) for {cols} '
                               f'({int(train["label"].notna().sum())} labelled rows; missing values per index: '
                               f'{train[cols].isna().sum().to_dict()})')
        return None
    mins, maxs = _bounds(tr, cols, cfg)
    gp = dict(cfg.gam_params)
    if cfg.gam_lam_grid:
        gp['lam'] = _select_lam(tr, cols, mins, maxs, cfg)
    try:
        con = gam_constraints(tr, cols) if cfg.gam_monotone else None
        gam = fit_gam(scale_fixed(tr, cols, mins, maxs), tr['label'].astype(int).to_numpy(), gp, 3, cfg.gam_max_iter,
                      cfg.gam_tol, con)
    except Exception as err:
        if strict:
            raise RuntimeError(f'GAM could not be fitted: {type(err).__name__}: {err}') from err
        return None

    def score(frame):
        out = pd.Series(np.nan, index=frame.index)
        ok = _complete(frame, cols)
        if ok.any():
            out[ok] = gam.predict_proba(scale_fixed(frame[ok], cols, mins, maxs))
        return out
    score.gam, score.mins, score.maxs, score.kind, score.info = gam, mins, maxs, 'gam', gam.cadi_info
    return score


def inner_oof(train, fit_scorer):
    """Leave-one-event-out scores within the training events (used only to pick the threshold)."""
    oof = pd.Series(np.nan, index=train.index)
    for e in sorted(train['event'].unique()):
        inner_tr, inner_te = train[train['event'] != e], train[train['event'] == e]
        scorer = fit_scorer(inner_tr)
        if scorer is not None:
            oof[inner_te.index] = scorer(inner_te)
    return oof


@dataclass
class FittedPipeline:
    selected: list
    scorer: object
    threshold: float
    threshold_source: str
    threshold_feasible: bool
    threshold_table: pd.DataFrame
    score_df: pd.DataFrame
    selection_log: pd.DataFrame
    stats_df: pd.DataFrame
    pre_auc: pd.Series
    tfs: dict
    train_events: list
    stats: dict = None

    @property
    def gam(self):
        return self.scorer.gam

    @property
    def mins(self):
        return self.scorer.mins

    @property
    def maxs(self):
        return self.scorer.maxs

    def score(self, frame):
        return self.scorer(frame)

    def predict(self, frame):
        s = self.score(frame)
        return (s >= self.threshold).astype(float).where(s.notna())


def training_stats(ref, ts, cols, cfg=None, factor_fn=None):
    """The expensive, design-choice-independent part: screening, temporal AUC, event-grouped importance.

    Weights, rescaling, quantile cut, category rule, correlation limit and category assignment only act
    afterwards (:func:`fit_from_stats`), so the ablations reuse this once per fold.
    """
    cfg = cfg or PipelineConfig()
    ref = ref[ref['label'].notna()]
    ts = ts[ts['label'].notna()]
    cols = [c for c in cols if c in ref.columns and c in ts.columns]
    sf = _factor_fn_for(cfg, factor_fn)
    return {'stats_df': screen_indices(ref, cols, sf, cfg.seed),
            'pre_auc': temporal_auc(ts, cols, cfg.pre_range)[1],
            'tfs': tfs_importance(ts, cols, cfg, sf), 'cols': cols}


def fit_from_stats(ref, stats, cfg=None, factor_fn=None, with_threshold=True):
    """Composite score -> selection -> GAM -> threshold, from precomputed training statistics."""
    cfg = cfg or PipelineConfig()
    ref = ref[ref['label'].notna()].copy()
    cols = stats['cols']
    score_df = score_indices(cols, stats['stats_df'], stats['pre_auc'], stats['tfs']['selected'], cfg, factor_fn)
    selected, log = select_indices(score_df, ref, cfg)
    if not selected:
        raise RuntimeError('no index could be selected on the training events')
    scorer = _fit_gam_scorer(ref, selected, cfg, strict=True)
    thr, feas, table, source = np.nan, False, pd.DataFrame(), 'not_computed'
    if with_threshold:
        oof = inner_oof(ref, lambda t: _fit_gam_scorer(t, selected, cfg))
        ok = oof.notna() & ref['label'].notna()
        if ok.sum() >= 20 and ref.loc[ok, 'label'].nunique() == 2:
            thr, feas, table = choose_threshold(ref.loc[ok, 'label'], oof[ok], cfg)
            source = 'inner_leave_one_event_out'
        else:                                                # one training event: nothing to hold out
            sc = scorer(ref)
            ok = sc.notna()
            thr, feas, table = choose_threshold(ref.loc[ok, 'label'], sc[ok], cfg)
            source = 'in_sample'
    return FittedPipeline(selected, scorer, thr, source, feas, table, score_df, log, stats['stats_df'],
                          stats['pre_auc'], stats['tfs'], sorted(ref['event'].unique()), stats)


def fit_pipeline(ref, ts, cols, cfg=None, factor_fn=None):
    """Fit the whole label-dependent chain on exactly the rows given (see module docstring)."""
    cfg = cfg or PipelineConfig()
    stats = training_stats(ref, ts, cols, cfg, factor_fn)
    return fit_from_stats(ref, stats, cfg, factor_fn)


# ──────────────────────────────────────────────────────────────────────────────
# Baselines evaluated under the same protocol
# ──────────────────────────────────────────────────────────────────────────────
def _frequency_scorer(train, alpha=1.0):
    t = train[train['label'].notna()]
    prev = t['label'].mean()
    g = t.groupby('province')['label'].agg(['sum', 'count'])
    prob = (g['sum'] + alpha * prev) / (g['count'] + alpha)

    def score(frame):
        return frame['province'].map(prob).fillna(prev).astype(float)
    return score


#: stand-alone drought indices benchmarked against CADI under the same protocol (same labels, windows, folds and metrics):
#: SPI-3 (rainfall), SPEI-3 (climatic water balance), VHI (vegetation health) and PDSI
#: (TerraClimate, a supplementary extraction: Module00 Section 12), and SVTR (Standardized Vegetation-Temperature Ratio,
#: NDVI / LST z-scored per province and calendar month; the Philippine index used by SARAi / PhilSA; added 9 Dec 2026, Space;
#: ``indicators.expansion_indices``).  Each is scored as is, never combined or re-weighted.
BENCHMARK_INDICES = ('SPI_3', 'SPEI_3', 'VHI', 'PDSI', 'SVTR')
#: EDDI-3 left the benchmark set on 4 Dec 2026 (the paper's external benchmarks are SPI, SPEI, VHI and PDSI); the EDDI
#: indicators remain CADI candidates.  Pass ``benchmarks=`` to ``run_scheme`` to score another set.
#: benchmark-only indices that are not candidates and so have no factor in common.factors
BENCHMARK_GROUP = {'PDSI': 'Water balance (TerraClimate PDSI)', 'SVTR': 'Vegetation-temperature (SVTR)'}


def _single_index_scorer(col):
    mins, maxs = bounds_for([col])
    sign = dfeat.dry_sign(col)

    def fit(train):
        def score(frame):
            x = np.clip((frame[col].to_numpy(dtype=float) - mins[0]) / (maxs[0] - mins[0]), 0, 1)
            return pd.Series(1 - x if sign > 0 else x, index=frame.index)      # high score = drier
        return score
    return fit


def _equal_weight_scorer(cols):
    mins, maxs = bounds_for(cols)

    def fit(train):
        signs = _learned_signs(train[train['label'].notna()], cols)

        def score(frame):
            X = scale_fixed(frame, cols, mins, maxs)
            X = np.where(signs > 0, 1 - X, X)
            out = pd.Series(X.mean(axis=1), index=frame.index)
            return out.where(_complete(frame, cols))
        return score
    return fit


def _calibrated(fit_scorer, train, cfg):
    """(scorer fitted on all of train, threshold from inner leave-one-event-out scores)."""
    scorer = fit_scorer(train)
    oof = inner_oof(train, fit_scorer)
    ok = oof.notna() & train['label'].notna()
    if ok.sum() >= 20 and train.loc[ok, 'label'].nunique() == 2:
        thr, _, _ = choose_threshold(train.loc[ok, 'label'], oof[ok], cfg)
    else:
        sc = scorer(train)
        ok = sc.notna() & train['label'].notna()
        thr, _, _ = choose_threshold(train.loc[ok, 'label'], sc[ok], cfg)
    return scorer, thr


# ──────────────────────────────────────────────────────────────────────────────
# Fold schemes
# ──────────────────────────────────────────────────────────────────────────────
def loeo_folds(events):
    ev = sorted(events)
    return [{'name': f'LOEO-{e}', 'test_event': e, 'train_events': [x for x in ev if x != e]} for e in ev]


def forward_folds(events, test_events):
    """Train on every event before the test event (no future information)."""
    ev = sorted(events)
    return [{'name': f'FWD-{e}', 'test_event': e, 'train_events': [x for x in ev if x < e]}
            for e in sorted(test_events) if any(x < e for x in ev)]


def block_folds(events, province_groups, groups=None):
    """Hold out an event AND a block of provinces; the block is also removed from every training event."""
    pg = pd.Series(province_groups)
    groups = groups or sorted(pg.dropna().unique())
    folds = []
    for e in sorted(events):
        for g in groups:
            folds.append({'name': f'BLOCK-{e}-{g}', 'test_event': e,
                          'train_events': [x for x in sorted(events) if x != e],
                          'test_provinces': pg[pg == g].index.tolist(),
                          'block': g})
    return folds


def island_groups(province_region):
    """province -> Luzon / Visayas / Mindanao from the report's region codes (unknown -> NaN)."""
    return province_region.map(REGION_TO_ISLAND)


def run_scheme(ref, ts, cols, folds, cfg=None, factor_fn=None, baselines=True, verbose=True, benchmarks=BENCHMARK_INDICES):
    """Fit and score every fold; returns predictions (long format) plus per-fold diagnostics.

    With ``baselines=True`` every fold also scores the reference models on the same held-out province-events: province
    frequency, the equal-weight composite of the fold's selected indicators, and each stand-alone benchmark index in
    ``benchmarks`` that is a column of ``ref`` (it need not be a candidate, e.g. PDSI).  A benchmark has no fitted
    parameters (fixed bounds, a-priori dry direction); only its operating threshold is chosen on the training events."""
    cfg = cfg or PipelineConfig()
    preds, infos, pipes = [], [], {}
    for fold in folds:
        te_prov = fold.get('test_provinces')
        tr_ref = ref[ref['event'].isin(fold['train_events'])]
        tr_ts = ts[ts['event'].isin(fold['train_events'])]
        te_ref = ref[ref['event'] == fold['test_event']]
        if te_prov is not None:
            tr_ref, tr_ts = tr_ref[~tr_ref['province'].isin(te_prov)], tr_ts[~tr_ts['province'].isin(te_prov)]
            te_ref = te_ref[te_ref['province'].isin(te_prov)]
        te_ref = te_ref[te_ref['label'].notna()]
        if te_ref.empty or te_ref['label'].nunique() < 1:
            continue
        try:
            pipe = fit_pipeline(tr_ref, tr_ts, cols, cfg, factor_fn)
        except RuntimeError as err:
            infos.append({'fold': fold['name'], 'test_event': fold['test_event'], 'selected': [],
                          'threshold': np.nan, 'threshold_source': 'failed', 'threshold_feasible': False,
                          'n_train': int(len(tr_ref)), 'n_test': int(len(te_ref)), 'error': str(err),
                          'selection_log': pd.DataFrame()})
            if verbose:
                print(f"  {fold['name']}: FAILED ({err})")
            continue
        pipes[fold['name']] = pipe
        models = {'CADI': (pipe.score(te_ref), pipe.threshold)}
        if baselines:
            tr_l = tr_ref[tr_ref['label'].notna()]
            sc, thr = _calibrated(lambda t: _frequency_scorer(t), tr_l, cfg)
            models['province_frequency'] = (sc(te_ref), thr)
            sc, thr = _calibrated(_equal_weight_scorer(pipe.selected), tr_l, cfg)
            models['equal_weight'] = (sc(te_ref), thr)
            for single in (b for b in benchmarks if b in ref.columns):
                if tr_l[single].notna().sum() < 20 or tr_l.loc[tr_l[single].notna(), 'label'].nunique() < 2:
                    # too few training values to place a threshold (e.g. a source that does not cover these events):
                    # the rows are kept with a NaN score so the gap shows in scored_summary / scored_by_event
                    models[single] = (pd.Series(np.nan, index=te_ref.index), np.nan)
                    continue
                sc, thr = _calibrated(_single_index_scorer(single), tr_l, cfg)
                models[single] = (sc(te_ref), thr)
        for name, (score, thr) in models.items():
            preds.append(pd.DataFrame({
                'fold': fold['name'], 'model': name, 'event': te_ref['event'].to_numpy(),
                'province': te_ref['province'].to_numpy(), 'label': te_ref['label'].to_numpy(),
                'score': score.to_numpy(), 'threshold': thr,
                'pred': np.where(np.isnan(score.to_numpy()), np.nan, (score.to_numpy() >= thr).astype(float))}))
        infos.append({'fold': fold['name'], 'test_event': fold['test_event'], 'selected': pipe.selected,
                      'threshold': pipe.threshold, 'threshold_source': pipe.threshold_source,
                      'threshold_feasible': pipe.threshold_feasible, 'n_train': int(len(tr_ref)),
                      'n_test': int(len(te_ref)), 'selection_log': pipe.selection_log,
                      'gam': dict(pipe.scorer.info), 'scaling_mins': pipe.mins.tolist(), 'scaling_maxs': pipe.maxs.tolist()})
        if verbose:
            print(f"  {fold['name']}: selected {pipe.selected} | thr={pipe.threshold:.3f} ({pipe.threshold_source})")
    out = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return {'preds': out, 'folds': infos, 'pipelines': pipes}


def switch_index_kind(result, ref, folds, cfg, factor_fn=None):
    """The same scheme result with the selected indicators combined by another index (``cfg.index_kind``).

    The selection does not depend on how the indicators are combined, so the cached per-fold statistics are reused: only
    the index, its operating threshold and the CADI predictions are refitted (training events only); the baselines are
    carried over unchanged."""
    from dataclasses import replace as _replace  # noqa: F401  (cfg is passed in already replaced)
    keep = result['preds'][result['preds']['model'] != 'CADI'] if len(result['preds']) else result['preds']
    preds, infos, pipes = [], [], {}
    by_name = {f['fold']: f for f in result['folds']}
    for fold in folds:
        old = result['pipelines'].get(fold['name'])
        if old is None:
            if fold['name'] in by_name:
                infos.append(by_name[fold['name']])
            continue
        tr = ref[ref['event'].isin(fold['train_events'])]
        te = ref[(ref['event'] == fold['test_event']) & ref['label'].notna()]
        if fold.get('test_provinces') is not None:
            tr, te = tr[~tr['province'].isin(fold['test_provinces'])], te[te['province'].isin(fold['test_provinces'])]
        pipe = fit_from_stats(tr, old.stats, cfg, factor_fn)
        pipes[fold['name']] = pipe
        sc = pipe.score(te)
        preds.append(pd.DataFrame({'fold': fold['name'], 'model': 'CADI', 'event': te['event'].to_numpy(),
                                   'province': te['province'].to_numpy(), 'label': te['label'].to_numpy(),
                                   'score': sc.to_numpy(), 'threshold': pipe.threshold,
                                   'pred': np.where(sc.isna(), np.nan, (sc >= pipe.threshold).astype(float))}))
        info = dict(by_name.get(fold['name'], {}))
        info.update({'fold': fold['name'], 'selected': pipe.selected, 'threshold': pipe.threshold,
                     'threshold_source': pipe.threshold_source, 'threshold_feasible': pipe.threshold_feasible,
                     'gam': dict(pipe.scorer.info), 'scaling_mins': pipe.mins.tolist(), 'scaling_maxs': pipe.maxs.tolist(),
                     'selection_log': pipe.selection_log})
        infos.append(info)
    out = pd.concat([keep] + preds, ignore_index=True) if preds else keep
    return {'preds': out, 'folds': infos, 'pipelines': pipes}


def gam_diagnostics(res):
    """One row per fitted fold: selection, GAM fit diagnostics and the scaling bounds that were used."""
    rows = []
    for f in res['folds']:
        if 'gam' not in f or f['gam'].get('kind', 'gam') != 'gam':
            continue
        rows.append({'fold': f['fold'], 'n_train': f['n_train'], 'selected': ', '.join(f['selected']), **f['gam'],
                     'threshold': f['threshold'], 'threshold_source': f['threshold_source'],
                     'threshold_feasible': f['threshold_feasible']})
    return pd.DataFrame(rows)


def leaky_reference(ref, ts, cols, cfg=None, factor_fn=None):
    """The previous workflow: selection, GAM and threshold all on every event, scored on the same rows.
    Exists only to quantify how optimistic that number was."""
    cfg = cfg or PipelineConfig()
    r = ref[ref['label'].notna()]
    pipe = fit_pipeline(r, ts, cols, cfg, factor_fn)
    s = pipe.score(r)
    ok = s.notna()
    thr, _, _ = choose_threshold(r.loc[ok, 'label'], s[ok], cfg)
    pred = np.where(s.notna(), (s >= thr).astype(float), np.nan)
    return pd.DataFrame({'fold': 'in-sample', 'model': 'CADI_in_sample', 'event': r['event'].to_numpy(),
                         'province': r['province'].to_numpy(), 'label': r['label'].to_numpy(),
                         'score': s.to_numpy(), 'threshold': thr, 'pred': pred}), pipe


# ──────────────────────────────────────────────────────────────────────────────
# Metrics and cluster-bootstrap uncertainty
# ──────────────────────────────────────────────────────────────────────────────
METRICS = ('auroc', 'pr_auc', 'sensitivity', 'specificity', 'precision', 'f1', 'balanced_accuracy', 'mcc', 'brier')


def _auroc(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _pr_auc(y, s):
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind='mergesort')
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def classification_metrics(y, score, pred, probability=True):
    """All pooled metrics for one set of predictions (rows with a NaN score must be dropped by the caller)."""
    y = np.asarray(y, dtype=float).astype(int)
    score, pred = np.asarray(score, dtype=float), np.asarray(pred, dtype=float).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {'auroc': _auroc(y, score), 'pr_auc': _pr_auc(y, score), 'sensitivity': sens, 'specificity': spec,
            'precision': prec, 'f1': f1,
            'balanced_accuracy': np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan,
            'mcc': (tp * tn - fp * fn) / den if den else np.nan,
            'brier': float(np.mean((score - y) ** 2)) if probability else np.nan,
            'prevalence': float(y.mean()), 'n': int(len(y)), 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}


def _valid(preds):
    return preds[preds['score'].notna() & preds['label'].notna()]


_NO_PREDICTIONS = ('no scored province-events to evaluate: every fold failed or produced NaN scores. Print '
                   "[f['error'] for f in res['folds'] if 'error' in f] (and the fold lines above) for the reason.")


def cluster_bootstrap(preds, cluster='province', n_boot=2000, seed=0, alpha=0.05, probability=True):
    """Percentile CIs from resampling whole clusters (all events of a province move together)."""
    p = _valid(preds).reset_index(drop=True)
    if p.empty:
        raise ValueError(_NO_PREDICTIONS + f" (rows given: {len(preds)}, with a score: {int(preds['score'].notna().sum())}, "
                                           f"with a label: {int(preds['label'].notna().sum())})")
    est = classification_metrics(p['label'], p['score'], p['pred'], probability)
    codes, uniq = pd.factorize(p[cluster])
    idx = [np.where(codes == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    y, s, pr = p['label'].to_numpy(), p['score'].to_numpy(), p['pred'].to_numpy()
    draws = []
    for _ in range(n_boot):
        take = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        draws.append(classification_metrics(y[take], s[take], pr[take], probability))
    d = pd.DataFrame(draws)
    rows = []
    for m in METRICS:
        v = d[m].dropna()
        rows.append({'metric': m, 'estimate': est[m],
                     'ci_low': v.quantile(alpha / 2) if len(v) > 20 else np.nan,
                     'ci_high': v.quantile(1 - alpha / 2) if len(v) > 20 else np.nan,
                     'n_boot_valid': int(len(v))})
    out = pd.DataFrame(rows)
    out.attrs.update({'n': est['n'], 'prevalence': est['prevalence'], 'clusters': int(len(uniq))})
    return out


def bootstrap_difference(preds_a, preds_b, metric='auroc', cluster='province', n_boot=2000, seed=0,
                         probability=(True, True)):
    """Paired cluster bootstrap of metric(A) - metric(B) on the province-events both models scored."""
    a = _valid(preds_a)[['province', 'event', 'label', 'score', 'pred']]
    b = _valid(preds_b)[['province', 'event', 'score', 'pred']]
    m = a.merge(b, on=['province', 'event'], suffixes=('_a', '_b')).reset_index(drop=True)
    if m.empty:                                              # a model that scored nothing has no difference to report
        return {'metric': metric, 'difference': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'n': 0}
    codes, uniq = pd.factorize(m[cluster])
    idx = [np.where(codes == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    fa = lambda t: classification_metrics(m['label'].to_numpy()[t], m['score_a'].to_numpy()[t],
                                          m['pred_a'].to_numpy()[t], probability[0])[metric]
    fb = lambda t: classification_metrics(m['label'].to_numpy()[t], m['score_b'].to_numpy()[t],
                                          m['pred_b'].to_numpy()[t], probability[1])[metric]
    full = np.arange(len(m))
    diffs = []
    for _ in range(n_boot):
        take = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        diffs.append(fa(take) - fb(take))
    diffs = np.array(diffs)
    diffs = diffs[~np.isnan(diffs)]
    return {'metric': metric, 'difference': fa(full) - fb(full), 'ci_low': np.quantile(diffs, 0.025),
            'ci_high': np.quantile(diffs, 0.975), 'n': int(len(m))}


def design_effect(preds, cluster='province'):
    """Intra-cluster correlation of the residuals (y - score) and the implied effective sample size."""
    p = _valid(preds)
    r = (p['label'] - p['score']).to_numpy()
    g = pd.factorize(p[cluster])[0]
    n, k = len(r), g.max() + 1
    sizes = np.bincount(g)
    means = np.bincount(g, weights=r) / sizes
    grand = r.mean()
    ssb = (sizes * (means - grand) ** 2).sum()
    ssw = ((r - means[g]) ** 2).sum()
    msb, msw = ssb / max(k - 1, 1), ssw / max(n - k, 1)
    m0 = (n - (sizes ** 2).sum() / n) / max(k - 1, 1)
    rho = max((msb - msw) / (msb + (m0 - 1) * msw), 0.0) if msb + (m0 - 1) * msw > 0 else 0.0
    deff = 1 + (n / k - 1) * rho
    return {'n': int(n), 'clusters': int(k), 'icc': float(rho), 'design_effect': float(deff),
            'effective_n': float(n / deff)}


def per_event_metrics(preds, model, n_boot=500, seed=0, probability=True):
    """Metrics per held-out event, with province-cluster bootstrap CIs for AUROC and balanced accuracy."""
    rows = []
    for e, g in preds[preds['model'] == model].groupby('event'):
        if _valid(g).empty:                                  # nothing scored in this event (see scored_by_event)
            continue
        bs = cluster_bootstrap(g, n_boot=n_boot, seed=seed, probability=probability).set_index('metric')
        m = classification_metrics(_valid(g)['label'], _valid(g)['score'], _valid(g)['pred'], probability)
        rows.append({'event': e, **{k: m[k] for k in ('n', 'prevalence', 'auroc', 'pr_auc', 'sensitivity',
                                                      'specificity', 'balanced_accuracy', 'mcc')},
                     'auroc_lo': bs.loc['auroc', 'ci_low'], 'auroc_hi': bs.loc['auroc', 'ci_high'],
                     'ba_lo': bs.loc['balanced_accuracy', 'ci_low'], 'ba_hi': bs.loc['balanced_accuracy', 'ci_high']})
    return pd.DataFrame(rows)


def drift_reference(frame, cols):
    """Distribution of the selected indicators over the training province-events (reference for monitoring new events)."""
    out = {}
    for c in cols:
        v = frame[c].dropna().to_numpy(dtype=float)
        out[c] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1)), 'p01': float(np.quantile(v, 0.01)),
                  'p99': float(np.quantile(v, 0.99)), 'n': int(len(v))}
    return out


def drift_check(frame, reference, z_limit=3.0):
    """Compare the indicators of a new event with the training reference; flags a mean shift beyond ``z_limit`` standard
    errors, or more than 5 % of provinces outside the training 1st-99th percentile range (inputs the GAM never saw)."""
    rows = []
    for c, ref in reference.items():
        v = frame[c].dropna().to_numpy(dtype=float) if c in frame else np.array([])
        if not len(v):
            rows.append({'indicator': c, 'status': 'MISSING'})
            continue
        z = (v.mean() - ref['mean']) / (ref['std'] / np.sqrt(len(v)) if ref['std'] > 0 else np.nan)
        outside = float(np.mean((v < ref['p01']) | (v > ref['p99'])))
        rows.append({'indicator': c, 'new_mean': float(v.mean()), 'train_mean': ref['mean'], 'z_shift': float(z),
                     'share_outside_p01_p99': outside, 'status': 'DRIFT' if abs(z) > z_limit or outside > 0.05 else 'ok'})
    return pd.DataFrame(rows)


def pilot_candidate(ref, ts, new_col, selected, cfg=None):
    """Screen ONE candidate indicator before adding it to the pool: pre-event AUROC (temporal), |Cohen's d| and the largest
    |Spearman| with the selected indicators.  Rule: add only if AUROC >= 0.60 and max |Spearman| < ``cfg.corr_max``."""
    cfg = cfg or PipelineConfig()
    cols = [new_col] + list(selected)
    stats_df = screen_indices(ref, [new_col])
    auc = temporal_auc(ts, [new_col], cfg.pre_range)[1]
    corr = ref[cols].corr(method='spearman')[new_col].drop(new_col).abs()
    max_corr = float(corr.max()) if len(corr) else np.nan
    pre_auc = float(auc.get(new_col, np.nan))
    keep = bool(pre_auc >= 0.60 and max_corr < cfg.corr_max)
    return {'candidate': new_col, 'pre_auc': pre_auc,
            'abs_cohens_d': float(stats_df['abs_cohens_d'].iloc[0]) if len(stats_df) else np.nan,
            'max_abs_spearman': max_corr, 'most_correlated_with': str(corr.idxmax()) if len(corr) else '',
            'verdict': 'add' if keep else 'skip'}


def scored_summary(result):
    """Per model: rows evaluated, rows with a score, and the share of NaN scores (where a model silently scored nothing)."""
    p = result['preds']
    if p.empty:
        return pd.DataFrame(columns=['rows', 'scored', 'share_nan'])
    g = p.groupby('model')['score']
    return pd.DataFrame({'rows': g.size(), 'scored': g.count(), 'share_nan': 1 - g.count() / g.size()})


def macro_event_auroc(preds, model='CADI'):
    """Mean of the per-event AUROCs: every event ranks only its own provinces, so differences in prevalence or in the
    calibration of the fold models between events (which the pooled AUROC mixes in) cannot help or hurt it."""
    g = preds[(preds['model'] == model) & preds['score'].notna() & preds['label'].notna()]
    vals = [roc_auc_score(d['label'], d['score']) for _, d in g.groupby('event') if d['label'].nunique() == 2]
    return float(np.mean(vals)) if vals else np.nan


def scored_by_event(result):
    """Share of each held-out event's province-events that received a score, per model (NaN = an index was missing)."""
    p = result['preds']
    if p.empty:
        return pd.DataFrame()
    return (p.assign(scored=p['score'].notna()).pivot_table(index='event', columns='model', values='scored', aggfunc='mean'))


def validation_report(result, n_boot=2000, seed=0):
    """Pooled out-of-sample report for every model of one scheme.

    A model that scored no province-event (e.g. a baseline whose input index is missing) is listed under
    ``skipped`` instead of stopping the report; CADI itself having no scores is an error."""
    preds = result['preds']
    errs = [f"{f['fold']}: {f['error']}" for f in result['folds'] if 'error' in f]
    detail = ('\nFold errors:\n  ' + '\n  '.join(errs)) if errs else ''
    if preds.empty or not preds[preds['model'] == 'CADI']['score'].notna().any():
        raise ValueError(_NO_PREDICTIONS + detail + ('\nScored rows per model:\n' + scored_summary(result).to_string()
                                                    if not preds.empty else ''))
    prob_models = {'CADI', 'province_frequency', 'CADI_in_sample'}
    pooled, des, skipped, skip_reasons = {}, {}, [], {}
    for model, g in preds.groupby('model'):
        if not _valid(g).shape[0]:
            skipped.append(model)
            continue
        try:
            pooled[model] = cluster_bootstrap(g, n_boot=n_boot, seed=seed, probability=model in prob_models)
            des[model] = design_effect(g)
        except ValueError as err:                            # one model's problem must not stop the report
            pooled.pop(model, None)
            skipped.append(model)
            skip_reasons[model] = str(err)
            continue
    tab = pd.concat({m: t.set_index('metric')[['estimate', 'ci_low', 'ci_high']] for m, t in pooled.items()})
    return {'pooled': tab, 'design_effect': pd.DataFrame(des).T, 'skipped': skipped, 'skip_reasons': skip_reasons, 'scored': scored_summary(result),
            'per_event': {m: per_event_metrics(preds, m, probability=(m in prob_models)) for m in pooled},
            'selection_stability': selection_stability(result['folds'])}


def factor_coverage(folds):
    """Which drought factors the selected indicators represent: share of folds with at least one indicator of the factor
    and the mean number of indicators per fold (factors are reported, not constrained, under S2)."""
    fitted = [f for f in folds if f.get('selected')]
    n = max(len(fitted), 1)
    rows = []
    for fac in factors.FACTOR_ORDER:
        counts = [sum(factors.factor_of(i) == fac for i in f['selected']) for f in fitted]
        rows.append({'factor': fac, 'share_of_folds': float(np.mean([c > 0 for c in counts])) if counts else 0.0,
                     'mean_indicators': float(np.sum(counts) / n),
                     'indicators': ', '.join(sorted({i for f in fitted for i in f['selected'] if factors.factor_of(i) == fac}))})
    return pd.DataFrame(rows)


def selection_stability(folds):
    """How often each index was chosen across folds (a stable selection is evidence against overfitting)."""
    rows = [{'fold': f['fold'], 'index': i, 'factor': factors.factor_of(i)} for f in folds for i in f['selected']]
    if not rows:
        return pd.DataFrame(columns=['index', 'factor', 'n_folds', 'share'])
    d = pd.DataFrame(rows)
    out = d.groupby(['factor', 'index']).size().rename('n_folds').reset_index()
    out['share'] = out['n_folds'] / len(folds)
    return out.sort_values(['factor', 'n_folds'], ascending=[True, False]).reset_index(drop=True)


def benchmark_table(result, models=None, reference='CADI', n_boot=2000, seed=0):
    """One row per model of a scheme: pooled AUROC with its province-cluster 95 % CI, macro-event AUROC, the paired
    difference ``reference`` minus model (same province-events, same resamples) and the AUROC of every held-out event.

    ``models`` defaults to the reference followed by the benchmark indices (``BENCHMARK_INDICES``) that were scored;
    a model with no scored province-event is reported with n_scored = 0 and NaN metrics instead of being dropped."""
    preds = result['preds']
    if models is None:
        models = [reference] + [b for b in BENCHMARK_INDICES if b in set(preds['model'])]
    ref_p = preds[preds['model'] == reference]
    events = sorted(preds['event'].unique())
    rows = []
    for m in models:
        g = preds[preds['model'] == m]
        v = _valid(g)
        row = {'model': m, 'factor': 'composite' if m == reference else BENCHMARK_GROUP.get(m, factors.factor_of(m)),
               'n_scored': int(len(v)), 'n_rows': int(len(g))}
        if len(v) and v['label'].nunique() == 2:
            ci = cluster_bootstrap(g, n_boot=n_boot, seed=seed, probability=False).set_index('metric')
            row.update({'auroc': ci.loc['auroc', 'estimate'], 'auroc_lo': ci.loc['auroc', 'ci_low'],
                        'auroc_hi': ci.loc['auroc', 'ci_high'], 'macro_event_auroc': macro_event_auroc(preds, m),
                        'balanced_accuracy': ci.loc['balanced_accuracy', 'estimate'], 'mcc': ci.loc['mcc', 'estimate']})
        else:
            row.update({k: np.nan for k in ('auroc', 'auroc_lo', 'auroc_hi', 'macro_event_auroc', 'balanced_accuracy', 'mcc')})
        if m != reference and len(v):
            d = bootstrap_difference(ref_p, g, metric='auroc', n_boot=n_boot, seed=seed, probability=(True, False))
            row.update({f'{reference}_minus_auroc': d['difference'], 'diff_lo': d['ci_low'], 'diff_hi': d['ci_high'],
                        'n_paired': d['n']})
        else:
            row.update({f'{reference}_minus_auroc': np.nan, 'diff_lo': np.nan, 'diff_hi': np.nan, 'n_paired': np.nan})
        for e in events:
            ge = v[v['event'] == e]
            row[f'auroc_{e}'] = _auroc(ge['label'].to_numpy(), ge['score'].to_numpy()) if len(ge) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
