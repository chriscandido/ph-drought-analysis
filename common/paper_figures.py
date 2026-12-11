"""Publication figures for the CADI paper, drawn from the objects Module01 already holds (no new analysis).

Every figure is drawn at print size: ``FULL_WIDTH`` inches wide (insert it at ``\\textwidth``, about 190 mm), with fonts of
16-21 pt, so the text prints at roughly 9-12 pt.  The figures of ``report/`` are 17-22 in wide with 12-16 pt text, which
shrinks to 4-6 pt on the page; these are the ones to put in the paper.  Each figure is written as 300 dpi PNG and as
vector PDF into ``FIG_DIR`` (Module01 sets it to ``PAPER_FIG_DIR``), and ``write_captions`` lists them with draft captions.

The functions take plain tables, so they can be re-run from the saved CSV / parquet outputs as well as inside Module01:

    labels / events          ``labels_tbl``, ``events_tbl``                 -> study area and events
    benchmark table          ``vm.benchmark_table(loeo)``                    -> AUROC of CADI and the stand-alone indices
    predictions              ``loeo['preds']``                               -> ROC curves, confusion matrix
    selection stability      ``rep_loeo['selection_stability']``            -> which indicators were chosen
    fitted index             the operational pipeline (GAM or WLC)           -> partial effects / weights
    province-event table     ``df_ref`` with the out-of-sample CADI          -> maps
"""
import contextlib
import os
import re
import traceback

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import factors, plotstyle as ps

#: font sizes (points) of the paper figures; the figures are FULL_WIDTH inches wide
FS = {'small': 15, 'tick': 16, 'label': 18, 'title': 19, 'suptitle': 21, 'annot': 15, 'legend': 15}
FULL_WIDTH = 13.0
DPI = 300
FIG_DIR = None          # set by Module01 (PAPER_FIG_DIR); `save` writes there
_SAVED = []             # (file stem, caption) of every figure written in this session

MODEL_LABELS = {'CADI': 'CADI', 'SPI_3': 'SPI-3', 'SPEI_3': 'SPEI-3', 'EDDI_3': 'EDDI-3', 'VHI': 'VHI', 'PDSI': 'PDSI', 'SVTR': 'SVTR',
                'province_frequency': 'Province frequency', 'equal_weight': 'Equal-weight composite'}
#: reported class / detection outcome colours (same as the report figures)
CLASS_COLORS = {1: ps.DROUGHT, 0: ps.NORMAL}
EXCLUDED, NOT_ANALYSED, NOT_SCORED = ps.EXCLUDED, '#FFFFFF', ps.NOT_SCORED
#: legend text of the province states that are neither a reported class nor a CADI class
EXCLUDED_LABEL = 'Minor damage, below the cut-off (excluded)'
NOT_ANALYSED_LABEL = 'Not analysed (cropland share < 0.5)'
NOT_SCORED_LABEL = 'Labelled, CADI not computed (missing indicator)'


# ── style ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def style():
    """Large, print-size fonts for everything drawn inside the block, including the shared report helpers
    (``plotstyle.FS`` is raised for the duration and restored afterwards)."""
    old_fs = dict(ps.FS)
    ps.FS.update({k: FS[k] for k in ps.FS if k in FS})
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
          'font.size': FS['tick'], 'axes.titlesize': FS['title'], 'axes.labelsize': FS['label'],
          'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'], 'legend.fontsize': FS['legend'],
          'legend.title_fontsize': FS['legend'], 'figure.titlesize': FS['suptitle'], 'figure.titleweight': 'bold',
          'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.linewidth': 1.1, 'axes.spines.top': False,
          'axes.spines.right': False, 'xtick.major.width': 1.1, 'ytick.major.width': 1.1, 'xtick.major.size': 5,
          'ytick.major.size': 5, 'lines.linewidth': 2.4, 'lines.markersize': 9, 'legend.frameon': False,
          'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.dpi': DPI,
          'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42}
    try:
        with mpl.rc_context(rc):
            yield
    finally:
        ps.FS.clear()
        ps.FS.update(old_fs)


def save(fig, name, caption='', directory=None, show=False):
    """Write ``name``.png (300 dpi) and ``name``.pdf into ``directory`` (default ``FIG_DIR``); returns the PNG path."""
    directory = directory or FIG_DIR
    if directory is None:
        raise ValueError('paper_figures.FIG_DIR is not set (Module01: PAPER_FIG_DIR)')
    os.makedirs(directory, exist_ok=True)
    stem = os.path.join(directory, name)
    fig.savefig(f'{stem}.png', dpi=DPI)
    fig.savefig(f'{stem}.pdf')
    _SAVED[:] = [s for s in _SAVED if s[0] != name] + [(name, caption)]
    if show:
        plt.show()
    plt.close(fig)
    return f'{stem}.png'


def attempt(name, fn, *args, **kwargs):
    """Run one figure function; a failure is printed and the next figure is still drawn."""
    try:
        with style():
            out = fn(*args, **kwargs)
        print(f'  ✓ {name}')
        return out
    except Exception as err:                                  # one figure must not stop the others
        plt.close('all')
        print(f'  ✗ {name}: {type(err).__name__}: {err}')
        traceback.print_exc(limit=2)
        return None


def write_captions(directory=None):
    """``figure_captions.md`` in the figure folder: every file written this session with its draft caption."""
    directory = directory or FIG_DIR
    lines = ['# Paper figures (written by Module01)', '',
             f'Each figure is {FULL_WIDTH:g} in wide: insert it at \\textwidth (about 190 mm) and the text prints at 9-12 pt.',
             'PNG is 300 dpi; the PDF is vector. Captions are drafts generated from the run.', '']
    for name, cap in _SAVED:
        lines += [f'## {name}', '', cap or '(no caption)', '']
    path = os.path.join(directory, 'figure_captions.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return path


# ── names ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def pretty(name):
    """Readable name for a model or indicator: 'SPI_3' -> 'SPI-3', 'SM_ANOM' -> 'SM anomaly', 'LAI_6' -> 'LAI-6',
    'DUR_SKT_ANOM' -> 'SKT anomaly (duration)'."""
    if name in MODEL_LABELS:
        return MODEL_LABELS[name]
    base, prefix = factors.strip_run_prefix(name)
    if prefix:
        return f"{pretty(base)} ({'duration' if prefix == 'DUR_' else 'severity'})"
    if base.endswith('_ANOM'):
        return base[:-5].replace('_', ' ') + ' anomaly'
    if base.endswith('_STATIC'):
        return base[:-7] + ' level'
    m = re.match(r'^(.+)_(\d+)$', base)
    if m:
        return f'{m.group(1)}-{m.group(2)}'
    return base.replace('_', ' ')


def _panel(ax, text):
    ax.set_title(text, loc='left', fontweight='bold', fontsize=FS['title'])


def _model_color(m):
    return ps.MODEL_STYLE.get(m, (ps.NEUTRAL, 1.6, ':'))[0]


# ── 1. study area and events ──────────────────────────────────────────────────────────────────────────────────────
def _map_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect('equal')


def _unlabel(axes):
    for ax in np.atleast_1d(axes).ravel():
        ax.set_xlabel('')
        ax.set_ylabel('')


def _note(ax, text):
    """Small text in the top-right corner of a map (open sea east of Luzon on a map of the Philippines)."""
    ax.text(0.98, 0.98, text, transform=ax.transAxes, ha='right', va='top', fontsize=FS['small'],
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))


def _key_frame(gdf, key_col):
    g = gdf[[key_col, 'geometry']].rename(columns={key_col: 'key'}).copy()
    return g


def study_area_events(gdf, labels_tbl, events_tbl=None, key_col='prov_key', name='fig01_study_area_events'):
    """Study area (provinces analysed) and the reported classes of every El Niño event, one small map per event."""
    g = _key_frame(gdf, key_col)
    events = sorted(labels_tbl['event'].astype(str).unique())
    analysed = set(labels_tbl['province'])
    n = len(events) + 1
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 5.6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    ax = axes[0]
    _map_axes(ax)
    g.assign(a=g['key'].isin(analysed)).plot(ax=ax, color=[ps.FACTOR_COLORS['Vegetation'] if a else NOT_ANALYSED
                                                           for a in g['key'].isin(analysed)],
                                             edgecolor=ps.NEUTRAL, linewidth=0.3)
    _panel(ax, f'(a) {len(analysed & set(g["key"]))} provinces')
    rd = {}
    if events_tbl is not None and 'report_date' in events_tbl:
        rd = {str(r.event): pd.Timestamp(r.report_date) for r in events_tbl.itertuples()}
    for i, (ax, ev) in enumerate(zip(axes[1:], events)):
        _map_axes(ax)
        lab = labels_tbl[labels_tbl['event'].astype(str) == ev].set_index('province')['label']
        m = g.assign(state=g['key'].map(lambda k: 'n/a' if k not in lab.index else
                                        ('excl' if pd.isna(lab[k]) else int(lab[k]))))
        colors = m['state'].map({1: CLASS_COLORS[1], 0: CLASS_COLORS[0], 'excl': EXCLUDED, 'n/a': NOT_ANALYSED})
        m.plot(ax=ax, color=colors.tolist(), edgecolor=ps.NEUTRAL, linewidth=0.3)
        n1, n0 = int((lab == 1).sum()), int((lab == 0).sum())
        when = f' to {rd[ev]:%b %Y}' if ev in rd else ''
        _panel(ax, f'({chr(98 + i)}) {ev}')
        _note(ax, f'{n1} affected\n{n0} normal' + (f'\nwindow{when}' if when else ''))
    _unlabel(axes)
    for ax in axes[n:]:
        ax.set_visible(False)
    handles = [Patch(facecolor=ps.FACTOR_COLORS['Vegetation'], edgecolor='black', label='Analysed province'),
               Patch(facecolor=CLASS_COLORS[1], edgecolor='black', label='Drought-affected (reported)'),
               Patch(facecolor=CLASS_COLORS[0], edgecolor='black', label='Normal'),
               Patch(facecolor=EXCLUDED, edgecolor='black', label='Below the damage cut-off (excluded)'),
               Patch(facecolor=NOT_ANALYSED, edgecolor='black', label='Not analysed')]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=FS['legend'])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    cap = ('Study area and events. (a) Provinces analysed (stable cropland share >= 0.5). (b-) Provinces with recorded '
           'agricultural damage (drought-affected) and without (normal: not listed) for each El Niño event in the '
           'Department of Agriculture damage report.')
    return save(fig, name, cap)


def event_summary(labels_tbl, events_tbl=None, name='fig02_events'):
    """Affected, normal and excluded provinces per event, with prevalence and the end of the event window."""
    t = (labels_tbl.assign(event=labels_tbl['event'].astype(str))
         .groupby('event')['label'].agg(affected=lambda s: int((s == 1).sum()), normal=lambda s: int((s == 0).sum()),
                                        excluded=lambda s: int(s.isna().sum())))
    t = t.sort_index()
    rd = {}
    if events_tbl is not None and 'report_date' in events_tbl:
        rd = {str(r.event): pd.Timestamp(r.report_date) for r in events_tbl.itertuples()}
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.75 * len(t) + 2.4))
    y = np.arange(len(t))[::-1]
    left = np.zeros(len(t))
    for col, c, lab in (('affected', CLASS_COLORS[1], 'Drought-affected'), ('normal', CLASS_COLORS[0], 'Normal'),
                        ('excluded', EXCLUDED, 'Excluded (below cut-off)')):
        ax.barh(y, t[col], left=left, color=c, edgecolor='black', linewidth=0.5, label=lab, height=0.7)
        for yy, l_, v in zip(y, left, t[col]):
            if v >= 4:
                ax.text(l_ + v / 2, yy, str(v), ha='center', va='center', fontsize=FS['annot'],
                        color='white' if col != 'excluded' else 'black', fontweight='bold')
        left = left + t[col].to_numpy()
    for yy, (ev, r) in zip(y, t.iterrows()):
        prev = r['affected'] / max(r['affected'] + r['normal'], 1)
        ax.text(left.max() * 1.01, yy, f'{prev:.0%}', va='center', fontsize=FS['annot'])
    ax.set_yticks(y)
    ax.set_yticklabels([f'{ev}' + (f'  (to {rd[ev]:%b %Y})' if ev in rd else '') for ev in t.index])
    ax.set_xlabel('Provinces')
    ax.set_xlim(0, left.max() * 1.1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3)
    _panel(ax, 'Provinces per El Niño event (right: prevalence)')
    fig.tight_layout()
    cap = ('Number of drought-affected, normal and excluded provinces per event, prevalence (affected / labelled), and '
           'the end of the three-month event window.')
    return save(fig, name, cap)


# ── 2. CADI against the benchmark indices ─────────────────────────────────────────────────────────────────────────
def benchmark_auroc(bench, reference='CADI', name='fig03_auroc_benchmarks'):
    """(a) Pooled AUROC with 95 % province-cluster CI and macro-event AUROC; (b) CADI minus each benchmark (paired CI)."""
    b = bench[bench['n_scored'] > 0].copy()
    b = b.sort_values('auroc', ascending=True).reset_index(drop=True)
    diff_col = f'{reference}_minus_auroc'
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 0.75 * len(b) + 3.0), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axes[0]
    y = np.arange(len(b))
    for yy, r in zip(y, b.itertuples()):
        c = _model_color(r.model)
        big = r.model == reference
        ax.errorbar(r.auroc, yy, xerr=[[r.auroc - r.auroc_lo], [r.auroc_hi - r.auroc]], fmt='o', color=c, capsize=5,
                    ms=13 if big else 10, elinewidth=2.4 if big else 1.8, zorder=3)
        ax.plot(r.macro_event_auroc, yy, marker='D', mfc='white', mec=c, mew=2, ls='none', ms=10, zorder=4)
        ax.text(r.auroc_hi + 0.012, yy, f'{r.auroc:.2f}', fontsize=FS['annot'], color=c, va='center', fontweight='bold')
    ax.set_yticks(y)
    ax.set_yticklabels([pretty(m) for m in b['model']])
    for lab in ax.get_yticklabels():
        if lab.get_text() == pretty(reference):
            lab.set_fontweight('bold')
    ax.axvline(0.5, color=ps.GRID, lw=1.2, ls='--')
    lo = min(0.45, np.nanmin(b[['auroc_lo', 'macro_event_auroc']].to_numpy()) - 0.03)
    ax.set_xlim(lo, min(1.05, np.nanmax(b['auroc_hi']) + 0.09))
    ax.set_xlabel('AUROC')
    ax.legend(handles=[Line2D([0], [0], marker='o', color=ps.INK, ls='-', ms=9, label='Pooled (95 % CI)'),
                       Line2D([0], [0], marker='D', mfc='white', mec=ps.INK, color='none', ms=9, label='Macro-event')],
              loc='upper left', bbox_to_anchor=(0.0, -0.16), ncol=2)
    _panel(ax, '(a) Leave-one-event-out AUROC')
    ax = axes[1]
    d = b[b['model'] != reference].dropna(subset=[diff_col])
    yd = np.arange(len(d))
    for yy, r in zip(yd, d.itertuples()):
        dv, dl, dh = getattr(r, diff_col), r.diff_lo, r.diff_hi
        sig = dl > 0 or dh < 0
        ax.errorbar(dv, yy, xerr=[[dv - dl], [dh - dv]], fmt='o', color=ps.DROUGHT if sig else ps.NEUTRAL, capsize=5, ms=10)
    ax.axvline(0, color=ps.INK, lw=1.2)
    ax.set_yticks(yd)
    ax.set_yticklabels([pretty(m) for m in d['model']])
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlabel(f'{pretty(reference)} minus index (AUROC)\norange: 95 % CI excludes 0')
    _panel(ax, '(b) Paired difference')
    fig.tight_layout()
    cap = ('CADI against stand-alone drought indices under the same leave-one-event-out protocol (same province-events, '
           'labels, windows and folds). (a) Pooled AUROC with 95 % province-cluster bootstrap CI (dots) and macro-event '
           'AUROC (mean of the per-event AUROCs, diamonds). (b) Paired difference in pooled AUROC, CADI minus each index, '
           'with 95 % CI from the same resamples.')
    return save(fig, name, cap)


def per_event_auroc(bench, name='fig04_auroc_per_event'):
    """Heat map of the AUROC of every model in every held-out event, with the macro-event AUROC as the last column."""
    b = bench[bench['n_scored'] > 0].reset_index(drop=True)
    ev = [c[len('auroc_'):] for c in b.columns if c.startswith('auroc_') and c[len('auroc_'):].isdigit()]
    mat = b[[f'auroc_{e}' for e in ev]].to_numpy(float)
    mat = np.column_stack([mat, b['macro_event_auroc'].to_numpy(float)])
    cols = ev + ['Macro']
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.8 * len(b) + 2.6))
    im = ax.imshow(mat, cmap='RdYlGn', vmin=0.3, vmax=0.9, aspect='auto')
    for (i, j), v in np.ndenumerate(mat):
        if np.isfinite(v):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=FS['annot'],
                    fontweight='bold' if b['model'].iloc[i] == 'CADI' else 'normal',
                    color='white' if (v < 0.38 or v > 0.82) else 'black')
    ax.axvline(len(ev) - 0.5, color='white', lw=5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(b)))
    ax.set_yticklabels([pretty(m) for m in b['model']])
    ax.set_xlabel('Held-out event')
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label('AUROC')
    _panel(ax, 'AUROC per held-out event (leave-one-event-out)')
    fig.tight_layout()
    cap = ('AUROC of CADI and of each stand-alone index in every held-out event (leave-one-event-out); the last column is '
           'the macro-event AUROC. 0.5 is no skill.')
    return save(fig, name, cap)


def roc_curves(preds, models=None, reference='CADI', name='fig05_roc_curves'):
    """(a) Pooled out-of-sample ROC of CADI and the benchmarks; (b) CADI ROC per held-out event; (c) pooled confusion
    matrix of CADI at the thresholds chosen inside the folds."""
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
    p = preds[preds['score'].notna() & preds['label'].notna()]
    models = models or [m for m in [reference] + [k for k in ps.MODEL_STYLE if k not in (reference, 'province_frequency', 'equal_weight')]
                        if m in set(p['model'])]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH * 1.25, 5.6), gridspec_kw={'width_ratios': [1, 1, 0.8]})
    ax = axes[0]
    for m in models[::-1]:
        g = p[p['model'] == m]
        if g['label'].nunique() < 2:
            continue
        f, t, _ = roc_curve(g['label'], g['score'])
        c, lw, ls = ps.MODEL_STYLE.get(m, (ps.NEUTRAL, 1.6, ':'))
        ax.plot(f, t, color=c, lw=3.2 if m == reference else 2.0, ls='-' if m == reference else ls,
                label=f'{pretty(m)} ({roc_auc_score(g["label"], g["score"]):.2f})', zorder=3 if m == reference else 2)
    cad = p[p['model'] == reference]
    if len(cad) and cad['pred'].notna().any():
        yy, pr = cad['label'].astype(int), cad['pred'].astype(int)
        sens, spec = (pr[yy == 1] == 1).mean(), (pr[yy == 0] == 0).mean()
        ax.scatter(1 - spec, sens, s=160, color=ps.FP, edgecolor='black', zorder=5, label='CADI operating point')
    ax.plot([0, 1], [0, 1], color=ps.GRID, lw=1.2, ls='--')
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc='lower right', fontsize=FS['small'])
    _panel(ax, '(a) Pooled ROC (AUROC)')
    ax = axes[1]
    cmap = plt.get_cmap('viridis')
    evs = sorted(cad['event'].astype(str).unique())
    for k, e in enumerate(evs):
        g = cad[cad['event'].astype(str) == e]
        if g['label'].nunique() < 2:
            continue
        f, t, _ = roc_curve(g['label'], g['score'])
        ax.plot(f, t, color=cmap(k / max(len(evs) - 1, 1)), lw=2.2, label=f'{e} ({roc_auc_score(g["label"], g["score"]):.2f})')
    ax.plot([0, 1], [0, 1], color=ps.GRID, lw=1.2, ls='--')
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(loc='lower right', fontsize=FS['small'])
    _panel(ax, '(b) CADI per held-out event')
    ax = axes[2]
    if len(cad) and cad['pred'].notna().any():
        ok = cad['pred'].notna()
        cm = confusion_matrix(cad.loc[ok, 'label'].astype(int), cad.loc[ok, 'pred'].astype(int), labels=[0, 1])
        rate = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(rate, cmap=ps.CMAP_COUNT, vmin=0, vmax=1)
        for (i, j), nm in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ['TN', 'FP', 'FN', 'TP']):
            ax.text(j, i, f'{nm}\n{cm[i, j]}\n({rate[i, j]:.0%})', ha='center', va='center', fontsize=FS['annot'],
                    fontweight='bold', color='white' if rate[i, j] > 0.5 else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Normal', 'Drought'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Normal', 'Drought'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Reported')
        for s in ax.spines.values():
            s.set_visible(False)
    _panel(ax, '(c) CADI confusion matrix')
    fig.tight_layout()
    cap = ('Out-of-sample discrimination (leave-one-event-out). (a) Pooled ROC curves of CADI and the stand-alone indices '
           '(AUROC in brackets); the dot is CADI at the thresholds chosen on the training events of each fold. (b) ROC of '
           'CADI in each held-out event. (c) Pooled confusion matrix of CADI with row-normalised rates.')
    return save(fig, name, cap)


# ── 3. the index ──────────────────────────────────────────────────────────────────────────────────────────────────
def gam_partial_effects(gam, cols, mins, maxs, title='CADI (GAM)', name='fig06_gam_partial_effects'):
    """Shape function of every indicator in a fitted pyGAM, on the indicator's own scale, with its 95 % interval."""
    mins, maxs = np.asarray(mins, float), np.asarray(maxs, float)
    n = len(cols)
    ncol = 3 if n > 4 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 4.4 * nrow), squeeze=False)
    for k, (ax, c) in enumerate(zip(axes.ravel(), cols)):
        grid = gam.generate_X_grid(term=k)
        pdep, ci = gam.partial_dependence(term=k, X=grid, width=0.95)
        x = mins[k] + grid[:, k] * (maxs[k] - mins[k])
        col = ps.factor_color(c)
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.25, lw=0)
        ax.plot(x, pdep, color=col, lw=3)
        ax.axhline(0, color=ps.NEUTRAL, lw=1, ls=':')
        ax.set_title(pretty(c), loc='left', fontweight='bold', fontsize=FS['title'])
        ax.set_xlabel(f'{pretty(c)} ({factors.factor_of(c)})', fontsize=FS['small'])
        if k % ncol == 0:
            ax.set_ylabel('Effect on log-odds')
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle(f'{title}: partial effect of each selected indicator', x=0.01, ha='left')
    fig.tight_layout()
    cap = (f'{title}: partial effect (shape function) of each selected indicator on the log-odds of a drought-affected '
           'province, with its 95 % interval, fitted on all events. Values are on the indicator\'s own scale '
           '(z-score, percentile or months); colours mark the drought factor.')
    return save(fig, name, cap)


def wlc_weights(info, folds=None, name='fig06_wlc_weights'):
    """WLC weights of the operational index (bars) and of every leave-one-event-out fold (dots)."""
    w = pd.Series(info['weights']).sort_values()
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.8, 0.75 * len(w) + 2.2))
    y = np.arange(len(w))
    ax.barh(y, w.values, color=[ps.factor_color(c) for c in w.index], edgecolor='black', linewidth=0.5, height=0.65)
    if folds:
        for f in folds:
            fw = (f.get('gam') or {}).get('weights') or {}
            for yy, c in zip(y, w.index):
                if c in fw:
                    ax.plot(fw[c], yy, 'o', color=ps.INK, ms=6, alpha=0.6)
    signs = info.get('signs', {})
    for yy, c in zip(y, w.index):
        ax.text(w[c] + 0.008, yy, 'high = drier' if signs.get(c, 1) < 0 else 'low = drier', va='center', fontsize=FS['small'])
    ax.set_yticks(y)
    ax.set_yticklabels([pretty(c) for c in w.index])
    ax.set_xlim(0, max(w.max(), 0.05) * 1.45)
    ax.set_xlabel('Weight (bars: all events; dots: folds)')
    ps.factor_legend(ax, [factors.factor_of(c) for c in w.index], loc='lower right', fontsize=FS['legend'])
    _panel(ax, 'CADI (WLC): indicator weights')
    fig.tight_layout()
    cap = ('Weights of the weighted linear combination (WLC) form of CADI: bars for the index fitted on all events, dots '
           'for the leave-one-event-out folds; the text gives the dry direction of each indicator; colours mark the '
           'drought factor.')
    return save(fig, name, cap)


def selection_stability(stability, n_folds=None, name='fig07_selection_stability'):
    """Share of the leave-one-event-out folds in which each indicator was selected, coloured by drought factor."""
    st = stability.sort_values(['share', 'index']).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.8, 0.6 * len(st) + 2.2))
    y = np.arange(len(st))
    ax.barh(y, st['share'], color=[ps.factor_color(f) for f in st['factor']], edgecolor='black', linewidth=0.5, height=0.7)
    if 'n_folds' in st:
        for yy, r in zip(y, st.itertuples()):
            ax.text(r.share + 0.01, yy, f'{r.n_folds}' + (f'/{n_folds}' if n_folds else ''), va='center', fontsize=FS['annot'])
    ax.set_yticks(y)
    ax.set_yticklabels([pretty(i) for i in st['index']])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel('Share of folds in which the indicator was selected')
    ps.factor_legend(ax, list(st['factor']), loc='lower right', fontsize=FS['legend'])
    _panel(ax, 'Indicator selection across folds')
    fig.tight_layout()
    cap = ('Selection stability: share of the leave-one-event-out folds in which each indicator was among the selected '
           'indicators (selection refitted on the training events of each fold); colours mark the drought factor.')
    return save(fig, name, cap)


# ── 4. maps ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _event_frame(gdf, df_ref, ev, key_col):
    """Province frame of one event.  ``state`` tells apart the provinces without a class on a map: 'excluded' (analysed,
    but listed in the report with damage below the cut-off, so unlabelled in this event: ``df_ref`` holds the labelled
    province-events only), 'not_scored' (labelled, but CADI is NaN) and 'not_analysed' (never in the analysis)."""
    g = _key_frame(gdf, key_col)
    d = df_ref[df_ref['event'].astype(str) == str(ev)].drop_duplicates('province').set_index('province')
    for c in ('label', 'CADI', 'CADI_pred', 'detect_tag'):
        g[c] = g['key'].map(d[c]) if c in d else np.nan
    analysed = set(df_ref['province'])
    labelled = g['key'].isin(d.index) & g['label'].notna()
    g['state'] = np.select([labelled & g['CADI'].isna(), labelled, g['key'].isin(analysed)],
                           ['not_scored', 'labelled', 'excluded'], 'not_analysed')
    return g


_STATE_STYLE = {'excluded': (EXCLUDED, EXCLUDED_LABEL), 'not_scored': (NOT_SCORED, NOT_SCORED_LABEL),
                'not_analysed': (NOT_ANALYSED, NOT_ANALYSED_LABEL)}


def _state_handles(g, states=('excluded', 'not_scored', 'not_analysed')):
    """Legend entries for the unclassified states that occur in ``g``."""
    return [Patch(facecolor=_STATE_STYLE[s][0], edgecolor='black', label=_STATE_STYLE[s][1])
            for s in states if 'state' in g and (g['state'] == s).any()]


def _draw_classes(ax, g, column, colors, states=('excluded', 'not_scored', 'not_analysed')):
    rest = g[~g[column].isin(list(colors))]
    if len(rest):
        rest.plot(ax=ax, color=NOT_ANALYSED, edgecolor=ps.NEUTRAL, linewidth=0.3)
        if 'state' in rest:
            for st in states:
                part = rest[rest['state'] == st]
                if len(part) and st != 'not_analysed':
                    part.plot(ax=ax, color=_STATE_STYLE[st][0], edgecolor=ps.NEUTRAL, linewidth=0.3)
    for v, c in colors.items():
        part = g[g[column] == v]
        if len(part):
            part.plot(ax=ax, color=c, edgecolor='black', linewidth=0.3)


def agreement_maps(gdf, df_ref, key_col='prov_key', name='fig08_maps_agreement'):
    """Agreement between out-of-sample CADI and the report for every event (TP, FN, FP, TN)."""
    events = sorted(df_ref.loc[df_ref['CADI_pred'].notna(), 'event'].astype(str).unique())
    ncol = 4
    nrow = int(np.ceil(len(events) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 5.6 * nrow), squeeze=False)
    seen = set()
    for i, (ax, ev) in enumerate(zip(axes.ravel(), events)):
        _map_axes(ax)
        g = _event_frame(gdf, df_ref, ev, key_col)
        seen |= set(g['state'])
        _draw_classes(ax, g, 'detect_tag', ps.TAG_COLORS)
        d = g[g['label'].notna() & g['CADI_pred'].notna()]
        hit = ((d['label'] == 1) & (d['CADI_pred'] == 1)).sum() / max((d['label'] == 1).sum(), 1)
        fa = ((d['label'] == 0) & (d['CADI_pred'] == 1)).sum() / max((d['label'] == 0).sum(), 1)
        _panel(ax, f'({chr(97 + i)}) {ev}')
        _note(ax, f'hit rate {hit:.0%}\nfalse alarms {fa:.0%}')
    _unlabel(axes)
    for ax in axes.ravel()[len(events):]:
        ax.set_visible(False)
    handles = [Patch(facecolor=c, edgecolor='black', label=t) for t, c in ps.TAG_COLORS.items()]
    handles += [Patch(facecolor=_STATE_STYLE[s][0], edgecolor='black', label=_STATE_STYLE[s][1])
                for s in ('excluded', 'not_scored', 'not_analysed') if s in seen]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=FS['legend'])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    cap = ('Out-of-sample CADI against the damage report for every event (each event scored by the model fitted without '
           'it): detected droughts (TP), missed droughts (FN), false alarms (FP) and correct normals (TN), with the hit '
           'rate and false-alarm rate of the event.')
    return save(fig, name, cap)


def event_map(gdf, df_ref, ev, key_col='prov_key', name=None):
    """One event: (a) reported classes, (b) out-of-sample CADI probability, (c) agreement."""
    g = _event_frame(gdf, df_ref, ev, key_col)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 7.6))
    for ax in axes:
        _map_axes(ax)
    _draw_classes(axes[0], g, 'label', {1: CLASS_COLORS[1], 0: CLASS_COLORS[0]})
    _panel(axes[0], '(a) Reported')
    axes[0].legend(handles=[Patch(facecolor=CLASS_COLORS[1], edgecolor='black', label='Drought'),
                            Patch(facecolor=CLASS_COLORS[0], edgecolor='black', label='Normal')]
                   + _state_handles(g, ('excluded', 'not_analysed')),
                   loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=FS['legend'])
    ax = axes[1]
    g[g['CADI'].isna()].plot(ax=ax, color=NOT_ANALYSED, edgecolor=ps.NEUTRAL, linewidth=0.3)
    ex = g[g['CADI'].isna() & (g['state'] == 'excluded')]
    if len(ex):
        ex.plot(ax=ax, color=EXCLUDED, edgecolor=ps.NEUTRAL, linewidth=0.3)
    sc = g[g['CADI'].notna()]
    if len(sc):
        sc.plot(ax=ax, column='CADI', cmap=ps.CMAP_SEQ, vmin=0, vmax=1, edgecolor='black', linewidth=0.3)
        sm = plt.cm.ScalarMappable(cmap=ps.CMAP_SEQ, norm=mpl.colors.Normalize(0, 1))
        cb = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.05, pad=0.02)
        cb.set_label('CADI (probability of drought damage)')
    _panel(ax, '(b) CADI')
    _draw_classes(axes[2], g, 'detect_tag', ps.TAG_COLORS)
    _panel(axes[2], '(c) Agreement')
    axes[2].legend(handles=[Patch(facecolor=c, edgecolor='black', label=t) for t, c in ps.TAG_COLORS.items()]
                   + _state_handles(g),
                   loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=FS['legend'])
    _unlabel(axes)
    fig.suptitle(f'{ev} El Niño event', x=0.01, ha='left')
    fig.tight_layout()
    cap = (f'The {ev} event: (a) provinces reported as drought-affected or normal, (b) out-of-sample CADI (scored by the '
           'model fitted without this event), (c) agreement at the threshold chosen on the training events.')
    return save(fig, name or f'fig09_map_{ev}', cap)


# ── 5. time series ────────────────────────────────────────────────────────────────────────────────────────────────
def event_timeseries(w, ev, panels, report_date, pre_months=3, name=None):
    """Monthly mean (± SEM) of CADI and the selected indicators for drought-affected and normal provinces around the
    report month of one event.  ``w`` has columns rel_month, label and every panel (Module01: ``event_series(ev)``)."""
    n = len(panels)
    ncol = 3 if n > 4 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 4.2 * nrow), squeeze=False)
    for k, (ax, var) in enumerate(zip(axes.ravel(), panels)):
        stat = w.groupby(['rel_month', 'label'])[var].agg(['mean', 'sem']).reset_index()
        for lbl, color, nm in ((1, ps.DROUGHT, 'Drought-affected'), (0, ps.NORMAL, 'Normal')):
            s = stat[stat['label'] == lbl].sort_values('rel_month')
            ax.plot(s['rel_month'], s['mean'], color=color, lw=2.8, label=nm)
            ax.fill_between(s['rel_month'], s['mean'] - s['sem'], s['mean'] + s['sem'], color=color, alpha=0.2, lw=0)
        ax.axvspan(-(pre_months - 1) - 0.5, 0.5, color=ps.NO_DATA, alpha=0.6, zorder=0)
        ax.axvline(0, color=ps.INK, lw=1.2, ls='--')
        ax.set_title(pretty(var), loc='left', fontweight='bold', fontsize=FS['title'])
        if k // ncol == nrow - 1 or k + ncol >= n:
            ax.set_xlabel(f'Months from {pd.Timestamp(report_date):%b %Y}')
    axes.ravel()[0].legend(loc='best', fontsize=FS['small'])
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle(f'{ev}: CADI and selected indicators, drought-affected against normal provinces', x=0.01, ha='left')
    fig.tight_layout()
    cap = (f'{ev} event: monthly mean (± standard error) of the out-of-sample CADI and of the selected indicators for '
           'drought-affected and normal provinces; grey band: the three-month window CADI describes; dashed line: the '
           'end of the window.')
    return save(fig, name or f'fig10_timeseries_{ev}', cap)


# ── 6. existing report figures, redrawn at paper size ─────────────────────────────────────────────────────────────
def redraw(fig_fn, name, caption, *args, **kwargs):
    """Draw one of the report figures (e.g. ``compare.plot_comparison``) with the paper font sizes and save it here."""
    fig = fig_fn(*args, **kwargs)
    return save(fig, name, caption)
