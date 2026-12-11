"""Event windows and the province-event tables the analysis works on.

Timeline of one event (t = 0 is the report month; the DA damage reports are issued in March-April, so the
default report date is the end of April of the event year):

    t = -2  -1  0 | +1  +2  +3
        └ pre-event window (PRE_MONTHS = 3) ┘   post-report months (context only, never used for prediction)

Everything the models see comes from the pre-event window; the months before it and after the report date are
kept in the time-series table for the trajectory figures.
"""
import pandas as pd

from common import drought_features as dfeat

PRE_MONTHS = 3          # months ending at the report month that form the pre-event window
POST_MONTHS = 3         # months after the report month, for context only
LEAD_MONTHS = 3         # extra months before the pre-event window kept for the trajectory figures
REPORT_MONTH = 4        # DA damage reports are issued in March-April -> anchor at the end of April


def month_index(ts):
    return ts.year * 12 + ts.month


def window(report_date, pre=PRE_MONTHS, post=POST_MONTHS):
    """(first month, last month) of the event window as month-start timestamps."""
    rd = pd.Timestamp(report_date).to_period('M').to_timestamp()
    return rd - pd.DateOffset(months=pre - 1), rd + pd.DateOffset(months=post)


def event_frames(df, events, cols, prov_col, pre=PRE_MONTHS, lead=LEAD_MONTHS, post=POST_MONTHS, mode='pre'):
    """Province-event features and aligned monthly time series, before labels are attached.

    ref_features : one row per province-event; mean of every state index over the pre-event
                   window (peak for the cumulative duration / severity metrics).
    ts_features  : one row per province-event-month, t in [-(pre - 1 + lead), post]; provinces lacking a month of
                   the pre-event window are dropped.

    mode='pre'     features over the ``pre`` months ending at the report month (the default).
    mode='episode' features over the whole episode up to the report month ("episode to date", from
                   ``events[ev]['start']``): the driest 3-month mean reached in that span for each state indicator
                   (min or max by the indicator's dry direction), peak for the duration / severity metrics.  The DA
                   report records damage accumulated over an episode of 6-16 months, which a fixed 3-month window
                   describes badly (2003-2007 ended before April, 2010-2024 ran on for months).
    """
    if mode not in ('pre', 'episode'):
        raise ValueError(f"mode must be 'pre' or 'episode', not {mode!r}")
    run_cols = [c for c in cols if c.startswith(dfeat.RUN_PREFIXES)]
    state_cols = [c for c in cols if c not in run_cols]
    ref_rows, ts_rows = [], []
    if mode == 'episode':
        roll3 = df.groupby(prov_col)[state_cols].transform(lambda x: x.rolling(3, min_periods=3).mean())
        high = {c: dfeat.dry_sign(c) < 0 for c in state_cols}                # True: the stressed extreme is the maximum
    for ev, info in events.items():
        rd = pd.Timestamp(info['report_date'])
        t_all = month_index(df['date'].dt) - month_index(rd)
        in_pre = (t_all >= -(pre - 1)) & (t_all <= 0)
        if mode == 'episode':
            in_pre = (t_all >= month_index(pd.Timestamp(info['start'])) - month_index(rd)) & (t_all <= 0)

        d_pre = df[in_pre]
        if mode == 'episode':
            g = roll3[in_pre].groupby(d_pre[prov_col])
            lo, hi = g.min(), g.max()
            means = pd.DataFrame({c: (hi[c] if high[c] else lo[c]) for c in state_cols})
        else:
            means = d_pre.groupby(prov_col)[state_cols].mean()
        if run_cols:
            means = means.join(d_pre.groupby(prov_col)[run_cols].max())
        for prov, row in means.iterrows():
            ref_rows.append({'province': prov, 'event': ev, 'report_date': rd, **row.to_dict()})

        t_lo = -(pre - 1 + lead)
        win = df[(t_all >= t_lo) & (t_all <= post)].copy()
        win['t'] = t_all[win.index]
        full = win[win['t'].between(-(pre - 1), 0)].groupby(prov_col)['t'].nunique().eq(pre)
        win = win[win[prov_col].map(full).fillna(False)]
        win['event'], win['province'] = ev, win[prov_col]
        win['event_id'] = win['province'] + '_' + ev
        ts_rows.append(win[['event_id', 'event', 'province', 't'] + list(cols)])
    return pd.DataFrame(ref_rows), pd.concat(ts_rows, ignore_index=True)


def attach_labels(frame, labels):
    """Join a label table (``labels.build_labels``); grey-zone / unobserved rows (label NaN) are dropped."""
    keep = [c for c in ('event', 'province', 'label', 'reason', 'area_ha', 'area_frac') if c in labels.columns]
    out = frame.merge(labels[keep], on=['event', 'province'], how='inner')
    out = out[out['label'].notna()].copy()
    out['label'] = out['label'].astype(int)
    return out.reset_index(drop=True)


def run_summaries(df, events, run_bases, prov_col, pre=PRE_MONTHS, post=POST_MONTHS):
    """Per province and event: peak severity, longest spell, months in drought and onset month relative to the
    report date, over the event window."""
    parts = []
    for ev, info in events.items():
        rd = pd.Timestamp(info['report_date'])
        ws, we = window(rd, pre, post)
        s = dfeat.event_run_summary(df, run_bases, prov_col, ws, we, rd)
        s['event'] = ev
        parts.append(s.reset_index().rename(columns={prov_col: 'province'}))
    return pd.concat(parts, ignore_index=True)


def event_coverage(ref, cols):
    """Per event: share of the candidate indicators that are available (non-NaN) for each province-event, summarised.

    ``complete_share`` is the share of province-events with a value for EVERY column in ``cols``; ``missing_cols`` lists
    the columns that are entirely missing in that event (a failed or incomplete extraction shows up here)."""
    rows = []
    for ev, g in ref.groupby('event'):
        avail = g[cols].notna()
        rows.append({'event': ev, 'rows': len(g), 'mean_available': float(avail.to_numpy().mean()),
                     'complete_share': float(avail.all(axis=1).mean()),
                     'missing_cols': ', '.join(c for c in cols if not avail[c].any())})
    return pd.DataFrame(rows)
