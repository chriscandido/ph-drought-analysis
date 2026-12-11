"""Drought labels from the Department of Agriculture El Nino damage report.

The report lists, per episode, the provinces where damage was recorded.  Following the project
decision, a province that is not listed for an episode had no recorded damage (a normal province).

Label definition (per province and episode)
* area_ha   : crop area affected, summed over duplicate rows of the same province
* primary   : any recorded damage (since 8 Dec 2026, the rule of the submitted paper): a province listed for the
              episode is drought-affected (1), a province not listed is normal (0, "no reported impact").
              No area cutoff: an absolute cutoff favours large provinces, a relative one needs the cropland area.
* cutoff variants (sensitivity runs): affected = area_ha >= ``min_area_ha`` AND area_ha / stable-cropland area
              >= ``min_frac``; listed-but-below-cutoff provinces (minor damage, the "grey zone") are
              ``below_cutoff='normal'`` -> 0 or ``'exclude'`` -> NaN (dropped from fitting and evaluation).
              100 ha and 1 % of stable cropland, grey zone as normal, was the primary from 4 to 8 Dec 2026.
The confidential report itself is never stored in the repository; only derived tables are.
"""
import re

import numpy as np
import pandas as pd

from common.provinces import canonical

NUMERIC_COLS = ['TOTAL_NoF', 'TOTAL_AA_Tot', 'TOTAL_PL_Vol', 'TOTAL_PL_Val']
ANNUAL_COLS = ['RICE_AA_Tot', 'CORN_AA_Tot']          # annual cereals: what stable-cropland EVI can actually see
_MONTHS = {m: i for i, m in enumerate(
    ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'], 1)}


def _parse_month(text):
    m = re.search(r'([A-Za-z]{3})[a-z]*\.?\s+(\d{4})', text)
    if not m:
        raise ValueError(f'cannot parse month/year from {text!r}')
    return pd.Timestamp(int(m.group(2)), _MONTHS[m.group(1).upper()], 1)


def parse_episode_dates(text):
    """'Aug 2002 - Mar 2003' -> (2002-08-01, 2003-03-31)."""
    parts = re.split(r'\s*[-–—]\s*(?=[A-Za-z]{3})', str(text).strip())
    start = _parse_month(parts[0])
    end = _parse_month(parts[-1]) + pd.offsets.MonthEnd(0)
    return start, end


def parse_damage_report(path, header_row=4, sheet=0):
    """Read the report into one tidy row per source row (canonical province names, numeric columns)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    raw.columns = [str(c).strip() for c in raw.iloc[header_row]]
    df = raw.iloc[header_row + 1:].copy()
    df = df[df['PROVINCE'].notna()].copy()
    df = df[df['CALAMITY'].astype(str).str.strip().str.lower() == 'el nino'].copy()
    for c in NUMERIC_COLS + [c for c in ANNUAL_COLS if c in df.columns]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['province'] = df['PROVINCE'].map(canonical)
    df['region'] = df['REGION'].astype(str).str.strip()
    df['year'] = df['YEAR'].astype(int)
    df['episode'] = df['EPISODE'].astype(str).str.strip()
    dates = df['Date'].map(parse_episode_dates)
    df['start'] = [d[0] for d in dates]
    df['end'] = [d[1] for d in dates]
    keep = ['episode', 'year', 'start', 'end', 'region', 'province'] + NUMERIC_COLS + [c for c in ANNUAL_COLS if c in df.columns]
    return df[keep].reset_index(drop=True)


def event_table(damage, first_year=2003, last_year=None, report_month=None, cap_to_episode_end=False):
    """One row per episode inside [first_year, last_year]: key (year as str), start, end, report_date.

    report_date is the end of the episode, or, with ``report_month`` (1-12), the last day of that month of the
    episode's report year.  The DA damage reports are issued in March-April, so the operational anchor is April
    (``report_month=4``): only data up to the report month may be used to predict what the report records.
    ``cap_to_episode_end``: an episode that ended before the report month is anchored at its own end, so the window
    is the end of the drought and not the months after it (2003, 2005 and 2007 ended in February-March)."""
    ev = (damage.groupby('episode').agg(year=('year', 'first'), start=('start', 'first'), end=('end', 'first'))
          .reset_index())
    ev = ev[ev['year'] >= first_year]
    if last_year is not None:
        ev = ev[ev['year'] <= last_year]
    ev['event'] = ev['year'].astype(str)
    if report_month is None:
        ev['report_date'] = ev['end']
    else:
        ev['report_date'] = [pd.Timestamp(int(y), int(report_month), 1) + pd.offsets.MonthEnd(0) for y in ev['year']]
        if cap_to_episode_end:
            ev['report_date'] = [min(r, e) for r, e in zip(ev['report_date'], ev['end'])]
    return ev.sort_values('year').reset_index(drop=True)[['event', 'episode', 'year', 'start', 'end', 'report_date']]


def aggregate_damage(damage):
    """Merge duplicate (episode, province) rows: sums the additive damage columns."""
    cols = NUMERIC_COLS + [c for c in ANNUAL_COLS if c in damage.columns]
    g = damage.groupby(['episode', 'province'], as_index=False).agg(
        year=('year', 'first'), region=('region', 'first'),
        **{c: (c, lambda s: s.sum(min_count=1)) for c in cols})
    g['area_ha'] = g['TOTAL_AA_Tot'].fillna(0.0)                           # all crops (incl. perennials, coconut, ...)
    if all(c in g.columns for c in ANNUAL_COLS):
        g['annual_area_ha'] = g[ANNUAL_COLS].sum(axis=1, min_count=1).fillna(0.0)   # rice + corn
    return g


def province_regions(damage):
    """province -> region (first seen) from the report; provinces never listed have no entry."""
    return damage.drop_duplicates('province').set_index('province')['region']


def build_labels(damage, events, provinces, crop_area_ha=None, min_area_ha=0.0, min_frac=0.0,
                 below_cutoff='normal', region_gate=False, area_col='area_ha'):
    """Province x event label table.

    damage       tidy report (parse_damage_report)
    events       event_table(...)
    provinces    canonical province names to label (boundary provinces kept for analysis)
    crop_area_ha Series province -> stable-cropland area (ha); needed for ``min_frac``
    below_cutoff 'exclude' (NaN) or 'normal' (0) for provinces listed with damage under the cutoff
    area_col     'area_ha' (all crops) or 'annual_area_ha' (rice + corn only)
    region_gate  sensitivity: a province not listed is only a valid negative if some province of its
                 region was listed in that episode, otherwise NaN
    """
    if below_cutoff not in ('exclude', 'normal'):
        raise ValueError("below_cutoff must be 'exclude' or 'normal'")
    agg = aggregate_damage(damage).set_index(['episode', 'province'])
    reg = province_regions(damage)
    listed_regions = damage.groupby('episode')['region'].agg(lambda s: set(s))
    rows = []
    for _, ev in events.iterrows():
        for prov in provinces:
            listed = (ev['episode'], prov) in agg.index
            area = float(agg.loc[(ev['episode'], prov), area_col]) if listed else 0.0
            frac = np.nan
            if crop_area_ha is not None and prov in crop_area_ha.index and crop_area_ha[prov] > 0:
                frac = area / float(crop_area_ha[prov])
            if not listed:
                label, reason = 0.0, 'not_listed'
                if region_gate and prov in reg.index and reg[prov] not in listed_regions[ev['episode']]:
                    label, reason = np.nan, 'region_unreported'
            else:
                ok_area = area >= min_area_ha
                ok_frac = True if (min_frac is None or min_frac <= 0 or np.isnan(frac)) else frac >= min_frac
                if ok_area and ok_frac:
                    label, reason = 1.0, 'affected'
                elif below_cutoff == 'normal':
                    label, reason = 0.0, 'below_cutoff_as_normal'
                else:
                    label, reason = np.nan, 'below_cutoff'
            rows.append({'event': ev['event'], 'province': prov, 'label': label, 'reason': reason,
                         'listed': listed, 'area_ha': area, 'area_frac': frac,
                         'region': reg.get(prov, np.nan)})
    return pd.DataFrame(rows)


#: named label definitions: the primary one and the sensitivity runs
def label_variants(first_year_default=2003):
    return {
        'primary':           dict(min_area_ha=0.0,   min_frac=0.0,  below_cutoff='normal'),   # any recorded damage
        'cutoff_100ha_1pct': dict(min_area_ha=100.0, min_frac=0.01, below_cutoff='normal'),   # primary 4-8 Dec 2026
        'area_100ha_only':   dict(min_area_ha=100.0, min_frac=0.0,  below_cutoff='normal'),
        'cutoff_excluded':   dict(min_area_ha=100.0, min_frac=0.01, below_cutoff='exclude'),  # primary until 4 Dec 2026
        'cutoff_strict':     dict(min_area_ha=500.0, min_frac=0.02, below_cutoff='normal'),
        'region_gated':      dict(min_area_ha=0.0,   min_frac=0.0,  below_cutoff='normal', region_gate=True),
        # listed, with at least 1 ha of rice or corn damaged (a province hit only on perennials counts as normal)
        'rice_corn':         dict(min_area_ha=1.0,   min_frac=0.0,  below_cutoff='normal', area_col='annual_area_ha'),
    }


def diagnostics(damage, provinces):
    """Names that do not line up between the report and the boundary file (both directions)."""
    rep = set(damage['province'])
    prov = set(provinces)
    return {'in_report_not_in_boundary': sorted(rep - prov),
            'in_boundary_never_listed': sorted(prov - rep),
            'duplicate_rows_merged': int(damage.duplicated(['episode', 'province'], keep=False).sum())}
