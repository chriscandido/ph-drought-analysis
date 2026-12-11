"""Plain-Python spec of the composite -> month weighting rule (no Earth Engine needed).

``common.ee_aggregation.tag_overlap`` implements the same arithmetic server-side;
the unit tests exercise this version.
"""
from datetime import date, timedelta

# Nominal composite lengths (days).  Every MODIS product below restarts its
# composite schedule on 1 January, so the last composite of a year is shorter.
COMPOSITE_DAYS = {
    'MOD13A1': 16,
    'MOD11A2': 8,
    'MYD11A2': 8,
    'MOD16A2GF': 8,
    'MOD09A1': 8,
    'MCD15A3H': 4,
}


def overlap_days_py(start, nominal_days, month_start, month_end):
    """Days of a composite that fall in [month_start, month_end).

    ``start`` is the composite start date.  The composite ends after
    ``nominal_days`` or on 1 Jan of the next year, whichever is first.
    Returns ``(overlap_days, period_days)``.
    """
    year_end = date(start.year + 1, 1, 1)
    end = min(start + timedelta(days=nominal_days), year_end)
    overlap = max(0, (min(end, month_end) - max(start, month_start)).days)
    return overlap, (end - start).days
