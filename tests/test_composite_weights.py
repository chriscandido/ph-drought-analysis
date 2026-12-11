from datetime import date, timedelta

from common.composite_weights import COMPOSITE_DAYS, overlap_days_py


def _month_bounds(y, m):
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return date(y, m, 1), nxt


def test_composite_straddling_month_is_split_by_days():
    jan = overlap_days_py(date(2021, 1, 25), 8, *_month_bounds(2021, 1))
    feb = overlap_days_py(date(2021, 1, 25), 8, *_month_bounds(2021, 2))
    assert jan == (7, 8) and feb == (1, 8)


def test_year_end_composite_is_clamped_to_5_days():
    dec = overlap_days_py(date(2021, 12, 27), 8, *_month_bounds(2021, 12))
    jan = overlap_days_py(date(2021, 12, 27), 8, *_month_bounds(2022, 1))
    assert dec == (5, 5) and jan[0] == 0


def test_prorated_et_conserves_the_composite_total_over_all_months():
    # every MOD16 composite of 2021: the monthly shares must sum to its total
    for start_doy in range(1, 366, 8):
        start = date(2021, 1, 1) + timedelta(days=start_doy - 1)
        shares = 0.0
        for y, m in [(2021, i) for i in range(1, 13)] + [(2022, 1)]:
            ov, pl = overlap_days_py(start, 8, *_month_bounds(y, m))
            shares += ov / pl
        assert abs(shares - 1.0) < 1e-12, start


def test_all_products_conserve_days_across_the_year():
    for name, n in COMPOSITE_DAYS.items():
        covered = 0
        for m in range(1, 13):
            for doy in range(1, 366, n):
                start = date(2021, 1, 1) + timedelta(days=doy - 1)
                covered += overlap_days_py(start, n, *_month_bounds(2021, m))[0]
        assert covered == 365, name
