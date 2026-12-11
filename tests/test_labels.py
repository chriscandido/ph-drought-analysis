import numpy as np
import pandas as pd
import pytest

from common import labels as L
from common import provinces as P


def make_report(path):
    hdr = ['EPISODE', 'Date', 'YEAR', 'REGION', 'PROVINCE', 'CALAMITY', 'TOTAL_NoF', 'TOTAL_AA_TD', 'TOTAL_AA_PD',
           'TOTAL_AA_Tot', 'TOTAL_PL_Vol', 'TOTAL_PL_Val']
    pad = [[None] * len(hdr)] * 4
    ep2 = ['EP 2', 'Aug 2002 - Mar 2003', 2003, 'RFO II']
    ep6 = ['EP 6', 'Mar 2015 - Jun 2016', 2016, 'RFO XI']
    rows = [
        ep2 + ['Cagayan', 'El Nino', None, 0, 0, 30000.0, 10, 100.0],
        ep2 + ['Cagayan', 'El Nino', None, 0, 0, None, 1, 50.0],            # duplicate row, area missing
        ep2 + ['Isabela', 'El Nino', None, 0, 0, 50.0, 1, 10.0],            # tiny damage
        ep6 + ['Davao City', 'El Nino', None, 0, 0, 800.0, 1, 10.0],
        ep6 + ['Davao Del Sur', 'El Nino', None, 0, 0, 5000.0, 1, 10.0],    # spelling variant
        ep6 + ['Davao del Sur', 'El Nino', None, 0, 0, 1000.0, 1, 10.0],
        ep6 + ['Compostela Valley', 'El Nino', None, 0, 0, 4000.0, 1, 10.0],
        ep6 + ['Maguindanao', 'El Nino', None, 0, 0, 3000.0, 1, 10.0],
        ['EP 1', 'May 1997 - Jun 1998', 1998, 'RFO II', 'Cagayan', 'El Nino', None, 0, 0, 9999.0, 1, 1.0],
        ['EP 9', 'Jan 2020 - Feb 2020', 2020, 'RFO II', 'Cagayan', 'Typhoon', None, 0, 0, 9999.0, 1, 1.0],
    ]
    df = pd.DataFrame(pad + [hdr] + rows)
    df.to_excel(path, header=False, index=False)


@pytest.fixture()
def report(tmp_path):
    p = tmp_path / 'r.xlsx'
    make_report(p)
    return L.parse_damage_report(p)


def test_aliases_cities_and_maguindanao():
    assert P.canonical('Davao Del Sur') == P.canonical('DAVAO  del sur') == 'DAVAO DEL SUR'
    assert P.canonical('Compostela Valley') == 'DAVAO DE ORO'
    assert P.canonical('Maguindanao del Norte') == P.canonical('Maguindanao del Sur') == 'MAGUINDANAO'
    assert P.canonical('Davao City') == 'DAVAO CITY' and P.canonical('Zamboanga City') == 'ZAMBOANGA CITY'


def test_harmonise_boundary_merges_maguindanao_polygons():
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import box
    g = gpd.GeoDataFrame({'Pro_Name': ['Maguindanao del Norte', 'Maguindanao del Sur', 'Cebu'], 'x': [1, 2, 3]},
                         geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)], crs=4326)
    h = P.harmonise_boundary(g, 'Pro_Name')
    assert sorted(h['Pro_Name']) == ['CEBU', 'MAGUINDANAO']
    mag = h[h['Pro_Name'] == 'MAGUINDANAO'].geometry.iloc[0]
    assert mag.area == pytest.approx(2.0)


def test_parse_keeps_only_el_nino_and_parses_episode_dates(report):
    assert set(report['episode']) == {'EP 1', 'EP 2', 'EP 6'}
    ev = L.event_table(report, first_year=2003)
    assert ev['event'].tolist() == ['2003', '2016']
    assert ev.loc[0, 'start'] == pd.Timestamp('2002-08-01') and ev.loc[0, 'end'] == pd.Timestamp('2003-03-31')
    assert ev.loc[0, 'report_date'] == ev.loc[0, 'end']
    assert L.parse_episode_dates('Mar 2015 - Jun 2016') == (pd.Timestamp('2015-03-01'), pd.Timestamp('2016-06-30'))


def test_duplicates_are_merged_by_summing(report):
    agg = L.aggregate_damage(report).set_index(['episode', 'province'])
    assert agg.loc[('EP 2', 'CAGAYAN'), 'area_ha'] == 30000.0 and agg.loc[('EP 2', 'CAGAYAN'), 'TOTAL_PL_Val'] == 150.0
    assert agg.loc[('EP 6', 'DAVAO DEL SUR'), 'area_ha'] == 6000.0           # two spellings -> one province
    assert ('EP 6', 'DAVAO DE ORO') in agg.index


def test_cutoff_label_uses_absolute_and_relative_cutoff_and_counts_the_grey_zone_as_normal(report):
    ev = L.event_table(report)
    provs = ['CAGAYAN', 'ISABELA', 'CEBU', 'DAVAO CITY', 'DAVAO DEL SUR', 'DAVAO DE ORO', 'MAGUINDANAO']
    crop = pd.Series({'CAGAYAN': 100000.0, 'ISABELA': 10000.0, 'CEBU': 5000.0, 'DAVAO CITY': 20000.0,
                      'DAVAO DEL SUR': 200000.0, 'DAVAO DE ORO': 10000.0, 'MAGUINDANAO': 90000.0})
    lab = L.build_labels(report, ev, provs, crop, **L.label_variants()['cutoff_100ha_1pct']).set_index(['event', 'province'])
    assert lab.loc[('2003', 'CAGAYAN'), 'label'] == 1                          # 30000 ha = 30 %
    assert lab.loc[('2003', 'ISABELA'), 'label'] == 0 and lab.loc[('2003', 'ISABELA'), 'reason'] == 'below_cutoff_as_normal'
    assert lab.loc[('2003', 'CEBU'), 'label'] == 0 and lab.loc[('2003', 'CEBU'), 'reason'] == 'not_listed'
    assert lab.loc[('2016', 'DAVAO CITY'), 'label'] == 1                       # 800 ha of 20000 ha = 4 %
    # relative cutoff: 6000 ha of 200000 ha (3 %) passes 1 %; 3000 ha of 90000 ha (3.3 %) passes
    assert lab.loc[('2016', 'DAVAO DEL SUR'), 'label'] == 1 and lab.loc[('2016', 'MAGUINDANAO'), 'label'] == 1
    # same damage in a much larger province: 3000 ha of 900000 ha is 0.33 % -> below the relative cutoff
    crop2 = crop.copy()
    crop2['MAGUINDANAO'] = 900000.0                                            # 3000 ha = 0.33 %
    lab2 = L.build_labels(report, ev, provs, crop2, **L.label_variants()['cutoff_100ha_1pct']).set_index(['event', 'province'])
    assert lab2.loc[('2016', 'MAGUINDANAO'), 'label'] == 0


def test_sensitivity_variants_change_only_what_they_should(report):
    ev = L.event_table(report)
    provs = ['CAGAYAN', 'ISABELA', 'CEBU']
    crop = pd.Series({'CAGAYAN': 100000.0, 'ISABELA': 10000.0, 'CEBU': 5000.0})
    v = L.label_variants()
    anyd = L.build_labels(report, ev, provs, crop, **v['primary']).set_index(['event', 'province'])
    excl = L.build_labels(report, ev, provs, crop, **v['cutoff_excluded']).set_index(['event', 'province'])
    assert anyd.loc[('2003', 'ISABELA'), 'label'] == 1
    assert np.isnan(excl.loc[('2003', 'ISABELA'), 'label']) and excl.loc[('2003', 'ISABELA'), 'reason'] == 'below_cutoff'
    assert excl.loc[('2003', 'CEBU'), 'label'] == 0                       # unlisted stays a negative either way
    gated = L.build_labels(report, ev, provs + ['DAVAO CITY'], crop, **v['region_gated']).set_index(['event', 'province'])
    assert gated.loc[('2003', 'CEBU'), 'label'] == 0        # region unknown (never listed) -> not gated
    area_only = L.build_labels(report, ev, provs, crop, **v['area_100ha_only']).set_index(['event', 'province'])
    cut = L.build_labels(report, ev, provs, crop, **v['cutoff_100ha_1pct']).set_index(['event', 'province'])
    assert (area_only['label'] >= cut['label']).all()      # dropping the 1 % condition can only add drought labels


def test_primary_label_is_any_recorded_damage(report):
    ev = L.event_table(report)
    provs = ['CAGAYAN', 'ISABELA', 'CEBU', 'MAGUINDANAO']
    crop = pd.Series({'CAGAYAN': 1e5, 'ISABELA': 1e5, 'CEBU': 5000.0, 'MAGUINDANAO': 9e6})
    lab = L.build_labels(report, ev, provs, crop, **L.label_variants()['primary'])
    listed = lab['listed']
    assert (lab.loc[listed, 'label'] == 1).all() and (lab.loc[~listed, 'label'] == 0).all()
    assert (lab['reason'].isin(['affected', 'not_listed'])).all()           # no grey zone under the primary rule
    default = L.build_labels(report, ev, provs, crop)                        # the defaults are the primary rule
    assert default['label'].equals(lab['label'])


def test_region_gate_marks_negatives_in_unreported_regions(report):
    ev = L.event_table(report)
    provs = ['CAGAYAN', 'DAVAO CITY']
    crop = pd.Series({'CAGAYAN': 1e5, 'DAVAO CITY': 1e4})
    lab = L.build_labels(report, ev, provs, crop, **L.label_variants()['region_gated']).set_index(['event', 'province'])
    # Davao City's region (RFO XI) filed nothing in 2003 -> not a valid negative; Cagayan (RFO II) did file
    assert np.isnan(lab.loc[('2003', 'DAVAO CITY'), 'label']) and lab.loc[('2003', 'DAVAO CITY'), 'reason'] == 'region_unreported'


def test_diagnostics_lists_unmatched_names(report):
    d = L.diagnostics(report, ['CAGAYAN', 'CEBU'])
    assert 'DAVAO CITY' in d['in_report_not_in_boundary'] and d['in_boundary_never_listed'] == ['CEBU']
    assert d['duplicate_rows_merged'] > 0
