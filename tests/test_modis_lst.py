"""MODIS land surface temperature as the source of the temperature indicators (switchable against ERA5-Land)."""
import numpy as np
import pandas as pd
import pytest

from common import drought_features as dfeat, factors, indicators as ind

PROVS = [f'P{i}' for i in range(8)]


@pytest.fixture(scope='module')
def raw():
    """8 provinces, 2000-2026.  Each province-month has a true heat anomaly (common national part + provincial part);
    ERA5 and MODIS both see it.  From March 2020 the MODIS daytime LST drifts down nationally (overpass time), growing
    to -3 deg C by 2026; Aqua starts in July 2002."""
    rng = np.random.default_rng(1)
    d = pd.date_range('2000-01-01', '2026-10-01', freq='MS')
    n = len(d)
    seas = np.sin(2 * np.pi * d.month / 12)
    national = rng.normal(0, 1, n)
    drift = np.where(d >= '2020-03-01', -3.0 * (d - pd.Timestamp('2020-03-01')).days / (pd.Timestamp('2026-10-01') - pd.Timestamp('2020-03-01')).days, 0)
    frames = []
    for i, p in enumerate(PROVS):
        local = rng.normal(0, 1, n)
        heat = 0.6 * national + 0.8 * local
        f = pd.DataFrame({
            'Pro_Name': p, 'date': d, 'EVI': 0.45 + 0.1 * seas + rng.normal(0, .03, n), 'NDVI': 0.65 + 0.1 * seas + rng.normal(0, .03, n),
            'SKT': 30 + 2 * seas + heat + rng.normal(0, .3, n), 'Lai': 3 + 0.5 * seas + rng.normal(0, .1, n),
            'Fpar': 0.7 + 0.05 * seas + rng.normal(0, .02, n), 'temp_2m_max': 32 + 2 * seas + heat + rng.normal(0, .3, n),
            'Rainfall_mm': rng.gamma(2, 100, n), 'RZSM': 0.3 + rng.normal(0, .02, n), 'NIR': 0.3 + rng.normal(0, .01, n),
            'SWIR': 0.2 + rng.normal(0, .01, n), 'RED': 0.05 + rng.normal(0, .005, n), 'BLUE': 0.03 + rng.normal(0, .005, n),
            'SRO_mm': rng.gamma(2, 5, n), 'SSRO_mm': rng.gamma(2, 3, n), 'PET_ERA5_mm': 125 + rng.normal(0, 8, n),
            'ET_ERA5_mm': 70 + rng.normal(0, 5, n), 'VPD_kPa': 1 + rng.normal(0, .1, n), 'crop_frac': 1.0, 'n_pixels': 10,
            'LST_Day_Terra': 33 + 3 * seas + 1.5 * heat + drift + rng.normal(0, .4, n),
            'LST_Day_Aqua': 35 + 3 * seas + 1.5 * heat + drift + rng.normal(0, .4, n),
            'LST_Night_Terra': 22 + seas + 0.5 * heat + rng.normal(0, .3, n),
            'LST_Night_Aqua': 21 + seas + 0.5 * heat + rng.normal(0, .3, n),
            '_heat': heat, '_local': local})
        f.loc[f['date'] < '2002-07-01', ['LST_Day_Aqua', 'LST_Night_Aqua']] = np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope='module')
def era5_only(raw):
    return raw.drop(columns=ind.LST_RAW)


def test_default_source_is_era5_and_its_candidates_are_unchanged():
    assert factors.THERMAL_SOURCE == 'era5'
    assert factors.indicator_names()['Thermal'] == ['SKT_ANOM', 'TCI', 'VPD_ANOM', 'TMAX_ANOM']
    assert ind.run_bases() == ind.RUN_BASES == ('SPI_3', 'SPEI_3', 'SMI', 'VCI', 'EDDI_3', 'SKT_ANOM')


def test_modis_candidates_and_run_base():
    th = factors.indicator_names(thermal='modis')['Thermal']
    assert th == ['LST_ANOM', 'TCI', 'VPD_ANOM', 'LST_DAY_ANOM']          # LST_TA_ANOM computed but not a candidate
    assert 'LST_ANOM' in ind.run_bases('modis') and 'SKT_ANOM' not in ind.run_bases('modis')
    others = {k: v for k, v in factors.indicator_names(thermal='modis').items() if k != 'Thermal'}
    assert others == {k: v for k, v in factors.indicator_names(thermal='era5').items() if k != 'Thermal'}
    with pytest.raises(ValueError):
        factors.indicator_names(thermal='viirs')


def test_set_thermal_source_switches_the_registry():
    try:
        factors.set_thermal_source('modis')
        assert 'LST_DAY_ANOM' in factors.candidates() and 'TMAX_ANOM' not in factors.candidates()
        assert 'MOD11A2' in factors.sources()['Thermal']
    finally:
        factors.set_thermal_source('era5')
    assert 'TMAX_ANOM' in factors.candidates()


@pytest.mark.parametrize('name, factor, sign, bounds', [
    ('LST_ANOM', 'Thermal', -1.0, (-3, 3)), ('LST_DAY_ANOM', 'Thermal', -1.0, (-3, 3)), ('LST_TA_ANOM', 'Thermal', -1.0, (-3, 3)),
    ('TCI_MODIS', 'Thermal', 1.0, (0, 100)), ('TCI_ERA5', 'Thermal', 1.0, (0, 100)), ('VHI_ERA5', 'Vegetation', 1.0, (0, 100)),
    ('VHI_MODIS', 'Vegetation', 1.0, (0, 100)), ('DUR_LST_ANOM', 'Thermal', -1.0, (0, 12))])
def test_new_indices_have_factor_direction_and_bounds(name, factor, sign, bounds):
    assert factors.factor_of(name) == factor
    assert dfeat.dry_sign(name) == sign
    assert dfeat.index_bounds(name) == bounds


def test_era5_result_does_not_change_when_lst_is_present(raw, era5_only):
    """The frozen ERA5 pipeline is reproducible: adding the LST columns adds MODIS columns but changes no ERA5 value."""
    a = ind.compute_indicators(era5_only, 'Pro_Name', thermal='era5')
    b = ind.compute_indicators(raw, 'Pro_Name', thermal='era5')
    cols = [c for c in factors.candidates(thermal='era5') if c in a.columns]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert np.allclose(b['TCI'], b['TCI_ERA5'], equal_nan=True) and np.allclose(b['VHI'], b['VHI_ERA5'], equal_nan=True)
    assert {'LST_ANOM', 'LST_DAY_ANOM', 'LST_TA_ANOM', 'TCI_MODIS', 'VHI_MODIS'} <= set(b.columns)


def test_modis_source_requires_the_lst_supplement(era5_only):
    with pytest.raises(KeyError, match='LST'):
        ind.compute_indicators(era5_only, 'Pro_Name', thermal='modis')


@pytest.fixture(scope='module')
def modis(raw):
    return ind.compute_indicators(raw, 'Pro_Name', thermal='modis')


def test_modis_source_feeds_tci_vhi_and_candidates(modis):
    assert modis.attrs['thermal_source'] == 'modis'
    assert np.allclose(modis['TCI'], modis['TCI_MODIS'], equal_nan=True)
    assert np.allclose(modis['VHI'], 0.5 * modis['VCI'] + 0.5 * modis['TCI_MODIS'], equal_nan=True)
    assert {c for c in factors.candidates(thermal='modis') if not c.startswith(('TVDI', 'NMDI_', 'CWSI'))} <= set(modis.columns)   # supplements
    d, bases = ind.add_runs(modis.copy(), 'Pro_Name', bases=ind.run_bases('modis'))
    assert 'DUR_LST_ANOM' in d.columns and 'LST_ANOM' in bases


def test_both_satellites_required_so_no_values_before_aqua(modis):
    early = modis[modis['date'] < '2002-07-01']
    assert early['LST_DAY'].isna().all() and early['LST_ANOM'].isna().all()
    late = modis[(modis['date'] >= '2003-01-01') & (modis['date'] < '2003-05-01')]       # the 2003 event window
    assert late['LST_DAY_ANOM'].notna().all()


def test_drift_is_detected_and_removed_by_the_era5_anchor(raw):
    none = ind.compute_indicators(raw, 'Pro_Name', thermal='modis', lst_drift='none')
    anch = ind.compute_indicators(raw, 'Pro_Name', thermal='modis', lst_drift='era5_anchor')
    drift = pd.DataFrame(none.attrs['lst_drift'])
    day = drift[drift['series'] == 'LST_DAY vs TMAX_ANOM'].set_index('year')
    assert day.loc[2025, 'flag'] and day.loc[2025, 'departure'] < -1.5 and not day.loc[2010, 'flag']
    late = (raw['date'] >= '2023-01-01').to_numpy()
    nat = lambda f, c: f.loc[late].groupby('date')[c].mean()
    gap_none = (nat(none, 'LST_DAY_ANOM') - nat(none, 'TMAX_ANOM')).mean()
    gap_anch = (nat(anch, 'LST_DAY_ANOM') - nat(anch, 'TMAX_ANOM')).mean()
    assert gap_none < -1.0 and abs(gap_anch) < 0.15
    # the contrast between provinces in the same month is MODIS's own and still follows the true provincial heat
    dev_ = lambda f, c: f.loc[late, c] - f.loc[late].groupby('date')[c].transform('mean')
    true_local = dev_(raw, '_heat')
    assert np.corrcoef(dev_(anch, 'LST_DAY_ANOM'), true_local)[0, 1] > 0.8
    assert np.allclose(dev_(anch, 'LST_DAY_ANOM'), dev_(none, 'LST_DAY_ANOM'), atol=0.35)
    # nothing changes before the drift starts
    early = (raw['date'] < '2020-01-01').to_numpy()
    assert np.allclose(anch.loc[early, 'LST_DAY_ANOM'], none.loc[early, 'LST_DAY_ANOM'], equal_nan=True)
    shift = pd.DataFrame(anch.attrs['lst_shift'])
    assert (shift.loc[pd.to_datetime(shift['date']) < '2020-03-01', 'shift_sigma'] == 0).all()


def test_lst_minus_air_temperature_is_stress_positive(modis):
    """LST_TA_ANOM: a surface hotter than usual relative to the air (less transpiration cooling) is positive."""
    assert np.allclose(modis['LST_TA'], modis['LST_DAY'] - modis['temp_2m_max'], equal_nan=True)
    base = modis[(modis['date'] >= '2003-01-01') & (modis['date'] <= '2020-12-31')]
    assert abs(base['LST_TA_ANOM'].mean()) < 0.1 and 0.7 < base['LST_TA_ANOM'].std() < 1.3


def test_thermal_source_check_correlates_modis_with_era5(modis):
    events = {'2016': {'report_date': '2016-04-30'}, '2024': {'report_date': '2024-04-30'}}
    chk = ind.thermal_source_check(modis, events, lambda rd: (pd.Timestamp(rd) - pd.DateOffset(months=3), pd.Timestamp(rd)), 'Pro_Name')
    r = chk.set_index(['event', 'modis'])['spearman']
    assert r[('2016', 'LST_DAY_ANOM')] > 0.7 and r[('2024', 'LST_DAY_ANOM')] > 0.7
    assert (chk['modis_coverage'] == 1).all()


def test_merge_lst_aligns_months(raw, era5_only):
    lst = raw[['Pro_Name', 'date'] + ind.LST_RAW].copy()
    lst['date'] = lst['date'] + pd.Timedelta(days=14)                  # mid-month stamps
    m = ind.merge_lst(era5_only, lst, 'Pro_Name')
    assert m['LST_Day_Terra'].notna().sum() == raw['LST_Day_Terra'].notna().sum()
    with pytest.raises(KeyError):
        ind.merge_lst(era5_only, lst.drop(columns=['LST_Night_Aqua']), 'Pro_Name')
