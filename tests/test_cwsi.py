import numpy as np
import pytest

from common import cwsi, drought_features as dfeat, factors

MET = dict(TA=32.0, TD=24.0, WS10=2.5, P=101.0, SSR=600 * 3600.0, STR=-100 * 3600.0)


def test_baselines_follow_jackson_1981():
    r = cwsi.cwsi_numpy(LST=33.0, **MET)
    es = 0.6108 * np.exp(17.27 * 32 / (32 + 237.3))
    ea = 0.6108 * np.exp(17.27 * 24 / (24 + 237.3))
    delta, gamma = 4098 * es / (32 + 237.3) ** 2, 0.000665 * 101
    rho = 3.486 * 101 / (1.01 * (32 + 273.15))
    u2 = 2.5 * 4.87 / np.log(67.8 * 10 - 5.42)
    h = cwsi.CROP_HEIGHT
    ra = np.log((2 - 2 / 3 * h) / (0.123 * h)) * np.log((2 - 2 / 3 * h) / (0.0123 * h)) / (0.41 ** 2 * u2)
    a = ra * 0.9 * 500 / (rho * 1013)
    ll = a * gamma / (delta + gamma) - (es - ea) / (delta + gamma)
    assert np.isclose(r['DT_UL'], a, rtol=1e-4) and np.isclose(r['DT_LL'], ll, rtol=1e-4)
    assert np.isclose(r['CWSI'], (33 - 32 - ll) / (a - ll), rtol=1e-4)


def test_cwsi_is_zero_at_the_wet_baseline_one_at_the_dry_and_clipped():
    r = cwsi.cwsi_numpy(LST=0.0, **MET)
    ll, ul = float(r['DT_LL']), float(r['DT_UL'])
    v = cwsi.cwsi_numpy(LST=np.array([32 + ll, 32 + ul, 32 + ll - 3, 32 + ul + 3, 32 + (ll + ul) / 2]), **MET)['CWSI']
    assert np.allclose(v, [0, 1, 0, 1, 0.5], atol=1e-9)
    assert np.all(np.diff(cwsi.cwsi_numpy(LST=np.linspace(30, 50, 9), **MET)['CWSI']) >= 0)   # hotter canopy = more stress


def test_calm_air_and_dark_humid_hours():
    assert np.isfinite(cwsi.cwsi_numpy(LST=34.0, **{**MET, 'WS10': 0.0})['CWSI'])            # wind floored at 0.5 m/s
    r = cwsi.cwsi_numpy(LST=26.0, **{**MET, 'TD': 32.0, 'SSR': 0.0, 'STR': 0.0})            # no radiation, saturated
    assert np.isnan(r['CWSI'])


def test_missing_input_raises():
    with pytest.raises(KeyError):
        cwsi.cwsi_numpy(LST=33.0, TA=32.0)


def test_cwsi_is_an_evaporative_candidate_high_is_dry():
    assert 'CWSI' in factors.candidates() and 'CWSI' in factors.candidates(thermal='modis')
    assert factors.factor_of('CWSI') == 'Evaporative'
    assert dfeat.dry_sign('CWSI') == -1 and dfeat.index_bounds('CWSI') == (0.0, 1.0)
    assert not dfeat.has_learned_direction('CWSI')
