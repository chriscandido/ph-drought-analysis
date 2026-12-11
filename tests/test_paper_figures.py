"""Paper figures render from small synthetic inputs and land in the figure folder with large fonts."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

from common import paper_figures as pf
from common import plotstyle as ps
from common import validation as V

EVENTS = ['2003', '2010', '2016', '2024']
PROVS = [f'P{i:02d}' for i in range(24)]


@pytest.fixture
def preds():
    rng = np.random.default_rng(0)
    rows = []
    for e in EVENTS:
        y = (rng.uniform(size=len(PROVS)) < 0.4).astype(float)
        for m, s in (('CADI', 1.2), ('SPI_3', 0.4), ('EDDI_3', 0.7), ('VHI', 0.6)):
            score = 1 / (1 + np.exp(-(s * (2 * y - 1) + rng.normal(0, 1, len(y)))))
            rows.append(pd.DataFrame({'fold': f'LOEO-{e}', 'model': m, 'event': e, 'province': PROVS, 'label': y,
                                      'score': score, 'threshold': 0.5, 'pred': (score >= 0.5).astype(float)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def figdir(tmp_path):
    pf.FIG_DIR = str(tmp_path)
    yield tmp_path
    pf.FIG_DIR = None


def test_style_raises_fonts_and_restores_the_report_sizes():
    before = dict(ps.FS)
    with pf.style():
        assert matplotlib.rcParams['xtick.labelsize'] >= 16 and ps.FS['small'] == pf.FS['small']
    assert ps.FS == before


def test_pretty_names():
    assert [pf.pretty(n) for n in ('SPI_3', 'SM_ANOM', 'LAI_6', 'DUR_SKT_ANOM', 'VHI', 'kNDVI_3')] == \
        ['SPI-3', 'SM anomaly', 'LAI-6', 'SKT anomaly (duration)', 'VHI', 'kNDVI-3']


def test_benchmark_roc_and_selection_figures_are_saved(preds, figdir):
    bench = V.benchmark_table({'preds': preds, 'folds': []}, n_boot=50)
    assert pf.attempt('auroc', pf.benchmark_auroc, bench)
    assert pf.attempt('per event', pf.per_event_auroc, bench)
    assert pf.attempt('roc', pf.roc_curves, preds)
    stab = pd.DataFrame({'index': ['SM_ANOM', 'EDDI_6', 'LAI_3'], 'factor': ['Soil Moisture', 'Evaporative', 'Vegetation'],
                         'n_folds': [4, 3, 1], 'share': [1.0, 0.75, 0.25]})
    assert pf.attempt('stability', pf.selection_stability, stab, 4)
    assert pf.attempt('wlc', pf.wlc_weights, {'weights': {'SM_ANOM': .6, 'LAI_3': .4}, 'signs': {'SM_ANOM': 1, 'LAI_3': 1}},
                      [{'gam': {'weights': {'SM_ANOM': .5, 'LAI_3': .5}}}])
    for stem in ('fig03_auroc_benchmarks', 'fig04_auroc_per_event', 'fig05_roc_curves', 'fig07_selection_stability', 'fig06_wlc_weights'):
        assert (figdir / f'{stem}.png').exists() and (figdir / f'{stem}.pdf').exists()
    cap = open(pf.write_captions(), encoding='utf-8').read()
    assert '## fig03_auroc_benchmarks' in cap and 'textwidth' in cap


def test_gam_partial_effects_on_the_indicator_scale(figdir):
    from pygam import LogisticGAM, s
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(200, 2))
    y = (rng.uniform(size=200) < 1 / (1 + np.exp(-(3 * X[:, 0] - 1.5)))).astype(int)
    gam = LogisticGAM(s(0, n_splines=5) + s(1, n_splines=5)).fit(X, y)
    assert pf.attempt('gam', pf.gam_partial_effects, gam, ['SM_ANOM', 'LAI_3'], [-3, -3], [3, 3])
    assert (figdir / 'fig06_gam_partial_effects.png').exists()


def test_a_failing_figure_does_not_stop_the_others(figdir, capsys):
    assert pf.attempt('broken', pf.benchmark_auroc, pd.DataFrame()) is None
    assert '✗ broken' in capsys.readouterr().out


def test_maps_and_time_series(preds, figdir):
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import box
    gdf = gpd.GeoDataFrame({'prov_key': PROVS + ['NOT_ANALYSED']},
                           geometry=[box(i % 5, i // 5, i % 5 + 1, i // 5 + 1) for i in range(len(PROVS) + 1)], crs='EPSG:4326')
    cad = preds[preds['model'] == 'CADI'].rename(columns={'score': 'CADI', 'pred': 'CADI_pred'})
    tags = {(1, 1): 'TP — Detected', (0, 1): 'FP — False Alarm', (0, 0): 'TN — Correct Normal', (1, 0): 'FN — Missed Drought'}
    cad['detect_tag'] = [tags[(int(l), int(p))] for l, p in zip(cad['label'], cad['CADI_pred'])]
    labels = cad[['event', 'province', 'label']].copy()
    labels.loc[labels.index[:3], 'label'] = np.nan
    events_tbl = pd.DataFrame({'event': EVENTS, 'report_date': pd.to_datetime([f'{e}-04-30' for e in EVENTS])})
    assert pf.attempt('study', pf.study_area_events, gdf, labels, events_tbl)
    assert pf.attempt('events', pf.event_summary, labels, events_tbl)
    assert pf.attempt('agreement', pf.agreement_maps, gdf, cad)
    assert pf.attempt('map', pf.event_map, gdf, cad, '2016')
    rng = np.random.default_rng(2)
    w = pd.DataFrame({'rel_month': np.tile(np.arange(-5, 4), 20), 'label': np.repeat([0, 1], 90),
                      'CADI': rng.uniform(size=180), 'SM_ANOM': rng.normal(size=180)})
    assert pf.attempt('ts', pf.event_timeseries, w, '2016', ['CADI', 'SM_ANOM'], '2016-04-30')
    for stem in ('fig01_study_area_events', 'fig02_events', 'fig08_maps_agreement', 'fig09_map_2016', 'fig10_timeseries_2016'):
        assert (figdir / f'{stem}.png').exists(), stem
