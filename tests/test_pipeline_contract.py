"""Module00 (extraction) -> Module01 (analysis) hand-off contract, checked statically."""
import ast
import json
import re

import pytest
from pathlib import Path

from common import factors, indicators

ROOT = Path(__file__).resolve().parents[1]
M00 = ROOT / 'analysis' / 'Module00_DataExtraction.ipynb'
M01 = ROOT / 'analysis' / 'Module01_DroughtAnalysis.ipynb'


def _cells(path):
    return [''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code']


def _list_assigned(path, name):
    for src in _cells(path):
        src = '\n'.join(l for l in src.split('\n') if not l.startswith(('!', '%')))
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
                return ast.literal_eval(node.value)
    raise AssertionError(f'{name} not found in {path.name}')


def _analysis_code():
    """Notebook code plus the modules it delegates to (indicators, events)."""
    mods = '\n'.join((ROOT / 'common' / f).read_text() for f in ('indicators.py', 'events.py'))
    return '\n'.join(_cells(M01)) + mods


def test_analysis_requires_exactly_what_module00_saves():
    produced = set(_list_assigned(M00, 'PROV_RAW_COLS'))
    assert set(indicators.REQUIRED_RAW) == produced


def test_module00_pixel_table_also_carries_the_raw_columns():
    assert set(_list_assigned(M00, 'PROV_RAW_COLS')) <= set(_list_assigned(M00, 'FEATURE_COLS'))
    assert 'FEATURE_COLS' in '\n'.join(_cells(M00)).split('SAVE_COLS =')[1].split('\n')[0]       # the saved pixel table carries them


def test_module00_extracts_every_raw_column_from_earth_engine():
    import sys
    from unittest import mock
    with mock.patch.dict(sys.modules, {'ee': mock.MagicMock()}):   # Earth Engine is not needed to read the band list
        sys.modules.pop('common.ee_aggregation', None)
        from common.ee_aggregation import MONTHLY_BANDS
    raw_from_ee = set(_list_assigned(M00, 'PROV_RAW_COLS'))
    assert raw_from_ee <= set(MONTHLY_BANDS)


def test_analysis_has_no_earth_engine_or_dropped_features():
    text = '\n'.join(_cells(M01))
    for pat in [r'\bee\.', r'import geemap', r'\bxee\b', 'SW_frac', 'forest_loss', 'FC_loss', 'SW_anom']:
        assert not re.search(pat, text), pat


def test_old_modules_are_gone():
    assert not (ROOT / 'analysis' / 'Module01_DataExplorationipynb.ipynb').exists()
    assert not (ROOT / 'analysis' / 'Module02_DroughtAnalysis.ipynb').exists()
    assert not (ROOT / 'analysis' / 'module_dataextration.py').exists()


def test_baselines_are_identical_in_extraction_and_analysis_and_inside_the_record():
    assert tuple(_list_assigned(M00, 'BASELINE_EO')) == indicators.BASELINE_EO
    assert tuple(_list_assigned(M00, 'BASELINE_METEO')) == indicators.BASELINE_METEO
    start = _list_assigned(M00, 'START_DATE')
    assert _list_assigned(M00, 'BASELINE_METEO')[0] >= start
    assert _list_assigned(M00, 'BASELINE_EO')[0] >= start


def test_no_minmax_normalisation_left_in_the_pipeline():
    analysis = '\n'.join(_cells(M01))
    extraction = '\n'.join(_cells(M00))
    for text in (analysis, extraction):
        assert ".transform('min')" not in text and ".transform('max')" not in text
        assert 'np.nanmin(X_raw' not in text and "REF['EVI_min']" not in text
    assert 'vm.fit_pipeline' in analysis                 # GAM inputs use the fixed bounds inside the shared pipeline


def test_analysis_has_run_metrics_and_no_growing_season_mask():
    analysis = _analysis_code()
    for token in ['add_run_metrics', 'event_run_summary', 'crop_frac']:
        assert token in analysis, token
    for token in ['derive_crop_calendar', 'crop_active', 'DURA_', 'SEVA_', 'crop_mask_fallback']:
        assert token not in analysis, token             # the growing-season mask is dropped (empty in the Feb-Apr window)


def test_labels_come_from_the_damage_report_not_the_boundary_file():
    analysis = '\n'.join(_cells(M01))
    assert 'dlabels.parse_damage_report' in analysis and 'build_labels' in analysis
    assert "['col']" not in analysis and 'EVENT_COLS' not in analysis


def test_province_names_are_harmonised_identically_in_extraction_and_analysis():
    assert 'harmonise_boundary' in '\n'.join(_cells(M00))
    assert 'harmonise_boundary' in '\n'.join(_cells(M01))
    assert 'province_cropland_area.parquet' in '\n'.join(_cells(M00))      # needed by the relative damage cutoff
    assert 'province_cropland_area.parquet' in '\n'.join(_cells(M01))


def test_validation_is_nested_and_temporal_transfer_tests_2019_and_2024():
    analysis = '\n'.join(_cells(M01))
    assert _list_assigned(M01, 'FORWARD_TEST_EVENTS') == ['2019', '2024']
    for token in ['vm.loeo_folds', 'vm.forward_folds', 'vm.block_folds', 'vm.leaky_reference',
                  'vm.validation_report', 'vm.bootstrap_difference']:
        assert token in analysis, token
    # performance figures downstream must come from out-of-sample predictions
    assert 'loeo_pipelines' in analysis and 'compute_row_cadi_gam' not in analysis


def test_the_confidential_report_is_not_in_the_repository():
    gi = (ROOT / '.gitignore').read_text()
    assert '*.xlsx' in gi
    assert not list(ROOT.rglob('*.xlsx'))


def test_no_cascade_language_and_selection_is_described_consistently():
    text = '\n'.join(_cells(M01)) + (ROOT / 'README.md').read_text() + \
        '\n'.join(p.read_text() for p in (ROOT / 'common').glob('*.py'))
    md = '\n'.join(''.join(c['source']) for c in json.loads(M01.read_text())['cells'] if c['cell_type'] == 'markdown')
    assert 'cascade' not in (text + md).lower()
    assert 'MIN_PEAK_SEP' not in text
    assert 'w₁ = w₂ = w₃ = 1/3' in md and 'BSI' in md


def test_default_weights_equal_and_bsi_not_selectable():
    assert factors.factor_of('BSI_ANOM') == 'Vegetation' and factors.factor_of('SKT_ANOM') == 'Thermal'
    assert 'abl.run_ablation' in '\n'.join(_cells(M01))


def test_windows_follow_the_da_report_timing():
    cfg_src = '\n'.join(_cells(M01))
    from common import events
    assert events.PRE_MONTHS == 3 and events.REPORT_MONTH == 4        # reports are issued in March-April
    assert 'PRE_MONTHS       = dev.PRE_MONTHS' in cfg_src and 'pre_months=PRE_MONTHS' in cfg_src
    assert 'PRE_MONTHS  =  9' not in cfg_src


def test_figures_share_one_style():
    code = '\n'.join(_cells(M01))
    assert 'ps.apply()' in code and code.count('ps.save(') >= 10
    for forbidden in ['rcParams', 'def clean_axes', 'def panel_label', 'STAGE_COLORS', 'DROUGHT_COLOR', 'savefig(',
                      'USE_SERIF', 'classify_stage', 'stage_of', 'STAGE_INDICES']:
        assert forbidden not in code, forbidden
    assert not re.search(r"""['"]#[0-9A-Fa-f]{6}['"]""", code)                   # colours come from plotstyle
    assert not re.search(r'(font|label)size=\d', code)                           # sizes come from plotstyle tiers


def test_notebook_code_has_no_undefined_names_or_dead_imports():
    pyflakes = pytest.importorskip('pyflakes.api')
    import io
    from pyflakes.reporter import Reporter
    code = '\n\n'.join(s for s in _cells(M01) if not s.startswith('!'))
    out = io.StringIO()
    pyflakes.check(code, 'Module01', Reporter(out, out))
    problems = [l for l in out.getvalue().splitlines() if 'undefined name' in l or 'imported but unused' in l]
    assert not problems, problems


def test_module00_is_extraction_with_indices_but_no_cadi():
    text = '\n'.join(_cells(M00))
    assert 'cadi' not in text.lower()                                   # CADI belongs to Module01 only
    for forbidden in ['joblib', 'pygam', 'torch', 'tensorflow', 'gam_model']:
        assert forbidden not in text, forbidden
    for index in ['ETI', 'SMI', 'SSRI_3', 'RDI_1', 'BSI', 'EDDI_1', 'TMAX_ANOM', 'ESI', 'SKT_ANOM', 'TCI', 'LAI_ANOM', 'FAPAR_ANOM']:   # the drought indices are extracted here
        assert index in text, index


def test_empty_daily_collections_do_not_use_tolist():
    src = (ROOT / 'common' / 'ee_aggregation.py').read_text()
    body = src[src.index('def max_dry_spell'):src.index('# Projection helpers')]
    assert 'toList' not in body and '_unless_empty' in body          # a month a source has not published must not crash


def test_composite_aggregation_casts_bands_to_float_before_summing():
    src = (ROOT / 'common' / 'ee_aggregation.py').read_text()
    body = src[src.index('def composite_aggregate'):src.index('def regular_sum')]
    assert body.count('.toFloat()') >= 4          # mixed per-image band types break ImageCollection.sum()


def test_module00_cannot_save_an_incomplete_extraction():
    text = '\n'.join(_cells(M00))
    for token in ['ext.require_complete', 'ext.extract_months', 'ext.validate_chunk', 'REFRESH_MONTHS', 'task.cancel()', 'SAMPLE_HASH',
                  'CROP_TIERS', 'stratifiedSample', 'ALLOW_THIN_SAMPLE']:
        assert token in text, token
    assert '.sample(' not in text and 'numPixels' not in text          # Image.sample(numPixels) drops masked draws: ~5 points in a 10 % cropland province
    assert 'will retry on next run' not in text                        # the old silent skip
    assert "continue\n" not in text.split('# ── Run')[1].split('Section 7')[0]


def test_analysis_stops_on_months_or_events_missing_from_the_extraction():
    text = '\n'.join(_cells(M01))
    assert 'dfeat.empty_months' in text and 'event_cov' in text and 'RuntimeError' in text


def test_cropland_area_is_computed_per_province_not_over_the_whole_collection():
    text = '\n'.join(_cells(M00))
    assert 'crop_frac_img.reduceRegions' not in text and 'reduceRegion(' in text      # reprojection of the whole archipelago is too large


def test_cropland_sampling_draws_only_cropland_points_and_pages_the_download():
    text = '\n'.join(_cells(M00))
    assert 'numPoints=0' in text and "ee.Filter.eq('cls', 1)" in text        # numPoints is the per-class default: 0 keeps class 0 out
    assert 'fetch_features(' in text and 'crop500' in text                   # getInfo stops at 5000 elements; WorldCover goes 10 m -> 500 m -> 1 km


def test_cropland_fraction_is_built_once_as_a_batch_asset():
    text = '\n'.join(_cells(M00))
    assert 'Export.image.toAsset' in text and 'cropland_fraction_image(' in text      # interactive getInfo ran out of memory on 10 m WorldCover


def test_data_currency_and_radiation_pilot_are_wired_in():
    nb01, nb00 = '\n'.join(_cells(M01)), '\n'.join(_cells(M00))
    for token in ['dfeat.data_currency', 'data_currency.csv', 'drift_reference', 'vm.pilot_candidate', 'gap_fill_share']:
        assert token in nb01, token
    assert 'radiation_supplement' in nb00 and 'solar_radiation_downwards' in nb00 and 'downwards_hourly' not in nb00
    assert 'strd' not in nb00.lower() and 'thermal_radiation_downwards' not in nb00                  # longwave is deliberately not extracted


def test_raw_indices_and_the_gam_wlc_comparison_are_wired_into_the_analysis():
    nb01 = '\n'.join(_cells(M01))
    for token in ['cmp_.static_signal_diagnostics', 'cmp_.vegetation_timescales', 'cmp_.plot_vegetation_signal', 'cmp_.headline_table', 'cmp_.compare_kinds', 'cmp_.plot_comparison',
                  'vm.switch_index_kind', 'fit_operational', 'RUN_COMPARISON', 'index_comparison_difference.csv', 'wlc_spec']:
        assert token in nb01, token
    assert nb01.index('cmp_.compare_kinds') < nb01.index('abl.run_ablation')          # the decision comes before the ablation
    assert nb01.index('abl.run_ablation') < nb01.index("'07c_roc_threshold'")


def test_static_level_validity_checks_are_wired_in():
    nb01 = '\n'.join(_cells(M01))
    for token in ['ind.static_stability', 'ind.static_shift', 'static_shift_since_baseline.csv', "'static_levels'"]:
        assert token in nb01, token


def test_vegetation_timescales_are_described_and_diagnosed_in_the_notebook():
    cells = json.loads(M01.read_text())['cells']
    everything = '\n'.join(''.join(c['source']) for c in cells)                          # markdown and code
    for token in ['`*_3`, `*_6`', 'same 2001–2020 baseline as SPI', 'vegetation_timescales.csv']:
        assert token in everything, token
    assert '_LEVEL' not in everything


def test_paper_figures_are_written_after_every_result_they_draw():
    cells = json.loads(M01.read_text())['cells']
    code = '\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code')
    for token in ['paper_figures as pf', 'PAPER_FIG_DIR', 'pf.benchmark_auroc', 'pf.roc_curves', 'pf.gam_partial_effects',
                  'pf.agreement_maps', 'pf.event_timeseries', 'pf.write_captions()']:
        assert token in code, token
    first = code.index('pf.study_area_events')
    for prior in ['bench_loeo = vm.benchmark_table', "df_ref['detect_tag']", 'def event_series', 'op = fit_operational']:
        assert code.index(prior) < first, prior
