# Analysis modules

```
Module00_DataExtraction.ipynb   Earth Engine extraction  ->  province x month table (raw bands, per-pixel indices, ENSO)
Module01_DroughtAnalysis.ipynb  drought analysis and CADI formulation  ->  selected indicators, CADI, validation, benchmarks
```

Module00 only extracts and derives indices; it contains no labels, selection or CADI. Module01 reads its output and does everything else. Shared code lives in `../common/`.

## CADI development and benchmarking framework

![CADI development and benchmarking framework](cadi_framework.png)

| Stage | What it does | Where |
|---|---|---|
| Candidate pool | ~54 multisource indicators, published indices or calendar-month standardized anomalies only (meteorological, hydrological, soil moisture, evaporative, thermal, vegetation), grouped into drought factors | `common/factors.py`, `common/indicators.py` |
| Screening and composite score | effect size, temporal AUROC and event-grouped permutation importance, equal weights, fitted on training events only | `common/validation.py` |
| 1. Indicator selection | **S1** one indicator per factor (baseline) vs **S2** top-k after |Spearman| < 0.70 de-correlation (primary, k = 4 since 6 Dec 2026; 6 and 8 are sensitivity). Factors are reported, not constrained | `select_indices`, `factor_coverage` |
| 2. Index construction | **GAM** (primary), **WLC** (weights from the training-fold logistic coefficients), **PLS**, **XGBoost**; training-only scaling | `_fit_gam_scorer`, `_fit_other_scorer` |
| 3. Internal validation | nested leave-one-event-out (plus temporal transfer 2019 / 2024 and island-group blocks); AUROC, AUPRC, MCC, sensitivity, specificity, selection stability; province-cluster bootstrap CIs | `run_scheme`, `validation_report` |
| 4. Benchmarking | same labels, units, windows, folds and metrics for the stand-alone (external) indices SPI-3, SPEI-3, VHI, PDSI (TerraClimate) and SVTR, plus the province-frequency and equal-weight baselines; each index is scored as is (fixed bounds, a-priori dry direction), only its threshold is chosen on the training events | `run_scheme(baselines=True, benchmarks=BENCHMARK_INDICES)`, `benchmark_table` (VCI and SSMI are not yet benchmarked) |
| Final CADI | pre-specified decision rule: predictive performance, agricultural relevance, temporal consistency, interpretability | see the methods outline |

SMAP is not used (it starts in 2015 and covers only 3 of the 7 events).

## Design decisions

- **Purpose:** diagnosis of episode damage, not a forecast with a fixed lead time.
- **Window:** each event is anchored at min(end of April of the report year, end of the episode); the index describes the three months ending there. Other anchors, whole-episode-to-date features and 6- and 9-month windows are sensitivity runs. The windows are pre-registered and are not changed after a run: the 2003–2007 episodes end before April, so their window falls at the episode's tail (the onset of the north-east monsoon rains, which inverts SPI / SPEI / EDDI in 2007). All seven events stay in the primary analysis, and the 2010-onward events (same February–April window) are reported as co-primary.
- **Labels:** Department of Agriculture damage report (confidential: stays on Drive, never committed). Affected = any recorded damage (listed in the report); not listed = normal. Area cutoffs are sensitivity runs.
- **Nesting rule:** everything estimated from data (effect sizes, importances, selection, scaling, weights, hyperparameters, threshold) is fitted on the training events of each fold only.
- **Threshold:** Youden's J, chosen on the out-of-fold scores of the training events; the WLC score is first Platt-calibrated on the training rows of every fit so the inner and outer models share one probability scale (the earlier cost-weighted rule with sensitivity / specificity floors is an ablation).
- **Sources:** rainfall from IMERG (complete, current); ET/PET/ESI/ETI/EDDI from ERA5-Land because MOD16 ends early; all thermal features, including the thermal half of VHI, from ERA5-Land skin and air temperature (the MODIS Terra LST drifted from 2021); MODIS only for the vegetation and land-surface anomalies (EVI, LAI, FAPAR, kNDVI, LSWI (formerly called NDWI), NMDI, BSI, each as an SPI-style standardised anomaly at 1, 3 and 6 months, `*_ANOM`, `*_3`, `*_6`, against the same 2001–2020 baseline as SPI; they replaced the trailing 2 / 5 / 10-year province levels; the fixed 2001–2020 levels drifted with the MODIS Terra orbit from 2021 and are kept as diagnostics only, not candidates). A candidate needs ≥ 60 % coverage in every event window, so CADI and the benchmarks score the same province-events. Source currency is measured and reported (`data_currency.csv`), and ERA5 downward solar radiation is screened as a pilot. PDSI comes from TerraClimate (Module00, Section 12, `pdsi_supplement.parquet`) and is used only as a benchmark, never as a candidate. A single ESI, computed as Anderson et al. (2011) define it: the standardized anomaly of ET / PET. Added 5 Dec 2026 after the freeze: TVDI (Sandholt et al. 2002; Module00 Section 15 from the Section 13 pixel LST and pixel NDVI, no new extraction), LSWI (Xiao et al. 2004) and NMDI (Wang & Qu 2007; Module00 Section 14 exports MODIS band 7, `swir2_supplement.parquet`). Added 6 Dec 2026: CWSI (Jackson et al. 1981, theoretical form; Module00 Section 16, MODIS daily LST with ERA5-Land at the view time, `cwsi_supplement.parquet`). **6 Dec 2026 (Space):** NMDI dropped (0 % band-7 coverage in the windows; Section 14 no longer needed); TVDI_ANOM (TVDI standardised per province and calendar month) added beside TVDI; root-zone soil moisture is the published thickness-weighted 0–100 cm ERA5-Land mean (0.07 / 0.21 / 0.72 of layers 1–3; Gu et al. 2025, Qiao et al. 2026; Module00 Section 17 → `rzsm_supplement.parquet`, which Module01 requires); S2 selects the top 4. **9 Dec 2026 (Space):** the pool is expanded for the revision (a-priori rule: a peer-reviewed or operational index, physically linked to agricultural drought, computable 2001–2024 from data already extracted; `ind.expansion_indices`, no new extraction): VSDI (Zhang et al. 2013; 1 − [(SWIR − BLUE) + (RED − BLUE)], Soil Moisture), VSMI (½ VCI + ½ SMI, VHI's construction with root-zone soil moisture in place of TCI, Vegetation) and CWSI_ANOM (CWSI z per province and calendar month, Evaporative); raw TVDI and TVDI_ANOM are both candidates again. SVTR (NDVI / LST[K] z per province and calendar month, the Philippine index used by SARAi / PhilSA) is a benchmark only. Ablation rows `pre_expansion_pool`, `tvdi_anom_only`, `tvdi_level_only`, `tvdi_excluded`.
- **Published indices only (5 Dec 2026):** every candidate is a published index or a calendar-month standardized anomaly of a physical variable (cited as a method, as in SPI and the SVI). SSRI and ETI (no published index), SM_ANOM (SM_ZSCORE carries the same variable as the published SSI) and LST_TA_ANOM are still computed as diagnostics but are not candidates (`common/factors.py`).
- **No growing-season mask:** it was empty in the window for most province-events.

## Running

1. Run `Module00_DataExtraction.ipynb` until every month is extracted (it stops and lists missing months otherwise). It writes `province_monthly_raw.parquet` and `province_cropland_area.parquet`.
2. Run `Module01_DroughtAnalysis.ipynb`. Switches `RUN_FORWARD`, `RUN_BLOCK`, `RUN_SENSITIVITY`, `RUN_WINDOWS`, `RUN_ABLATION` and `N_MC` in the configuration cell control the long steps. Since the 4 Dec 2026 speed-up (an exact, batched permutation importance and memoised index fits; the numbers are unchanged) one leave-one-event-out validation takes about a minute and the sensitivity and ablation sections roughly 15-25 minutes together on a standard Colab runtime (12 minutes on a test machine), against 4-5 hours before.
3. Outputs go to `report/` (figures and CSV tables, including `gam_specification.csv`, `gam_fit_diagnostics.csv`, `drought_factors.csv`, `validation_*.csv`, `ablation_selection.csv`) and `notebooks/artefacts/cadi_gam_bundle.joblib`.
4. The **paper figures** (print size, 13 in wide with 15–21 pt text, 300 dpi PNG + PDF, draft captions in `figure_captions.md`) are written by the last section to `PAPER_FIG_DIR`: on Colab `MyDrive/AI-Drought/paper/figures` (copy that folder to `D:\LeadsAgri\Drought\paper\figures`), when run locally from `project/analysis` straight to `../../paper/figures`. The figure code is `common/paper_figures.py`.

## Tests

`python -m pytest tests` runs the offline tests (aggregation maths, indicators, labels, nested validation, ablation, extraction bookkeeping and the notebook contracts).
