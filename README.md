# CADI: Combined Agricultural Drought Indicator (analysis code)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25086854.svg)](https://doi.org/10.5281/zenodo.25086854)

Code for the paper *A Combined Agricultural Drought Indicator (CADI) for Screening Reported El Niño Impacts in the Philippines* (Remote Sensing Applications: Society and Environment, manuscript RSASE-D-26-02845).

CADI is a report-aligned screening indicator. It ranks Philippine provinces by how likely they are to have recorded El Niño crop damage, using monthly Earth-observation and reanalysis indicators. It is not a forecast and not a measure of drought severity or loss.

## Contents

| Path | What it does |
|---|---|
| `analysis/Module00_DataExtraction.ipynb` | Google Earth Engine extraction: province x month table of raw bands and per-pixel indices (MODIS C6.1, IMERG V07, ERA5-Land, TerraClimate) |
| `analysis/Module01_DroughtAnalysis.ipynb` | Indicator computation, screening, nested leave-one-event-out selection and GAM fitting, benchmarks, baselines, sensitivity and ablation analyses, paper figures |
| `analysis/README.md` | Design decisions and run notes |
| `common/` | Shared library (indicators, labels, validation, ablation, figures) |
| `tests/` | Offline tests: `python -m pytest tests` |

## Data

- **Environmental inputs** are public and are read through Google Earth Engine. Collection IDs are listed in Table 1 of the paper and in Module00.
- **Damage records** come from the Department of Agriculture (DA) El Niño damage reports. They are not public and are not included in this repository.

## Running

1. Run `Module00_DataExtraction.ipynb` (needs an Earth Engine account). It writes `province_monthly_raw.parquet` and the supplementary parquet files.
2. Run `Module01_DroughtAnalysis.ipynb` (Colab or local Python 3.10+, see `requirements.txt`). Outputs go to `report/`.

## Citation

If you use this code, please cite the paper and the archived release: https://doi.org/10.5281/zenodo.25086854

## License

MIT (see `LICENSE`).
