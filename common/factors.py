"""Drought factors: the single place that says which variable and which indicator belongs to which factor.

Agricultural drought is treated as a step-by-step process in which different factors act: a precipitation
deficit (meteorological), reduced runoff and storage (hydrological), drying soil (soil moisture), reduced
and demanded evapotranspiration (evaporative), heat stress (thermal), and finally the crop's response
(vegetation).  Land-surface characteristics such as bare-soil exposure are described but are not drought
factors and are never selected.

Everything else (indicator computation, category assignment in the selection, colours, tables) reads this
registry, so a variable is assigned in exactly one place.
"""
from dataclasses import dataclass

#: vegetation / land-surface indices.  Each enters as SPI-style standardised anomalies at three accumulation timescales:
#: ``<name>_ANOM`` (1 month: the calendar-month anomaly against the baseline), ``<name>_3`` and ``<name>_6`` (the mean of the
#: last 3 and 6 months, standardised per province and calendar month against the same 2001-2020 baseline as SPI, see
#: ``VEG_SCALES``).  ``<name>_STATIC`` (the province's mean over the whole baseline) is kept as a diagnostic only, see
#: ``STATIC_CANDIDATES``.  The raw event-window value is not a candidate: it mixes the province's level with the season of the
#: window.  MSI (= SWIR / NIR) is left out because LSWI = (1 - MSI) / (1 + MSI) is a monotone transform of it (r = 0.997).
#: LSWI (Xiao et al. 2004) is (NIR - SWIR) / (NIR + SWIR) with MODIS band 6 (1640 nm); it was called NDWI here until 5 Dec 2026
#: (Gao's 1996 NDWI uses 1240 nm, MODIS band 5, which is not extracted), so the values are unchanged, only the name.
#: NMDI (Wang & Qu 2007) = (NIR - (SWIR - SWIR2)) / (NIR + (SWIR - SWIR2)) needs MODIS band 7 (2130 nm, ``SWIR2``) from the
#: Module00 Section 14 supplement; without it NMDI is not computed and is simply not a candidate.  Its dry direction differs
#: between bare soil (high = dry) and vegetation (low = dry), so the models learn it on the training events.
#: NMDI was dropped from the candidates on 6 Dec 2026 (Space): the Section 14 band-7 supplement had 0 % coverage in the event
#: windows.  ``indicators`` still computes the raw NMDI when a ``SWIR2`` column is present, but no NMDI anomaly is a candidate.
VEG_BASES = ('EVI', 'LAI', 'FAPAR', 'kNDVI', 'LSWI', 'BSI')
#: accumulation timescales (months) of the vegetation anomalies ``<name>_<k>``, built exactly like SPI-k: the k-month mean of
#: the monthly index (all k months required), standardised per province and calendar month against the baseline.  The canopy
#: responds to a water deficit with a lag of one to several months, so a 3- and a 6-month accumulation describe the crop
#: response to the episode; the 1-month value is the existing ``<name>_ANOM`` (no separate ``<name>_1``), whose single
#: 16-day / 8-day composites are the noisiest (cloud).  These replace the trailing 2 / 5 / 10-year province levels
#: (``*_LEVEL<N>``) of PR #29: a level describes the exposure, not the episode, and its 5- and 10-year windows could not be
#: built for the early events.  3 and 6 months keep every candidate available for all seven events (2003-2024; MCD15A3H LAI /
#: FAPAR start in July 2002) and keep the pool small for 7 events.
VEG_SCALES = (3, 6)
#: The fixed ``<name>_STATIC`` levels are still computed (for the stability / shift diagnostics) but are NOT candidates.
#: Their 2001-2020 mean no longer describes many provinces: since 2021 BSI, EVI and NDWI have moved by |z| > 3.5 in 22-29 of
#: 76 provinces (``indicators.static_shift``), in line with the MODIS Terra orbit drift that already ruled out the Terra LST,
#: and the 2 Dec ablation without them scored at least as well (AUROC 0.775 against 0.767).
STATIC_CANDIDATES = False
#: Published indices only (Space, 5 Dec 2026).  A candidate is either a published index (SPI, SPEI, RDI, SRI, soil-moisture
#: percentile = SMI, SSI = SM_ZSCORE, ESI as Anderson et al.'s standardized ET/PET anomaly, EDDI, TCI, VCI, VHI, the SVI-type
#: vegetation anomalies, run duration / severity) or a calendar-month standardized anomaly of a physical variable cited as a
#: method (TMAX, VPD, skin temperature, MODIS LST).  Not candidates any more, still computed as diagnostics:
#: SSRI (SRI method on sub-surface runoff, no published index), ETI (percentile of ET, no published index), SM_ANOM (an
#: unstandardized departure; SM_ZSCORE carries the same variable as the published SSI) and LST_TA_ANOM (removed by Space).
#: Added on 5 Dec 2026 after the freeze (Space): TVDI (Sandholt et al. 2002; Module00 Section 15 supplement, Soil Moisture
#: factor), LSWI (Xiao et al. 2004; the former NDWI) and NMDI (Wang & Qu 2007; needs the Section 14 SWIR2 supplement).
#: Added on 6 Dec 2026 (Space): CWSI (Jackson et al. 1981, theoretical form; MODIS daily LST + ERA5-Land at the view time,
#: Module00 Section 16 supplement, Evaporative factor: the canopy's transpiration deficit).
#: Added on 6 Dec 2026 (Space): TVDI_ANOM, the TVDI standardised per province and calendar month (z, 2001-2020 baseline),
#: as a candidate beside the raw TVDI.  Root-zone soil moisture (SMI, SM_ZSCORE) now uses the published thickness-weighted
#: 0-100 cm ERA5-Land mean (``ee_aggregation.RZSM_LAYER_WEIGHTS``; Module00 Section 17).
#: Added on 9 Dec 2026 (Space; the pool was expanded for the revision, a-priori rule: a peer-reviewed or operational index,
#: physically linked to agricultural drought, computable 2001-2024 from the MODIS / ERA5-Land data already extracted):
#:   VSDI       Visible and Shortwave-infrared Drought Index (Zhang et al. 2013), 1 - [(SWIR - BLUE) + (RED - BLUE)] from
#:              MODIS MOD09A1 bands 6, 3 and 1; soil and canopy water content (Soil Moisture factor), low = dry
#:   VSMI       0.5 VCI + 0.5 SMI: Kogan's VHI construction with the thermal half (TCI) replaced by the root-zone soil-moisture
#:              percentile, i.e. vegetation condition together with the water available to it (Vegetation factor), low = dry
#:   CWSI_ANOM  CWSI standardised per province and calendar month (z), as TVDI_ANOM (Evaporative factor), high = stress
#: SVTR (Standardized Vegetation-Temperature Ratio, NDVI / LST[K] z-scored per province and calendar month; developed in the
#: Philippines and used by SARAi / PhilSA) is computed as an external BENCHMARK only (``validation.BENCHMARK_INDICES``),
#: never a candidate.
#: Which product the temperature indicators (and the thermal half of VHI) come from: 'modis' or 'era5'.
#:   'era5'  : ERA5-Land skin temperature (SKT_ANOM, TCI) and daily maximum 2 m air temperature (TMAX_ANOM): the thermal set of
#:             the 5 Dec 2026 frozen run (pooled LOEO AUROC 0.70, before the published-only pool).  Kept as the check.
#:   'modis' : MODIS Terra + Aqua 1 km land surface temperature (MOD11A2 / MYD11A2, Module00 Section 13): LST_ANOM (mean of the
#:             four overpasses), LST_DAY_ANOM (daytime, the observed analogue of TMAX) and TCI from daytime LST (Kogan's TCI).
#:             LST_TA_ANOM (daytime LST minus ERA5 maximum air temperature) is still computed but is NOT a candidate (5 Dec 2026).
#:             VPD stays ERA5 (no MODIS equivalent).
#: Both sets are computed whenever the data exist; the switch only decides which set is the candidate pool, which one TCI / VHI
#: use, and which temperature index gets duration / severity metrics.  Set it with ``set_thermal_source``.
THERMAL_SOURCES = ('modis', 'era5')
THERMAL_SOURCE = 'era5'
THERMAL_CANDIDATES = {
    'era5': ['SKT_ANOM', 'TCI', 'VPD_ANOM', 'TMAX_ANOM'],
    'modis': ['LST_ANOM', 'TCI', 'VPD_ANOM', 'LST_DAY_ANOM'],
}
#: the temperature index that also gets run-theory duration / severity metrics (``indicators.run_bases``)
THERMAL_RUN_BASE = {'era5': 'SKT_ANOM', 'modis': 'LST_ANOM'}


#: the candidates added on 9 Dec 2026 (the ablation row 'pre_expansion_pool' removes them)
EXPANSION_2026_12_09 = ('VSDI', 'VSMI', 'CWSI_ANOM')


def set_thermal_source(source):
    """Choose the product of the temperature indicators for everything that reads this registry ('modis' | 'era5')."""
    global THERMAL_SOURCE
    if source not in THERMAL_SOURCES:
        raise ValueError(f'thermal source must be one of {THERMAL_SOURCES}, not {source!r}')
    THERMAL_SOURCE = source
    return source


def thermal_source(source=None):
    s = THERMAL_SOURCE if source is None else source
    if s not in THERMAL_SOURCES:
        raise ValueError(f'thermal source must be one of {THERMAL_SOURCES}, not {s!r}')
    return s


#: processing order of the selectable factors, upstream to downstream
FACTOR_ORDER = ('Meteorological', 'Hydrological', 'Soil Moisture', 'Evaporative', 'Thermal', 'Vegetation')

RUN_PREFIXES = ('SEV_', 'DUR_')          # duration / severity metrics inherit their base's factor
SCALES = (1, 3, 6)                                         # accumulation windows (months) of the candidates


@dataclass(frozen=True)
class Factor:
    name: str
    process: str                 # what physical process the factor represents
    raw: tuple                   # variables of the monthly province table that feed its indicators
    exact: tuple = ()            # indicator names assigned to the factor
    prefixes: tuple = ()         # indicator families assigned to the factor (matched on the upper-cased name)
    selectable: bool = True


FACTORS = {
    'Meteorological': Factor(
        'Meteorological', 'precipitation supply relative to atmospheric water demand',
        raw=('Rainfall_mm', 'PET_ERA5_mm'), prefixes=('SPI', 'SPEI', 'RDI')),
    'Hydrological': Factor(
        'Hydrological', 'runoff and sub-surface storage deficit',
        raw=('SRO_mm', 'SSRO_mm'), prefixes=('SRI', 'SSRI')),
    'Soil Moisture': Factor(
        'Soil Moisture', 'root-zone water available to the crop',
        raw=('RZSM', 'SWIR', 'BLUE', 'RED'), exact=('SMI', 'SM_ZSCORE', 'SM_ANOM', 'TVDI', 'TVDI_ANOM', 'VSDI')),
    'Evaporative': Factor(
        'Evaporative', 'actual evapotranspiration against evaporative demand',
        raw=('ET_ERA5_mm', 'PET_ERA5_mm'), exact=('ETI', 'ESI', 'CWSI', 'CWSI_ANOM'), prefixes=('EDDI',)),
    'Thermal': Factor(
        'Thermal', 'heat stress and atmospheric dryness',
        raw=('SKT', 'temp_2m_max', 'VPD_kPa', 'LST_Day_Terra', 'LST_Night_Terra', 'LST_Day_Aqua', 'LST_Night_Aqua'),
        exact=('TCI',), prefixes=('SKT', 'VPD', 'TMAX', 'LST', 'TCI_')),
    'Vegetation': Factor(
        'Vegetation', 'canopy greenness, canopy water and bare-soil exposure (the crop response and land surface)',
        raw=('EVI', 'NDVI', 'Lai', 'Fpar', 'RED', 'BLUE', 'NIR', 'SWIR', 'SKT'),
        exact=('VCI', 'VHI', 'VSMI'),
        prefixes=('EVI_', 'LAI_', 'FAPAR_', 'KNDVI_', 'LSWI_', 'NMDI_', 'NDWI_', 'BSI_', 'VHI_')),
}

#: Where each factor's data come from.  Choices rest on the measured currency of each source in the extraction
#: (``report/data_currency.csv``): GPM IMERG rainfall and every MODIS reflectance / vegetation product were current to the latest
#: month, but Terra's overpass-time drift made its LST inconsistent from 2021 on; ERA5-Land provides evapotranspiration, potential evaporation, soil moisture, runoff, 2 m temperature and VPD
#: within days; only the MODIS ET / PET (MOD16) product ended months earlier, so ERA5-Land supplies those variables.
SOURCES = {
    'Meteorological': 'GPM IMERG rainfall with ERA5-Land potential evaporation',
    'Hydrological': 'ERA5-Land runoff',
    'Soil Moisture': 'ERA5-Land root-zone soil water (thickness-weighted 0-100 cm, layers 1-3); TVDI from MODIS LST and NDVI; VSDI from MODIS MOD09A1 reflectance',
    'Evaporative': 'ERA5-Land evaporation and potential evaporation (the MODIS MOD16 product ends months earlier); CWSI from MODIS daily LST with ERA5-Land at the view time',
    'Thermal': 'ERA5-Land skin temperature, daily maximum 2 m temperature and vapour pressure deficit (the MODIS Terra LST was dropped: its overpass time has drifted since 2020)',
    'Vegetation': 'MODIS MOD13A1 / MOD09A1 / MCD15A3H (VIIRS VNP13 / VNP09 / VNP15 is the planned continuation of Terra); VHI also uses ERA5-Land skin temperature',
}
#: ``SOURCES`` entries that change when the temperature indicators come from MODIS (``sources``)
SOURCES_MODIS = {
    'Thermal': ('MODIS Terra + Aqua land surface temperature (MOD11A2 / MYD11A2, 1 km, four overpasses; national monthly level '
                'anchored to ERA5-Land from March 2020, when the overpass times began to drift) with ERA5-Land vapour pressure deficit; '
                'LST minus ERA5-Land maximum air temperature'),
    'Vegetation': 'MODIS MOD13A1 / MOD09A1 / MCD15A3H; VHI uses the MODIS daytime LST TCI',
}


def sources(source=None):
    """Factor -> data source text for the active (or given) thermal source."""
    return {**SOURCES, **(SOURCES_MODIS if thermal_source(source) == 'modis' else {})}


def strip_run_prefix(name):
    for p in RUN_PREFIXES:
        if name.startswith(p):
            return name[len(p):], p
    return name, ''


def factor_of(name):
    """Factor an indicator belongs to (``'Unclassified'`` if it is in none).  Duration / severity metrics and
    standardised ('_Z') copies belong to the factor of the index they are built on."""
    base, _ = strip_run_prefix(name[:-2] if name.endswith('_Z') else name)
    b = base.upper()
    for f in FACTORS.values():
        if b in f.exact or b.startswith(f.prefixes):
            return f.name
    return 'Unclassified'


def selectable(name):
    f = FACTORS.get(factor_of(name))
    return bool(f and f.selectable)


def indicator_names(scales=SCALES, thermal=None):
    """All candidate indicators, grouped by factor (the run metrics are added by the caller).  ``thermal`` ('modis' | 'era5',
    default ``THERMAL_SOURCE``) picks the temperature candidates."""
    k = tuple(scales)
    return {
        'Meteorological': [f'{n}_{s}' for n in ('SPI', 'SPEI', 'RDI') for s in k],
        'Hydrological': [f'SRI_{s}' for s in k],
        'Soil Moisture': ['SMI', 'SM_ZSCORE', 'TVDI', 'TVDI_ANOM', 'VSDI'],
        'Evaporative': ['ESI', 'CWSI', 'CWSI_ANOM'] + [f'EDDI_{s}' for s in k],
        'Thermal': list(THERMAL_CANDIDATES[thermal_source(thermal)]),
        'Vegetation': (['VCI', 'VHI', 'VSMI'] + [f'{n}_ANOM' for n in VEG_BASES]
                       + [f'{n}_{k}' for k in VEG_SCALES for n in VEG_BASES]
                       + ([f'{n}_STATIC' for n in VEG_BASES] if STATIC_CANDIDATES else [])),
    }


def candidates(scales=SCALES, run_bases=(), thermal=None):
    """Flat candidate list (indicators + duration / severity metrics of ``run_bases``)."""
    out = [c for cols in indicator_names(scales, thermal).values() for c in cols]
    return out + [f'{p}{b}' for b in run_bases for p in RUN_PREFIXES]


def table(columns=None):
    """Factor -> process, raw variables and indicators (for the Methods table)."""
    import pandas as pd
    cols = list(columns) if columns is not None else candidates()
    rows = []
    for name, f in FACTORS.items():
        members = [c for c in cols if factor_of(c) == name and not c.startswith(RUN_PREFIXES)]
        rows.append({'factor': name, 'process': f.process, 'selectable': f.selectable,
                     'raw variables': ', '.join(f.raw), 'indicators': ', '.join(members)})
    return pd.DataFrame(rows)
