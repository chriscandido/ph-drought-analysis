"""Earth Engine helpers that aggregate source data to calendar months correctly.

Why this module exists
----------------------
The extraction notebooks used shortcuts that silently mis-scale the data:

* ERA5-Land ``HOURLY`` accumulated bands (runoff, PET, precipitation) reset at
  00 UTC every day, so ``collection.sum()`` adds *running totals* and
  over-counts.  Earth Engine ships ``*_hourly`` bands (the hour-to-hour
  difference); those are the ones that can be summed.
* MOD16A2GF ET/PET are *period totals* (kg m-2 per 8 days), but they were
  averaged and labelled "mm/month".
* 8/16-day MODIS composites were averaged with equal weight over a padded
  window, regardless of how many days of each composite fall in the month.
* Relative humidity was computed from the monthly-mean T and Td (RH of the
  mean is not the mean of the hourly RH).
* ``filterDate(month_start, last_day_of_month)`` drops the last day because
  the end date is exclusive.
* Several fall-backs replaced missing data by 0 or by an earlier month.

Everything here keeps a pixel *masked* when coverage of the month is too low
instead of inventing a value.  ``overlap_days_py`` is a plain-Python mirror of
the server-side overlap maths so the weighting rule can be unit-tested offline.
"""
import ee

from common.composite_weights import COMPOSITE_DAYS, overlap_days_py  # noqa: F401  (re-exported)

MS_PER_DAY = 86400000.0


# ──────────────────────────────────────────────────────────────────────────────
# Server-side building blocks
# ──────────────────────────────────────────────────────────────────────────────
def _empty_like(band_names):
    """Fully-masked image carrying ``band_names`` (safe for empty collections)."""
    band_names = ee.List(band_names)
    return (ee.Image.constant(ee.List.repeat(0, band_names.size()))
            .rename(band_names).updateMask(ee.Image(0)))


def tag_overlap(ic, nominal_days, m0, m1):
    """Keep composites overlapping [m0, m1) and tag ``ov_days`` / ``period_days``."""
    m0ms, m1ms = m0.millis(), m1.millis()

    def _tag(img):
        s = ee.Number(img.get('system:time_start'))
        next_year = ee.Date.fromYMD(ee.Date(s).get('year').add(1), 1, 1).millis()
        e = s.add(nominal_days * MS_PER_DAY).min(next_year)
        ov = e.min(m1ms).subtract(s.max(m0ms)).max(0).divide(MS_PER_DAY)
        return img.set({'ov_days': ov, 'period_days': e.subtract(s).divide(MS_PER_DAY)})

    pad = ic.filterDate(m0.advance(-nominal_days, 'day'), m1)
    return pad.map(_tag).filter(ee.Filter.gt('ov_days', 0))


def composite_aggregate(ic, nominal_days, m0, m1, prorate_total=False, min_coverage=0.5):
    """Overlap-weighted monthly aggregate of fixed-length composites.

    prorate_total=False : value is a rate/state (EVI, LST, LAI, LE, reflectance)
                          -> overlap-weighted mean.
    prorate_total=True  : value is a total over the composite period
                          (MOD16 ET/PET, kg m-2 per period)
                          -> per-day rate x days in month.

    Masked composites (QA) drop out of both numerator and denominator; the
    pixel is masked if valid composites cover < ``min_coverage`` of the month.
    """
    bands = ic.first().bandNames()
    tagged = tag_overlap(ic, nominal_days, m0, m1)
    ndays = m1.difference(m0, 'day')

    # Everything is cast to float: band types are inferred per image from the value range (e.g. MOD09A1 reflectance
    # gives Float<-65536, 65534> for one composite and Float<-262144, 262136> for another), and ``ImageCollection.sum``
    # refuses a collection whose images disagree ("Expected a homogeneous image collection").
    def _num(img):
        w = ee.Number(img.get('ov_days'))
        v = img.toFloat().unmask(0)
        if prorate_total:
            v = v.divide(ee.Number(img.get('period_days')))
        return v.multiply(img.mask().toFloat()).multiply(w).toFloat()

    def _den(img):
        return img.mask().toFloat().multiply(ee.Number(img.get('ov_days'))).toFloat()

    num = tagged.map(_num).sum()
    den = tagged.map(_den).sum()
    out = num.divide(den)
    if prorate_total:
        out = out.multiply(ndays)
    out = out.updateMask(den.divide(ndays).gte(min_coverage))
    return ee.Image(ee.Algorithms.If(tagged.size().gt(0), out, _empty_like(bands)))


def regular_sum(ic, bands, m0, m1, step_hours, min_coverage=0.9, shift_hours=0):
    """Sum of a regularly-sampled accumulation (hourly / half-hourly / daily).

    Steps with no data are filled with the mean of the valid steps
    (``expected / n_valid``); the pixel is masked when fewer than
    ``min_coverage`` of the expected steps exist.
    """
    sub = (ic.filterDate(m0.advance(shift_hours, 'hour'), m1.advance(shift_hours, 'hour'))
             .select(bands))
    expected = m1.difference(m0, 'hour').divide(step_hours)
    n = sub.count()
    total = sub.sum().multiply(expected).divide(n)
    out = total.updateMask(n.gte(expected.multiply(min_coverage)))
    names = ee.List(bands) if isinstance(bands, (list, tuple)) else ee.List([bands])
    return ee.Image(ee.Algorithms.If(sub.size().gt(0), out, _empty_like(names)))


def daily_totals_from_hourly(hourly_ic, band, m0, m1):
    """ImageCollection of per-day totals built from an hourly increment band."""
    days = ee.List.sequence(0, m1.difference(m0, 'day').subtract(1))

    def _day(d):
        d0 = m0.advance(d, 'day')
        return (hourly_ic.filterDate(d0, d0.advance(1, 'day')).select(band).sum()
                .set('system:time_start', d0.millis()))

    return ee.ImageCollection(days.map(_day))


def _unless_empty(ic, out, name):
    """``out`` renamed to ``name``, or a fully masked ``name`` image when the collection has no images.

    A month a source has not published yet (CHIRPS / IMERG lag) gives an empty daily collection; server-side
    ``toList(0)`` / empty ``sum()`` would fail the whole computation, so those months come back masked (NaN)."""
    return ee.Image(ee.Algorithms.If(ic.size().gt(0), out.select([0]).rename(name), _empty_like([name])))


def rain_days(daily_ic, threshold_mm=1.0, name='RainDays'):
    """Number of days with precipitation >= threshold (masked if the collection is empty)."""
    return _unless_empty(daily_ic, daily_ic.map(lambda i: i.gte(threshold_mm)).sum(), name)


def max_dry_spell(daily_ic, threshold_mm=1.0, name='CDD'):
    """Longest run of consecutive days below ``threshold_mm`` (CDD); masked if the collection is empty."""
    def _step(img, acc):
        acc = ee.Dictionary(acc)
        dry = ee.Image(img).lt(threshold_mm)
        cur = ee.Image(acc.get('cur')).add(1).multiply(dry)
        return ee.Dictionary({'cur': cur, 'mx': ee.Image(acc.get('mx')).max(cur)})

    zero = ee.Image.constant(0)
    res = ee.Dictionary(daily_ic.sort('system:time_start').iterate(_step, ee.Dictionary({'cur': zero, 'mx': zero})))
    return _unless_empty(daily_ic, ee.Image(res.get('mx')), name)


# ──────────────────────────────────────────────────────────────────────────────
# Projection helpers
# ──────────────────────────────────────────────────────────────────────────────
def harmonize_fine(img, ref_projection, reproject):
    """Fine (<= 1 km) -> target grid by *area mean*, not by interpolation."""
    return (img.setDefaultProjection(ref_projection)
               .reduceResolution(ee.Reducer.mean(), maxPixels=64)
               .reproject(**reproject))


def harmonize_coarse(img, reproject):
    """Coarse (>= 9 km reanalysis / IMERG) -> target grid, bilinear."""
    return img.resample('bilinear').reproject(**reproject)


# ──────────────────────────────────────────────────────────────────────────────
# Sources and monthly builder
# ──────────────────────────────────────────────────────────────────────────────
ERA5_FLUX_BANDS = ['surface_runoff_hourly', 'sub_surface_runoff_hourly',
                   'potential_evaporation_hourly', 'total_evaporation_hourly',
                   'total_precipitation_hourly']

ERA5_MONTHLY_BANDS = [
    'temperature_2m', 'temperature_2m_min', 'temperature_2m_max', 'skin_temperature',
    'surface_pressure', 'surface_net_solar_radiation_sum',
    'surface_net_thermal_radiation_sum',
    'volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2',
    'volumetric_soil_water_layer_3', 'volumetric_soil_water_layer_4',
]

#: Bands written by ``build_month_image`` (training extraction + inference).
MONTHLY_BANDS = [
    # ERA5-Land monthly state variables
    'temp_2m', 'temp_2m_min', 'temp_2m_max', 'SKT', 'surface_pressure_hPa',
    'net_solar_MJm2', 'net_thermal_MJm2', 'RZSM', 'ERA5_lag_months',
    # ERA5-Land hourly -> month
    'relative_humidity', 'VPD_kPa', 'SRO_mm', 'SSRO_mm', 'PET_ERA5_mm',
    'ET_ERA5_mm', 'Rain_ERA5_mm', 'RainDays_ERA5',
    # MODIS
    'EVI', 'NDVI', 'Fpar', 'Lai', 'LE_Jm2day', 'ET_mm', 'PET_mm',
    'RED', 'NIR', 'BLUE', 'SWIR',
    # Rainfall
    'Rainfall_mm', 'Rain_CHIRPS_mm', 'RainDays_CHIRPS', 'CDD_CHIRPS',
]

_PRODUCT = {'mod13': 'MOD13A1', 'mod11': 'MOD11A2', 'myd11': 'MYD11A2', 'mod16': 'MOD16A2GF',
            'mod09': 'MOD09A1', 'mcd15': 'MCD15A3H'}


def make_sources(aoi, start, end):
    """Build every source collection once (date filters padded for composites)."""
    s = ee.Date(start).advance(-16, 'day')
    e = ee.Date(end).advance(16, 'day')

    def col(cid):
        return ee.ImageCollection(cid).filterBounds(aoi).filterDate(s, e)

    def qa13(i): return i.updateMask(i.select('SummaryQA').lte(1))
    def qa11(i): return i.updateMask(i.select('QC_Day').bitwiseAnd(3).lte(1))   # 00 good, 01 produced but other quality; 10 cloud / 11 not produced are dropped
    def qa16(i): return i.updateMask(i.select('ET_QC').bitwiseAnd(3).eq(0))
    def qa15(i): return i.updateMask(i.select('FparLai_QC').bitwiseAnd(7).lte(1))

    def qa09(i):
        q = i.select('StateQA')
        return i.updateMask(q.bitwiseAnd(3).eq(0).And(q.bitwiseAnd(4).eq(0))
                            .And(q.bitwiseAnd(3 << 8).eq(0)))

    return {
        'mod13': col('MODIS/061/MOD13A1').map(qa13),
        'mod11': col('MODIS/061/MOD11A2').map(qa11),
        'mod16': col('MODIS/061/MOD16A2GF').map(qa16),
        'mod09': col('MODIS/061/MOD09A1').map(qa09),
        'mcd15': col('MODIS/061/MCD15A3H').map(qa15),
        'era5_m': col('ECMWF/ERA5_LAND/MONTHLY_AGGR'),
        'era5_h': col('ECMWF/ERA5_LAND/HOURLY'),
        # IMERG V07 30-min, 'precipitation' in mm/hr
        'imerg': col('NASA/GPM_L3/IMERG_V07').select(['precipitation']),
        # CHIRPS v3 daily (mm/day); first band renamed so the band name is not assumed
        'chirps': col('UCSB-CHC/CHIRPS/V3/DAILY_SAT').map(
            lambda i: i.select([0]).rename('precipitation').copyProperties(i, ['system:time_start'])),
    }


def _magnus_es(t_c):
    """Saturation vapour pressure (hPa), Magnus."""
    return t_c.multiply(17.67).divide(t_c.add(243.5)).exp().multiply(6.112)


def _hourly_humidity(img):
    """Hourly RH (%) and VPD (kPa) so monthly values are means of hourly values."""
    t = img.select('temperature_2m').subtract(273.15)
    td = img.select('dewpoint_temperature_2m').subtract(273.15)
    es, ea = _magnus_es(t), _magnus_es(td)
    rh = ea.divide(es).multiply(100).clamp(0, 100).rename('relative_humidity')
    vpd = es.subtract(ea).max(0).divide(10).rename('VPD_kPa')      # hPa -> kPa
    return rh.addBands(vpd)


#: Root-zone soil moisture from ERA5-Land: the 0-100 cm mean of layers 1-3 (0-7, 7-28, 28-100 cm) weighted by layer
#: thickness (0.07, 0.21, 0.72), as in Gu et al. (2025, Nature Geoscience 18, 709-715, doi:10.1038/s41561-025-01719-y) and
#: Qiao et al. (2026, Communications Earth & Environment 7, 922, doi:10.1038/s43247-026-03834-z).  Layer 4 (100-289 cm) is
#: below the rooting depth of rice and maize.  Until 6 Dec 2026 the code used unpublished weights 0.4 / 0.3 / 0.2 / 0.1 over
#: layers 1-4; a province table extracted before then still holds that RZSM, and Module01 replaces it with the
#: Section 17 supplement (``rzsm_supplement.parquet``, ``RZSM_0_100``).
RZSM_LAYER_WEIGHTS = {'volumetric_soil_water_layer_1': 0.07, 'volumetric_soil_water_layer_2': 0.21,
                      'volumetric_soil_water_layer_3': 0.72}


def rzsm_0_100(e5, name='RZSM'):
    """Thickness-weighted 0-100 cm root-zone soil moisture (m3 m-3) of an ERA5-Land image (``RZSM_LAYER_WEIGHTS``)."""
    img = None
    for band, w in RZSM_LAYER_WEIGHTS.items():
        term = e5.select(band).multiply(w)
        img = term if img is None else img.add(term)
    return img.rename(name)


def build_month_image(dt, src, reproject, max_era5_lag=3, rainfall_source='IMERG'):
    """One image holding every ``MONTHLY_BANDS`` band for the month starting at ``dt``.

    dt         : ee.Date (month start)
    src        : dict from ``make_sources``
    reproject  : kwargs for ``Image.reproject`` (``crs``+``scale`` or ``crs``+``crsTransform``)
    max_era5_lag : months of persistence allowed for ERA5-Land monthly state
                   variables that EE has not published yet; the lag actually used
                   is written to ``ERA5_lag_months`` (-1 = nothing available).
    rainfall_source : which product fills ``Rainfall_mm`` -- 'IMERG' (original
                   feature, 30-min V07, publishes with a multi-month lag) or
                   'CHIRPS' (v3 daily, near-real-time).  ``Rain_CHIRPS_mm`` is
                   always written.  Training and inference MUST use the same value.
    """
    if rainfall_source not in ('IMERG', 'CHIRPS'):
        raise ValueError("rainfall_source must be 'IMERG' or 'CHIRPS'")
    m0, m1 = dt, dt.advance(1, 'month')

    def coarse(img):
        return harmonize_coarse(img, reproject)

    def modis(key, scale=1.0, offset=0.0, bands=None, names=None, prorate=False):
        ic = src[key]
        if bands:
            ic = ic.select(bands)
        agg = composite_aggregate(ic, COMPOSITE_DAYS[_PRODUCT[key]], m0, m1, prorate_total=prorate)
        agg = agg.multiply(scale).add(offset)
        if names:
            agg = agg.select(bands, names)
        return harmonize_fine(agg, src[key].first().projection(), reproject)

    # ── ERA5-Land monthly state variables (explicit lag instead of silent fallback)
    e5_ic = src['era5_m'].select(ERA5_MONTHLY_BANDS)
    exact = e5_ic.filterDate(m0, m1)
    recent = e5_ic.filterDate(m0.advance(-max_era5_lag, 'month'), m0).sort('system:time_start', False)
    e5_raw = ee.Image(ee.Algorithms.If(
        exact.size().gt(0), exact.first(),
        ee.Algorithms.If(recent.size().gt(0), recent.first(), _empty_like(ERA5_MONTHLY_BANDS))))
    lag = ee.Number(ee.Algorithms.If(
        exact.size().gt(0), 0,
        ee.Algorithms.If(recent.size().gt(0),
                         m0.difference(ee.Date(ee.Image(recent.first()).get('system:time_start')), 'month').round(),
                         -1)))
    e5 = coarse(e5_raw)
    temp = e5.select('temperature_2m').subtract(273.15).rename('temp_2m')
    tmin = e5.select('temperature_2m_min').subtract(273.15).rename('temp_2m_min')
    tmax = e5.select('temperature_2m_max').subtract(273.15).rename('temp_2m_max')
    skt = e5.select('skin_temperature').subtract(273.15).rename('SKT')
    pres = e5.select('surface_pressure').divide(100).rename('surface_pressure_hPa')
    nsol = e5.select('surface_net_solar_radiation_sum').divide(1e6).rename('net_solar_MJm2')
    nth = e5.select('surface_net_thermal_radiation_sum').divide(1e6).rename('net_thermal_MJm2')
    rzsm = rzsm_0_100(e5)                     # published thickness weighting, 0-100 cm (RZSM_LAYER_WEIGHTS)
    lag_img = ee.Image.constant(lag).rename('ERA5_lag_months').toFloat()

    # ── ERA5-Land hourly -> month (hourly *increment* bands only)
    h = src['era5_h']
    flux = regular_sum(h, ERA5_FLUX_BANDS, m0, m1, step_hours=1)
    sro = flux.select('surface_runoff_hourly').multiply(1000).rename('SRO_mm')
    ssro = flux.select('sub_surface_runoff_hourly').multiply(1000).rename('SSRO_mm')
    # ERA5 sign convention: evaporation and PET are negative -> report as positive demand
    pet5 = flux.select('potential_evaporation_hourly').multiply(-1000).max(0).rename('PET_ERA5_mm')
    et5 = flux.select('total_evaporation_hourly').multiply(-1000).max(0).rename('ET_ERA5_mm')
    rain5 = flux.select('total_precipitation_hourly').multiply(1000).rename('Rain_ERA5_mm')
    hum = (h.filterDate(m0, m1).select(['temperature_2m', 'dewpoint_temperature_2m'])
            .map(_hourly_humidity).mean())
    daily5 = (daily_totals_from_hourly(h, 'total_precipitation_hourly', m0, m1)
              .map(lambda i: i.multiply(1000)))
    rd5 = rain_days(daily5, name='RainDays_ERA5')

    # ── MODIS: overlap-weighted; MOD16 ET/PET prorated to month totals (mm/month)
    mod13 = modis('mod13', 0.0001, bands=['EVI', 'NDVI'])
    mcd15f = modis('mcd15', 0.01, bands=['Fpar'])
    mcd15l = modis('mcd15', 0.1, bands=['Lai'])
    le = modis('mod16', 0.1, bands=['LE'], names=['LE_Jm2day'])           # daily rate -> weighted mean
    etpet = modis('mod16', 0.1, bands=['ET', 'PET'], names=['ET_mm', 'PET_mm'], prorate=True)
    sr = modis('mod09', 0.0001,
               bands=['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'sur_refl_b06'],
               names=['RED', 'NIR', 'BLUE', 'SWIR'])

    # ── Rainfall: IMERG half-hourly (original feature) + CHIRPS v3 daily
    imerg = regular_sum(src['imerg'], ['precipitation'], m0, m1, step_hours=0.5)
    rain_imerg = imerg.multiply(0.5).rename('Rainfall_mm')                   # mm/hr x 0.5 h per step
    chirps_day = src['chirps'].filterDate(m0, m1)
    rain_chirps = regular_sum(src['chirps'], ['precipitation'], m0, m1, step_hours=24).rename('Rain_CHIRPS_mm')
    if rainfall_source == 'CHIRPS':
        rain_imerg = rain_chirps.rename('Rainfall_mm')
    rd_c = rain_days(chirps_day, name='RainDays_CHIRPS')
    cdd_c = max_dry_spell(chirps_day, name='CDD_CHIRPS')

    coarse_parts = [temp, tmin, tmax, skt, pres, nsol, nth, rzsm, lag_img,
                    hum.select('relative_humidity'), hum.select('VPD_kPa'),
                    sro, ssro, pet5, et5, rain5, rd5,
                    rain_imerg, rain_chirps, rd_c, cdd_c]
    parts = [coarse(p) if i >= 9 else p for i, p in enumerate(coarse_parts)]   # first 9 already on target grid
    parts += [mod13.select('EVI'), mod13.select('NDVI'), mcd15f, mcd15l,
              le, etpet.select('ET_mm'), etpet.select('PET_mm'), sr]

    out = parts[0]
    for p in parts[1:]:
        out = out.addBands(p)
    return out.select(MONTHLY_BANDS).set('system:time_start', dt.millis())


# ──────────────────────────────────────────────────────────────────────────────
# MODIS land surface temperature (supplementary export, Module00 Section 13)
# ──────────────────────────────────────────────────────────────────────────────
#: Bands of ``build_lst_month_image``: Terra (MOD11A2, ~10:30 / 22:30 local) and Aqua (MYD11A2, ~13:30 / 01:30 local)
#: day and night LST in deg C.  Aqua starts on 4 July 2002, so the four-overpass mean exists from then on.
LST_BANDS = ['LST_Day_Terra', 'LST_Night_Terra', 'LST_Day_Aqua', 'LST_Night_Aqua']
LST_MIN_COVERAGE = 0.25          # a pixel-month needs valid 8-day composites covering >= 25 % of the month (one clear composite)


def lst_qc_mask(img, band, qc_band, max_error_bits=1):
    """Keep pixels whose MOD11 / MYD11 mandatory QA is 'good' (00) or 'produced, other quality' (01) AND whose LST error
    flag (bits 6-7) is <= ``max_error_bits`` (0: <= 1 K, 1: <= 2 K).  Cloud (10) and not produced (11) are dropped."""
    qc = img.select(qc_band)
    ok = qc.bitwiseAnd(3).lte(1).And(qc.rightShift(6).bitwiseAnd(3).lte(max_error_bits))
    return img.select(band).updateMask(ok)


def make_lst_sources(aoi, start, end):
    """Quality-masked Terra and Aqua 8-day LST collections, day and night as separate collections."""
    s = ee.Date(start).advance(-16, 'day')
    e = ee.Date(end).advance(16, 'day')
    out = {}
    for sat, cid in (('Terra', 'MODIS/061/MOD11A2'), ('Aqua', 'MODIS/061/MYD11A2')):
        ic = ee.ImageCollection(cid).filterBounds(aoi).filterDate(s, e)
        for part in ('Day', 'Night'):
            out[f'{part}_{sat}'] = (ic.map(lambda i, p=part: lst_qc_mask(i, f'LST_{p}_1km', f'QC_{p}')
                                           .copyProperties(i, ['system:time_start']))
                                    .set('product', 'MOD11A2' if sat == 'Terra' else 'MYD11A2'))
    return out


def build_lst_month_image(dt, lst_src, reproject, min_coverage=LST_MIN_COVERAGE):
    """Monthly MODIS LST (deg C) on the target grid: overlap-weighted mean of the valid 8-day composites, per overpass.

    Each overpass stays a separate band so the analysis can combine them (``indicators.modis_lst_features``) and check
    the Terra / Aqua overpass-time drift; a month with too few clear composites stays masked (never filled here)."""
    m0, m1 = dt, dt.advance(1, 'month')
    bands = []
    for key in ('Day_Terra', 'Night_Terra', 'Day_Aqua', 'Night_Aqua'):
        ic = lst_src[key]
        nominal = COMPOSITE_DAYS['MOD11A2' if key.endswith('Terra') else 'MYD11A2']
        agg = composite_aggregate(ic, nominal, m0, m1, min_coverage=min_coverage).multiply(0.02).subtract(273.15)
        proj = ee.Image(ee.ImageCollection(ic).first()).projection()
        bands.append(ee.Image(harmonize_fine(agg, proj, reproject)).rename(f'LST_{key}'))
    out = bands[0]
    for b in bands[1:]:
        out = out.addBands(b)
    return out.toFloat().set('system:time_start', dt.millis())


# ──────────────────────────────────────────────────────────────────────────────
# MODIS SWIR2 (supplementary export, Module00 Section 14, for NMDI)
# ──────────────────────────────────────────────────────────────────────────────
def build_swir2_month_image(dt, src, reproject):
    """Monthly MOD09A1 band 7 reflectance (2130 nm) as ``SWIR2``, with the same StateQA mask, overlap weighting and grid as
    the RED / NIR / BLUE / SWIR bands of ``build_month_image``, so NMDI can be computed from province means like LSWI."""
    m0, m1 = dt, dt.advance(1, 'month')
    agg = composite_aggregate(src['mod09'].select(['sur_refl_b07']), COMPOSITE_DAYS['MOD09A1'], m0, m1).multiply(0.0001)
    return (ee.Image(harmonize_fine(agg, src['mod09'].first().projection(), reproject)).rename('SWIR2')
            .toFloat().set('system:time_start', dt.millis()))


# ──────────────────────────────────────────────────────────────────────────────
# Root-zone soil moisture, published 0-100 cm weighting (supplementary export, Module00 Section 17)
# ──────────────────────────────────────────────────────────────────────────────
def build_rzsm_month_image(dt, src, reproject, max_era5_lag=3):
    """``RZSM_0_100``: ERA5-Land monthly thickness-weighted 0-100 cm soil moisture (``rzsm_0_100``) on the target grid, with
    the same lag rule as ``build_month_image`` for months EE has not published yet (latest month within ``max_era5_lag``)."""
    m0, m1 = dt, dt.advance(1, 'month')
    bands = list(RZSM_LAYER_WEIGHTS)
    ic = src['era5_m'].select(bands)
    exact = ic.filterDate(m0, m1)
    recent = ic.filterDate(m0.advance(-max_era5_lag, 'month'), m0).sort('system:time_start', False)
    raw = ee.Image(ee.Algorithms.If(exact.size().gt(0), exact.first(),
                                    ee.Algorithms.If(recent.size().gt(0), recent.first(), _empty_like(bands))))
    return (rzsm_0_100(harmonize_coarse(raw, reproject), 'RZSM_0_100').toFloat()
            .set('system:time_start', dt.millis()))


# ──────────────────────────────────────────────────────────────────────────────
# Crop Water Stress Index (supplementary export, Module00 Section 16)
# ──────────────────────────────────────────────────────────────────────────────
#: Bands of ``build_cwsi_month_image``: monthly mean of the daily CWSI (Jackson et al. 1981; ``common.cwsi``) over the
#: clear-sky days of each satellite, and the number of those days.
CWSI_BANDS = ['CWSI_Terra', 'CWSI_Aqua', 'CWSI_n_Terra', 'CWSI_n_Aqua']
_ERA5_INSTANT = ['temperature_2m', 'dewpoint_temperature_2m', 'u_component_of_wind_10m', 'v_component_of_wind_10m',
                 'surface_pressure']
_ERA5_HOURLY_SUM = ['surface_net_solar_radiation_hourly', 'surface_net_thermal_radiation_hourly']


def make_cwsi_sources(aoi, start, end):
    """Daily Terra / Aqua daytime LST (MOD11A1 / MYD11A1, QC as Section 13) with their view time, and ERA5-Land hourly."""
    s, e = ee.Date(start), ee.Date(end).advance(1, 'month')
    out = {'era5_h': ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY').filterDate(s, e)}
    # ERA5-Land lags real time by about 5 days: keep only MODIS days whose ERA5 hours exist (an empty day would fail the month)
    e_lst = ee.Date(out['era5_h'].aggregate_max('system:time_start')).advance(-1, 'day')
    for sat, cid in (('Terra', 'MODIS/061/MOD11A1'), ('Aqua', 'MODIS/061/MYD11A1')):
        out[sat] = (ee.ImageCollection(cid).filterBounds(aoi).filterDate(s, e_lst)
                    .map(lambda i: lst_qc_mask(i, 'LST_Day_1km', 'QC_Day').addBands(i.select('Day_view_time'))
                         .copyProperties(i, ['system:time_start'])))
    return out


def _era5_at(era5_day, t0, hour_utc, bands, centre_offset):
    """ERA5-Land ``bands`` linearly interpolated in time to ``hour_utc`` (image, hours after ``t0``).  Hourly sums are
    centred half an hour before their time stamp (``centre_offset`` = 0.5).  Pixels without both bracketing hours are masked."""
    def _w(e):
        hr = ee.Number(e.get('system:time_start')).subtract(t0.millis()).divide(3.6e6).subtract(centre_offset)
        w = hour_utc.subtract(ee.Image.constant(hr)).abs().multiply(-1).add(1).max(0)
        return e.select(bands).resample('bilinear').multiply(w).addBands(w.rename('w'))
    tot = era5_day.map(_w).sum()
    return tot.select(bands).divide(tot.select('w')).updateMask(tot.select('w').gt(0.99))


def daily_cwsi_image(img, era5_h):
    """CWSI of one clear-sky MODIS day (masked LST = no value): ERA5-Land matched to that pixel's view time."""
    from common.cwsi import cwsi_ee, ERA5_HOURS_UTC
    t0 = ee.Date(img.get('system:time_start'))
    lst = img.select('LST_Day_1km').multiply(0.02).subtract(273.15).rename('LST')
    lon = ee.Image.pixelLonLat().select('longitude')
    hour_utc = img.select('Day_view_time').multiply(0.1).subtract(lon.divide(15))       # local solar time -> UTC
    day = era5_h.filterDate(t0.advance(ERA5_HOURS_UTC[0], 'hour'), t0.advance(ERA5_HOURS_UTC[-1] + 1, 'hour'))
    ins = _era5_at(day, t0, hour_utc, _ERA5_INSTANT, 0.0)
    acc = _era5_at(day, t0, hour_utc, _ERA5_HOURLY_SUM, 0.5)
    inp = (lst.addBands(ins.select('temperature_2m').subtract(273.15).rename('TA'))
              .addBands(ins.select('dewpoint_temperature_2m').subtract(273.15).rename('TD'))
              .addBands(ins.select('u_component_of_wind_10m').hypot(ins.select('v_component_of_wind_10m')).rename('WS10'))
              .addBands(ins.select('surface_pressure').divide(1000).rename('P'))
              .addBands(acc.select('surface_net_solar_radiation_hourly').rename('SSR'))
              .addBands(acc.select('surface_net_thermal_radiation_hourly').rename('STR')))
    return cwsi_ee(inp).toFloat().set('system:time_start', img.get('system:time_start'))


def build_cwsi_month_image(dt, cwsi_src, reproject):
    """Monthly CWSI per satellite on the target grid: mean of the daily values over the clear-sky days, masked when fewer
    than ``cwsi.MIN_CLEAR_DAYS`` days; the day count is exported as well.  Never filled here."""
    from common.cwsi import MIN_CLEAR_DAYS
    m0, m1 = dt, dt.advance(1, 'month')
    bands = []
    for sat in ('Terra', 'Aqua'):
        days = cwsi_src[sat].filterDate(m0, m1)
        daily = days.map(lambda i: daily_cwsi_image(i, cwsi_src['era5_h']))
        n = daily.count().rename(f'CWSI_n_{sat}')
        mean = daily.mean().updateMask(n.gte(MIN_CLEAR_DAYS))
        proj = ee.Image(cwsi_src[sat].first()).select('LST_Day_1km').projection()
        mean = ee.Image(ee.Algorithms.If(days.size().gt(0), harmonize_fine(mean, proj, reproject).rename(f'CWSI_{sat}'),
                                         _empty_like([f'CWSI_{sat}'])))
        n = ee.Image(ee.Algorithms.If(days.size().gt(0), harmonize_fine(n.unmask(0), proj, reproject),
                                      _empty_like([f'CWSI_n_{sat}'])))
        bands += [mean, n]
    out = bands[0].addBands(bands[2]).addBands(bands[1]).addBands(bands[3])
    return out.select(CWSI_BANDS).toFloat().set('system:time_start', dt.millis())
