"""Month-level bookkeeping for the Earth Engine batch extraction (pure Python, unit-testable offline).

The extraction used to export fixed 12-month batches, skip a batch that failed or timed out, and carry on, so a
single failure left a whole year of NaN rows in the province table without any error.  The rules here are:

* progress is tracked per MONTH: a month is done only when a validated chunk holds every sample point for it;
* a chunk that fails is retried as smaller chunks (12 -> 3 -> 1 months) so one bad month cannot hide eleven good ones;
* checkpoints and Drive files are keyed by a hash of everything that changes the data (sample points, bands, rainfall
  source, ``EXTRACTION_VERSION``), so old results are never mixed with a new extraction;
* the run stops with the missing months and their errors instead of saving an incomplete table.
"""
import hashlib

import pandas as pd

#: bump when a change to ``ee_aggregation`` alters the extracted values (invalidates every checkpoint)
EXTRACTION_VERSION = '5'          # 2: composite bands cast to float; 3: MOD11A2 QC accepts 'other quality'; 4: cropland sampling redone; 5: ERA5 skin temperature replaces MODIS LST


class ExtractionError(RuntimeError):
    pass


def config_hash(point_ids, start_date, rainfall_source, bands, version=EXTRACTION_VERSION, extra=''):
    key = '|'.join(sorted(point_ids)) + f'#{start_date}#{rainfall_source}#{version}#{extra}#' + ','.join(bands)
    return hashlib.md5(key.encode()).hexdigest()[:12]


def runs_of(months, size):
    """Split a sorted list of 'YYYY-MM' strings into chunks of at most ``size`` CONSECUTIVE months."""
    out, cur = [], []
    for m in sorted(months):
        if cur and (_idx(m) != _idx(cur[-1]) + 1 or len(cur) == size):
            out.append(cur)
            cur = []
        cur.append(m)
    if cur:
        out.append(cur)
    return out


def _idx(m):
    y, mo = m.split('-')
    return int(y) * 12 + int(mo)


def chunk_name(months):
    return f"{months[0].replace('-', '')}_{months[-1].replace('-', '')}"


def validate_chunk(df, months, n_points):
    """Problems with a downloaded chunk (empty list = valid): wrong months, or not one row per point and month."""
    problems = []
    got = set(df['date'].astype(str).str[:7]) if len(df) else set()
    if got != set(months):
        problems.append(f'months {sorted(set(months) - got)} missing, unexpected {sorted(got - set(months))}')
    if len(df) != n_points * len(months):
        problems.append(f'{len(df)} rows, expected {n_points} points x {len(months)} months = {n_points * len(months)}')
    return problems


def extract_months(months, run_chunk, sizes=(12, 3, 1), log=print):
    """Extract ``months`` with ``run_chunk(list_of_months) -> DataFrame`` (must raise on any failure).

    A failing chunk is split into the next smaller size; a single month that still fails is recorded.
    Returns ``(frames, failed)`` where failed maps month -> error text."""
    frames, failed = [], {}
    for chunk in runs_of(months, sizes[0]):
        try:
            frames.append(run_chunk(chunk))
        except Exception as err:                       # noqa: BLE001 - any export / download / validation failure
            if len(chunk) > 1 and len(sizes) > 1:
                log(f'  ✗ {chunk[0]}..{chunk[-1]} failed ({err}); retrying in chunks of {sizes[1]}')
                f2, bad2 = extract_months(chunk, run_chunk, sizes[1:], log)
                frames += f2
                failed.update(bad2)
            else:
                failed.update({m: str(err) for m in chunk})
                log(f'  ✗ {chunk[0]}..{chunk[-1]} failed: {err}')
    return frames, failed


def require_complete(all_months, have_months, failed=None):
    """Raise with the missing months (and why) instead of letting an incomplete table be saved."""
    missing = sorted(set(all_months) - set(have_months))
    if missing:
        why = ''.join(f'\n  {m}: {(failed or {}).get(m, "not attempted")}' for m in missing[:24])
        raise ExtractionError(f'{len(missing)} of {len(all_months)} months were not extracted: '
                              f'{missing[0]}..{missing[-1]}{why}\nFix the cause and re-run this cell: finished months are kept.')
    return True


def months_present(df):
    return set(pd.to_datetime(df['date']).dt.strftime('%Y-%m')) if len(df) else set()
