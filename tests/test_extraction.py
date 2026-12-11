import pandas as pd
import pytest

from common import extraction as X

MONTHS = [f'2016-{m:02d}' for m in range(1, 13)]


def chunk_frame(months, n_points=3):
    return pd.DataFrame([{'date': m, 'pixel_id': f'p{i}'} for m in months for i in range(n_points)])


def test_runs_split_on_size_and_gaps():
    assert X.runs_of(MONTHS, 5) == [MONTHS[:5], MONTHS[5:10], MONTHS[10:]]
    assert X.runs_of(['2016-01', '2016-02', '2016-04'], 12) == [['2016-01', '2016-02'], ['2016-04']]
    assert X.runs_of(['2015-12', '2016-01'], 12) == [['2015-12', '2016-01']]                 # across a year end


def test_validate_chunk_demands_every_point_and_month():
    assert X.validate_chunk(chunk_frame(MONTHS[:3]), MONTHS[:3], 3) == []
    assert 'missing' in X.validate_chunk(chunk_frame(MONTHS[:2]), MONTHS[:3], 3)[0]
    assert any('rows' in p for p in X.validate_chunk(chunk_frame(MONTHS[:3], 2), MONTHS[:3], 3))
    assert X.validate_chunk(chunk_frame([]), MONTHS[:3], 3)


def test_failed_chunk_is_retried_smaller_and_only_the_bad_month_is_lost():
    calls = []

    def run(chunk):
        calls.append(len(chunk))
        if '2016-04' in chunk:
            raise RuntimeError('Computation timed out' if len(chunk) > 1 else 'band mismatch')
        return chunk_frame(chunk)

    frames, failed = X.extract_months(MONTHS, run, sizes=(12, 3, 1), log=lambda *_: None)
    got = X.months_present(pd.concat(frames))
    assert got == set(MONTHS) - {'2016-04'}                       # 11 of 12 months survive
    assert list(failed) == ['2016-04'] and failed['2016-04'] == 'band mismatch'
    assert calls[0] == 12 and 3 in calls and 1 in calls


def test_incomplete_extraction_raises_with_the_reason():
    with pytest.raises(X.ExtractionError, match=r'(?s)1 of 12 months.*2016-04: band mismatch'):
        X.require_complete(MONTHS, set(MONTHS) - {'2016-04'}, {'2016-04': 'band mismatch'})
    assert X.require_complete(MONTHS, set(MONTHS))


def test_config_hash_changes_with_anything_that_changes_the_data():
    base = X.config_hash(['a', 'b'], '2001-01-01', 'IMERG', ['x', 'y'])
    assert base == X.config_hash(['b', 'a'], '2001-01-01', 'IMERG', ['x', 'y'])
    assert base != X.config_hash(['a', 'b'], '2001-01-01', 'CHIRPS', ['x', 'y'])
    assert base != X.config_hash(['a', 'b'], '2001-01-01', 'IMERG', ['x', 'y'], version='other')
    assert base != X.config_hash(['a', 'b', 'c'], '2001-01-01', 'IMERG', ['x', 'y'])
