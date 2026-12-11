import pytest

from common import validation as V


@pytest.fixture(autouse=True)
def _fresh_scorer_cache():
    """Fits are memoised by content (validation._fit_gam_scorer); a test that patches the fitting code must not get a
    scorer fitted before the patch."""
    V.clear_scorer_cache()
    yield
    V.clear_scorer_cache()
