"""Known defect: NaN limits lead to a transferability class (INI-002, defect 1).

Expected to fail today. `strict=True` turns an unexpected pass into a failure, so the mark has to be
removed together with the fix.
"""

import numpy as np
import pytest

from phoibe.geography.complexity.rix.trix import evaluate_transferability_limits

VALID_CLASSES = {0, 1, 2}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INI-002, defect 1: NaN limits yield class 2")
def test_no_valid_class_when_limits_are_nan():
    """Unit: Limits A and B that are NaN must not yield a transferability class."""
    limits = np.array([np.nan])
    try:
        result = evaluate_transferability_limits(distances=np.array([50.0]), A=limits, B=limits)
    except ValueError:
        return
    assert result[0] not in VALID_CLASSES
