import numpy as np
import pytest

from src.evaluation.metrics import wape, zero_demand_false_positive_rate


def test_wape_is_volume_weighted_and_zero_safe():
    assert wape([0, 10, 20], [3, 8, 24]) == pytest.approx(9 / 30 * 100)
    assert np.isnan(wape([0, 0], [1, 0]))


def test_zero_demand_false_positive_rate_only_uses_zero_actuals():
    assert zero_demand_false_positive_rate([0, 0, 2, 0], [0, 1, 5, 0]) == pytest.approx(
        100 / 3
    )
    assert np.isnan(zero_demand_false_positive_rate([1, 2], [1, 2]))
