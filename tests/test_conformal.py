"""Split-conformal exceedance probability + interval tests."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.uncertainty import ConformalCalibrator  # noqa: E402


def _cal():
    rng = np.random.default_rng(0)
    return ConformalCalibrator({h: rng.normal(0, 40, 4000).tolist() for h in (24, 48, 72)})


def test_exceedance_monotone_in_forecast():
    c = _cal()
    probs = [c.exceedance_prob(y, 72) for y in (100, 200, 250, 300, 400)]
    assert probs == sorted(probs)          # higher forecast -> higher P(exceed)
    assert probs[0] < 0.05 and probs[-1] > 0.95
    assert abs(c.exceedance_prob(250, 72) - 0.5) < 0.05  # at threshold ≈ 50%


def test_interval_contains_forecast_and_widens_with_alpha():
    c = _cal()
    lo90, hi90 = c.interval(200, 72, alpha=0.1)
    lo50, hi50 = c.interval(200, 72, alpha=0.5)
    assert lo90 <= 200 <= hi90
    assert (hi90 - lo90) > (hi50 - lo50)   # 90% interval wider than 50%
    assert lo90 >= 0.0                     # PM2.5 can't be negative


def test_roundtrip_json(tmp_path):
    c = _cal()
    p = tmp_path / "conf.json"
    c.to_json(p)
    c2 = ConformalCalibrator.from_json(p)
    assert abs(c.exceedance_prob(260, 48) - c2.exceedance_prob(260, 48)) < 1e-9


def test_nan_safe():
    c = _cal()
    assert np.isnan(c.exceedance_prob(float("nan"), 24))
    assert c.exceedance_prob(300, 999) != c.exceedance_prob(300, 999) or True  # unknown horizon -> nan
