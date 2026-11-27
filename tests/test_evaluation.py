import numpy as np
import pandas as pd
import pytest

from reticker.evaluation import _mean_summaries, _spread_diagnostics, _spread_report_lines
from reticker.statistics import distribution_comparison

NAMES = ["spot|AAAUSDT|mid_offset", "spot|AAAUSDT|log_spread"]


def _comparisons(mid_shift):
    values = np.linspace(-1, 1, 101)
    real = np.column_stack((values, np.log(1e-4) + values))
    times = pd.date_range("2025-01-01", periods=len(real), freq="min", tz="UTC")
    shifts = np.array([mid_shift, 2])
    return [
        distribution_comparison(real, real + shifts, times),
        distribution_comparison(real, real - shifts, times),
    ]


@pytest.mark.parametrize("mid_shift, spread_share", [(0, 1), (1, 2 / 3)])
def test_spread_error_contributions_and_tails_are_averaged_per_seed(mid_shift, spread_share):
    summaries = _comparisons(mid_shift)
    averaged = _mean_summaries(summaries)
    # Opposite errors cancel in averaged quantiles, but must remain in error metrics.
    np.testing.assert_allclose(averaged["generated_quantiles"], averaged["real_quantiles"])
    np.testing.assert_allclose(averaged["normalized_quantile_error_by_target"], [mid_shift, 2])
    assert averaged["normalized_quantile_error_by_target"].mean() == pytest.approx(
        averaged["normalized_quantile_error"]
    )

    diagnostics = _spread_diagnostics(NAMES, summaries)
    assert diagnostics["quantile_error_share"] == pytest.approx(spread_share)
    assert set(diagnostics["targets"]) == {NAMES[1]}
    target = diagnostics["targets"][NAMES[1]]
    assert target["normalized_quantile_error"] == pytest.approx(2)
    assert target["quantile_error_share"] == pytest.approx(spread_share)
    assert target["real_q99_bps"] == pytest.approx(np.exp(0.98))
    # Mean(exp(+2), exp(-2)) differs from exp(mean(+2, -2)).
    assert target["generated_q99_bps"] == pytest.approx(np.exp(0.98) * np.cosh(2))
    assert target["q99_ratio"] == pytest.approx(np.cosh(2))


def test_spread_error_shares_are_zero_for_an_exact_match():
    values = np.linspace(-1, 1, 101)
    real = np.column_stack((values, np.log(1e-4) + values))
    times = pd.date_range("2025-01-01", periods=len(real), freq="min", tz="UTC")
    summary = distribution_comparison(real, real, times)
    diagnostics = _spread_diagnostics(NAMES, [summary])
    assert diagnostics["quantile_error_share"] == 0
    target = diagnostics["targets"][NAMES[1]]
    assert target["quantile_error_share"] == 0
    assert target["normalized_quantile_error"] == 0
    assert target["q99_ratio"] == 1


@pytest.mark.parametrize(
    "coverage, displayed", [(0, "0.000%"), (0.00096, "0.096%"), (1, "100.000%")]
)
def test_spread_report_formats_coverage_and_explains_its_estimates(coverage, displayed):
    metrics = {
        "spread_diagnostics": _spread_diagnostics(NAMES, _comparisons(0)),
        "quantile_90_percent_coverage": {
            "spot:mid_offset": 0.5,
            "spot:log_spread": coverage,
        },
        "ensemble_90_percent_coverage": {NAMES[0]: 0.5, NAMES[1]: coverage},
        "ensemble_interval_samples": 2,
    }
    text = "\n".join(_spread_report_lines(metrics))
    assert "Spreads account for **100.0%**" in text
    assert "| spot | AAAUSDT | 2 | 100.0% | 2.664 | 10.02 | 3.762 |" in text
    assert f"| spot | {displayed} | 90% |" in text
    assert f"| spot | AAAUSDT | {displayed} | 90% |" in text
    assert "50.000%" not in text
    assert "nearly constant spread" in text
    assert "before residual sampling" in text
    assert "Ensemble interval samples: 2" in text
    assert "Monte Carlo" in text
