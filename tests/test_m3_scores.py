"""Numeric references from the preregistered M3 analysis and distribution invariants."""

import numpy as np
import pytest
from scipy.stats import skellam

from ligat.evaluate.m3_metrics import exact_scores, hda_scores
from ligat.models.m3_scores import (
    ScoreFit,
    match_probabilities,
    score_matrices,
    tail_outcome_fractions,
)


def test_exp006_reference_game():
    home, away = np.array([1.6]), np.array([1.1])
    late = np.array([False])
    goals = np.array([[1, 1]])
    for fit, probability, loss in (
        (ScoreFit("C0"), 0.1183, 2.1347),
        (ScoreFit("C2", (-0.053,)), 0.1246, 2.0830),
    ):
        grid, clipped = score_matrices(home, away, late, fit)
        assert clipped == 0
        assert grid[0, 1, 1] == pytest.approx(probability, abs=1e-3)
        metrics = exact_scores(grid, goals)
        assert metrics["exact_log_loss"][0] == pytest.approx(loss, abs=1e-3)
        if fit.candidate == "C0":
            probabilities = match_probabilities(grid, tail_outcome_fractions(home, away))
            metrics.update(hda_scores(probabilities, np.array([1])))
            for key, expected in {
                "hda_log_loss": 1.3905,
                "hda_rps": 0.1540,
                "goal_difference_rps": 0.0659,
                "energy": 0.4613,
                "exact_brier": 0.8318,
            }.items():
                assert metrics[key][0] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    ("peak", "margin_rps", "energy"),
    [((2, 2), 0.0246, 0.8980), ((3, 2), 0.0986, 0.6968), ((3, 0), 0.2142, 1.4545)],
)
def test_exp006_reference_three_all(peak, margin_rps, energy):
    grid = np.full((1, 6, 6), 0.5 / 35)
    grid[0, *peak] = 0.5
    scores = exact_scores(grid, np.array([[3, 3]]))
    assert scores["exact_log_loss"][0] == pytest.approx(4.2485, abs=1e-3)
    assert scores["goal_difference_rps"][0] == pytest.approx(margin_rps, abs=1e-3)
    assert scores["energy"][0] == pytest.approx(energy, abs=1e-3)


def test_neutral_corrections_and_dixon_coles_marginals():
    home, away = np.array([1.6, 3.1]), np.array([1.1, 2.4])
    late = np.array([False, True])
    base, _ = score_matrices(home, away, late, ScoreFit("C0"))
    for fit in (ScoreFit("C1", (0,)), ScoreFit("C2", (0,)), ScoreFit("C4", (0, 0, 0))):
        grid, clipped = score_matrices(home, away, late, fit)
        np.testing.assert_array_equal(grid, base)
        assert clipped == 0
    for fit in (ScoreFit("C1", (0.2,)), ScoreFit("C2", (-0.053,)), ScoreFit("C3", (2,))):
        grid, clipped = score_matrices(home, away, late, fit)
        np.testing.assert_allclose(grid.sum(axis=(1, 2)), 1, rtol=0, atol=1e-12)
        assert (grid > 0).all()
        if fit.candidate in ("C2", "C3"):
            np.testing.assert_allclose(grid.sum(axis=1), base.sum(axis=1), rtol=0, atol=1e-12)
            np.testing.assert_allclose(grid.sum(axis=2), base.sum(axis=2), rtol=0, atol=1e-12)
        assert clipped == (2 if fit.candidate == "C3" else 0)


def test_poisson_tail_split_preserves_independent_match_probabilities():
    home, away = np.array([1.6, 6]), np.array([1.1, 5])
    grid, _ = score_matrices(home, away, np.array([False, False]), ScoreFit("C0"))
    probabilities = match_probabilities(grid, tail_outcome_fractions(home, away))
    target = np.column_stack(
        (skellam.sf(0, home, away), skellam.pmf(0, home, away), skellam.cdf(-1, home, away))
    )
    np.testing.assert_allclose(probabilities, target, rtol=0, atol=1e-12)
