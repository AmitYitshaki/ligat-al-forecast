"""Game-level scoring and calibration of the EXP-006 prediction contract."""

import numpy as np
from numpy.typing import NDArray

from ligat.evaluate.metrics import EPS, log_loss, rps, validate_outcomes, validate_probabilities
from ligat.models.m3_scores import FloatArray

_CELLS = np.indices((6, 6)).reshape(2, -1).T
_DISTANCE = np.linalg.norm(_CELLS[:, None] - _CELLS[None, :], axis=2)
_MARGIN_BINS = np.eye(7)[np.clip(_CELLS[:, 0] - _CELLS[:, 1], -3, 3) + 3]


def exact_scores(matrix: FloatArray, goals: NDArray[np.int64]) -> dict[str, FloatArray]:
    """Score exact grid cells and the seven-category goal difference distribution."""
    n = len(goals)
    if (
        goals.shape != (n, 2)
        or goals.dtype.kind not in "ui"
        or (goals < 0).any()
        or not n
        or matrix.shape != (n, 6, 6)
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not np.allclose(matrix.sum(axis=(1, 2)), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected goal pairs and finite nonnegative unit-mass score grids")
    goals = goals.astype(np.int64, copy=False)
    targets = np.minimum(goals, 5)
    flat = matrix.reshape(n, 36)
    y = 6 * targets[:, 0] + targets[:, 1]
    actual = flat[np.arange(n), y]
    target_margin = np.clip(goals[:, 0] - goals[:, 1], -3, 3) + 3
    forecast_cdf = (flat @ _MARGIN_BINS).cumsum(axis=1)[:, :-1]
    actual_cdf = np.arange(6) >= target_margin[:, None]
    energy = (flat * _DISTANCE[y]).sum(axis=1) - 0.5 * ((flat @ _DISTANCE) * flat).sum(axis=1)
    return {
        "exact_log_loss": -np.log(np.maximum(actual, EPS)),
        "goal_difference_rps": ((forecast_cdf - actual_cdf) ** 2).sum(axis=1) / 6,
        "energy": energy,
        "exact_brier": (flat**2).sum(axis=1) + 1 - 2 * actual,
    }


def hda_scores(probabilities: FloatArray, outcomes: NDArray[np.int64]) -> dict[str, FloatArray]:
    """Score H/D/A on the original match outcome, in home-draw-away order."""
    p = validate_probabilities(probabilities)
    y = validate_outcomes(outcomes, len(p))
    return {
        "hda_log_loss": log_loss(y, p),
        "hda_rps": rps(y, p),
        "hda_brier": ((p - np.eye(3)[y]) ** 2).sum(axis=1),
        "predicted_draw": p[:, 1],
        "observed_draw": (y == 1).astype(float),
    }


def calibration_errors(probabilities: FloatArray, outcomes: NDArray[np.int64]) -> dict[str, float]:
    """Ten equal-width bins per outcome, with macro ECE over home, draw and away."""
    p = validate_probabilities(probabilities)
    y = validate_outcomes(outcomes, len(p))
    errors = {}
    for index, label in enumerate(("home", "draw", "away")):
        forecast = p[:, index]
        bins = np.minimum((10 * forecast).astype(int), 9)
        errors[f"ece_{label}"] = float(
            np.abs(np.bincount(bins, weights=forecast - (y == index), minlength=10)).sum() / len(p)
        )
    return {"ece": sum(errors.values()) / 3, **errors}
