"""Stage-one exact-score distributions and chronological calibration for EXP-006."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar  # type: ignore[import-untyped]
from scipy.stats import poisson  # type: ignore[import-untyped]

from ligat.evaluate.goal_diagnostics import poisson_score_matrix
from ligat.evaluate.metrics import EPS, validate_probabilities

Candidate = Literal["C0", "C1", "C2", "C3", "C4"]
FloatArray = NDArray[np.float64]
TAU_FLOOR = 1e-10


@dataclass(frozen=True)
class ScoreFit:
    """The fitted correction; the inputs to prediction are all known before kick-off."""

    candidate: Candidate
    coefficients: tuple[float, ...] = ()


def score_matrices(
    home: FloatArray, away: FloatArray, late: NDArray[np.bool_], fit: ScoreFit
) -> tuple[FloatArray, int]:
    """Build n 6×6 matrices with home on rows, and count fixtures with clipped rho."""
    if (home <= 0).any() or (away <= 0).any() or late.shape != home.shape:
        raise ValueError("M3 requires strictly positive rates and aligned end-of-stage flags")
    base = poisson_score_matrix(home, away)
    if fit.candidate == "C0":
        return base, 0
    if fit.candidate == "C1":
        (delta,) = fit.coefficients
        if not np.isfinite(delta) or delta <= -1:
            raise ValueError("Draw inflation must be finite and greater than -1")
        if delta == 0:
            return base, 0
        diag = np.arange(6)
        base[:, diag, diag] *= 1 + delta
        return base / base.sum(axis=(1, 2), keepdims=True), 0
    if fit.candidate == "C4":
        intercept, balance, stage = fit.coefficients
        rho = intercept + balance * abs(home - away) + stage * late
    else:
        (intercept,) = fit.coefficients
        rho = np.full_like(home, intercept)
    if not np.isfinite(rho).all():
        raise ValueError("Dixon-Coles correction must be finite")
    clipped = np.clip(
        rho,
        -(1 - TAU_FLOOR) / np.maximum(home, away),
        (1 - TAU_FLOOR) / np.maximum(1, home * away),
    )
    base[:, 0, 0] *= 1 - home * away * clipped
    base[:, 0, 1] *= 1 + home * clipped
    base[:, 1, 0] *= 1 + away * clipped
    base[:, 1, 1] *= 1 - clipped
    return base, int(np.count_nonzero(rho != clipped))


def tail_outcome_fractions(home: FloatArray, away: FloatArray) -> FloatArray:
    """Divide the both-5+ cell by the conditional independent Poisson outcome."""
    # Sum well past the largest material tail, including when either rate is small.
    largest = max(float(np.max(home)), float(np.max(away)))
    last = max(20, int(poisson.isf(1e-15, largest)))
    k = np.arange(5, last + 1)
    ph = np.asarray(poisson.logpmf(k, home[:, None]), dtype=float)
    pa = np.asarray(poisson.logpmf(k, away[:, None]), dtype=float)
    # Scale each distribution before conditioning to avoid underflow for small rates.
    ph = np.exp(ph - ph[:, :1])
    pa = np.exp(pa - pa[:, :1])
    ph /= ph.sum(axis=1, keepdims=True)
    pa /= pa.sum(axis=1, keepdims=True)
    draw = (ph * pa).sum(axis=1)
    win = (ph[:, 1:] * pa.cumsum(axis=1)[:, :-1]).sum(axis=1)
    loss = (pa[:, 1:] * ph.cumsum(axis=1)[:, :-1]).sum(axis=1)
    return np.column_stack((win, draw, loss))


def match_probabilities(matrix: FloatArray, tail_fractions: FloatArray) -> FloatArray:
    """Derive H/D/A from the score grid, using the Poisson split only in cell 5+:5+."""
    if matrix.shape != (len(tail_fractions), 6, 6):
        raise ValueError("Expected paired score matrices and 5+:5+ tail fractions")
    fractions = validate_probabilities(tail_fractions)
    diag = np.arange(5)
    scores = np.column_stack(
        (
            np.tril(matrix, -1).sum((1, 2)),
            matrix[:, diag, diag].sum(1),
            np.triu(matrix, 1).sum((1, 2)),
        )
    )
    return validate_probabilities(scores + matrix[:, 5, 5, None] * fractions)


def fit_scores(
    candidate: Candidate,
    home: FloatArray,
    away: FloatArray,
    late: NDArray[np.bool_],
    goals: NDArray[np.int64],
    weights: FloatArray,
) -> ScoreFit:
    """Minimize exact-score log loss over the supplied training games."""
    if candidate == "C0":
        return ScoreFit(candidate)
    targets = np.minimum(goals, 5)
    games = np.arange(len(home))
    base = poisson_score_matrix(home, away)
    observed = base[games, targets[:, 0], targets[:, 1]]
    coefficients: tuple[float, ...]
    if candidate == "C1":
        diagonal = targets[:, 0] == targets[:, 1]
        draw = base.trace(axis1=1, axis2=2)

        def loss(delta: float) -> float:
            p = observed * (1 + delta * diagonal) / (1 + delta * draw)
            return float(np.average(-np.log(np.maximum(p, EPS)), weights=weights))

        # The stationary point can be expressed using the empirical draw rate.
        # This upper bound ensures that the modeled draw rate brackets it.
        frequency = float(np.average(diagonal, weights=weights))
        upper = (
            0.0
            if frequency < float(draw.min())
            else ((frequency - float(draw.min())) / (float(draw.min()) * max(1 - frequency, EPS)))
        )
        result = minimize_scalar(loss, bounds=(-1 + TAU_FLOOR, max(1.0, upper)), method="bounded")
        coefficients = (float(result.x),)
    else:
        count = 3 if candidate == "C4" else 1
        lo = -(1 - TAU_FLOOR) / np.maximum(home, away)
        hi = (1 - TAU_FLOOR) / np.maximum(1, home * away)
        factors = np.zeros(len(home))
        for i, j, value in ((0, 0, -home * away), (0, 1, home), (1, 0, away), (1, 1, -1.0)):
            hits = (targets[:, 0] == i) & (targets[:, 1] == j)
            factors[hits] = np.broadcast_to(value, home.shape)[hits]

        def exact_loss(parameters: FloatArray) -> float:
            rho = np.full_like(home, parameters[0])
            if count == 3:
                rho += parameters[1] * abs(home - away) + parameters[2] * late
            p = observed * (1 + factors * np.clip(rho, lo, hi))
            return float(np.average(-np.log(np.maximum(p, EPS)), weights=weights))

        if count == 1:
            result = minimize_scalar(
                lambda x: exact_loss(np.array([x])),
                bounds=(float(np.min(lo)), float(np.max(hi))),
                method="bounded",
                options={"xatol": 1e-10},
            )
            coefficients = (float(result.x),)
        else:
            # Wide numerical bounds leave per-fixture clipping as the active constraint.
            bound = 10 * max(float(np.max(abs(lo))), float(np.max(hi)))
            result = minimize(
                exact_loss,
                np.zeros(count),
                method="L-BFGS-B",
                bounds=[(-bound, bound)] * count,
                options={"ftol": 1e-13, "gtol": 1e-8},
            )
            coefficients = tuple(float(x) for x in result.x)
            if any(abs(x) >= bound for x in coefficients):
                raise ValueError("C4 hit its numerical optimizer bounds")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Exact-score fit failed for {candidate}: {result.message}")
    return ScoreFit(candidate, coefficients)
