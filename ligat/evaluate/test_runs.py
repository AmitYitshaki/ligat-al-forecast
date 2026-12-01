"""Run the preregistered T-016 test folds on verified B1 artifacts."""

import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import xgboost as xgb
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from ligat.evaluate.form_experiment import load_form_experiment
from ligat.evaluate.goal_diagnostics import outcome_probabilities, poisson_score_matrix
from ligat.evaluate.goal_inputs import GOAL_CONTEXT_COLUMNS, GoalData
from ligat.evaluate.goal_metrics import poisson_nll, poisson_outcomes
from ligat.evaluate.goals_experiment import GoalUnit
from ligat.evaluate.goals_lambda_bundle import _signed, signed_configurations
from ligat.evaluate.m3_a2 import CONFIGS, EXP, PAIRS, V2, envelope, replay, verified
from ligat.evaluate.m3_experiment import GOALS, GRID_COLUMNS, PROBABILITIES, load_inputs, summarize
from ligat.evaluate.m3_metrics import exact_scores, hda_scores
from ligat.evaluate.metrics import log_loss
from ligat.models.baselines import B0
from ligat.models.form_models import FormPoissonPredictor
from ligat.models.m2_glm import GLMGoalConfig, GLMGoalModel
from ligat.models.m2_maher import MaherGoalConfig, MaherGoalModel
from ligat.models.m2_maher_prior import season_roster
from ligat.models.m2_xgb import XGBGoalConfig, XGBGoalModel, _features
from ligat.models.m3_scores import (
    Candidate,
    ScoreFit,
    fit_scores,
    match_probabilities,
    score_matrices,
    tail_outcome_fractions,
)
from ligat.models.ordered_logit import OrderedEloPredictor, time_weights
from ligat.models.training_log import atomic_bytes, journal_bytes

TEST_SEASONS = (26, 27)
SEASONS = list(range(8, 28))
COUNTS = {26: 237, 27: 239}
ROOT = Path("data/derived/test_snapshot_m0_v1")
TASK = "docs/tasks/T-016-test-snapshot.md"
LADDER = Path("data/derived/exp005/full/ladder_report.json")
MAX_SECONDS = 6 * 3600  # Three times the lower end of the prompt's 2–3 hour estimate.
OUTPUT = Path("data/derived/test_snapshot")
REPORT = Path("data/reports/T-016/B2_report.md")
M3_NAMES = dict(zip(PAIRS, ("T15 F5/C4", "T16 F5/C0", "T23 GLM/C4", "T24 Maher/C2"), strict=True))
SOURCES = {"f5": "T11 F5", "glm_base": "T12 GLM base", "maher": "T13 Maher"}


def deadline(started: float) -> None:
    if monotonic() - started > MAX_SECONDS:
        raise TimeoutError("B2 exceeded three times its two-hour estimate")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def b1_envelope(raw: bytes) -> dict[str, Any]:
    envelope = json.loads(raw)
    payload = cast(dict[str, Any], envelope["payload"])
    if envelope["sha256"] != digest(journal_bytes(payload)):
        raise ValueError("Invalid B1 manifest signature")
    return payload


def read_block(name: str, snapshot: dict[str, Any]) -> pd.DataFrame:
    path = ROOT / name / "manifest.json"
    raw = path.read_bytes()
    if digest(raw) != snapshot["manifests"][name]:
        raise ValueError(f"B1 manifest has changed: {name}")
    metadata = b1_envelope(raw)
    artifact = path.parent / metadata["artifact"]
    if (
        metadata["seasons"] != SEASONS
        or digest(artifact.read_bytes()) != metadata["artifact_sha256"]
    ):
        raise ValueError(f"B1 artifact has changed: {name}")
    frame = pd.read_parquet(artifact, filters=[("season_id", "in", SEASONS)])
    if set(frame.season_id) != set(SEASONS) or len(frame) != metadata["rows"]:
        raise ValueError(f"B1 artifact coverage mismatch: {name}")
    return frame


def load_matches(elo: pd.DataFrame) -> pd.DataFrame:
    matches = pd.read_parquet(
        "data/clean/matches.parquet",
        filters=[("season_id", "in", SEASONS)],
        columns=[
            "game_id",
            "season_id",
            "date",
            "home_team_id",
            "away_team_id",
            "home_goals",
            "away_goals",
        ],
    ).set_index("game_id")
    ids = elo.index.get_level_values("game_id").unique()
    matches = matches.loc[ids].sort_index()
    if not matches.index.is_unique or matches.isna().any().any():
        raise ValueError("Missing or duplicate fixture input")
    if matches.season_id.value_counts().reindex(TEST_SEASONS).to_dict() != COUNTS:
        raise ValueError("B2 does not match the registered season counts")
    matches["outcome"] = np.select(
        [
            matches.home_goals.gt(matches.away_goals).to_numpy(bool),
            matches.home_goals.eq(matches.away_goals).to_numpy(bool),
        ],
        [0, 1],
        2,
    ).astype(np.int64)
    return matches


def elo_half_life() -> float | None:
    root = Path("reports/experiments/EXP-001/combined")
    metadata = json.loads((root / "metadata.json").read_bytes())
    configs = (root / "configurations.json").read_bytes()
    if metadata["files"]["configurations.json"]["sha256"] != digest(configs):
        raise ValueError("EXP-001 configuration digest mismatch")
    frozen = json.loads(Path("data/derived/elo/elo_E0050_prematch.metadata.json").read_bytes())
    selected = next(c for c in json.loads(configs) if c["config_id"] == frozen["config_id"])
    return cast(float | None, selected["half_life"])


def evaluate_hda(label: str, games: pd.DataFrame, probabilities: NDArray[np.float64]) -> float:
    """Enforce the requested hard stop at the point a result is computed."""
    score = float(log_loss(games.outcome.to_numpy(np.int64), probabilities).mean())
    seasons = ",".join(map(str, sorted(games.season_id.unique())))
    print(f"{label}, season(s) {seasons}: H/D/A log loss {score:.12f}", flush=True)
    if score < 0.98:
        raise ValueError(f"T19 STOP: {label}, season(s) {seasons}, H/D/A log loss {score:.12f}")
    return score


def hda_frame(
    label: str,
    games: pd.DataFrame,
    p: NDArray[np.float64],
    *,
    validation: bool = False,
) -> pd.DataFrame:
    if not validation:
        evaluate_hda(label, games, p)
    frame = games[["season_id", "outcome"]].assign(
        **hda_scores(p, games.outcome.to_numpy(np.int64))
    )
    frame[PROBABILITIES] = p
    frame["accuracy"] = p.argmax(axis=1) == frame.outcome
    return frame


def run_baselines(
    games: pd.DataFrame,
    half_life: float | None,
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, dict[int, float]]]:
    predictions: dict[str, list[pd.DataFrame]] = {}
    losses: dict[str, dict[int, float]] = {}
    for season in TEST_SEASONS:
        train, test = games.loc[games.season_id.lt(season)], games.loc[games.season_id.eq(season)]
        predictions.setdefault("T8 1/3", []).append(
            hda_frame("T8 1/3", test, np.full((len(test), 3), 1 / 3))
        )
        for label, model in (("T9 B0", B0()), ("T10 Elo E0050", OrderedEloPredictor(half_life))):
            model.fit(train)
            p = model.predict(test[["season_id", "elo_diff"]])
            predictions.setdefault(label, []).append(hda_frame(label, test, p))
            p_train = model.predict(train[["season_id", "elo_diff"]])
            losses.setdefault(label, {})[season] = float(
                log_loss(train.outcome.to_numpy(np.int64), p_train).mean()
            )
    return predictions, losses


def registered_game() -> int:
    raw = subprocess.check_output(["git", "show", f"HEAD:{TASK}"])
    found = re.search(rb"\*\*game_id:\*\* `(\d+)`", raw)
    if found is None:
        raise ValueError("The walkthrough game must be committed before predictions")
    return int(found[1])


def goal_rows(
    prematch: pd.DataFrame, games: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Align the verified M0 keys and the actual goal targets."""
    features = prematch.sort_index()
    context = features.reset_index()[list(GOAL_CONTEXT_COLUMNS)].set_axis(features.index)
    fixture_ids = features.index.get_level_values("game_id")
    fixtures = games.reindex(fixture_ids).set_axis(features.index)
    home = context.is_home
    expected_team = fixtures.home_team_id.where(home, fixtures.away_team_id)
    expected_opponent = fixtures.away_team_id.where(home, fixtures.home_team_id)
    if (
        len(features) != len(games) * 2
        or not features.index.is_unique
        or context.isna().any().any()
        or not context.team_id.eq(expected_team).all()
        or not features.opponent_id.eq(expected_opponent).all()
        or not context.season_id.eq(fixtures.season_id).all()
        or not context.date.eq(fixtures.date).all()
        or not context.as_of.eq(context.date.dt.normalize()).all()
    ):
        raise ValueError("Missing or mismatched fixture identity in B1 prematch")
    y = fixtures.home_goals.where(home, fixtures.away_goals).astype("int64")
    return features, y.rename("goals_scored"), context


def game_rates(rates: pd.Series, context: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    home = rates.loc[context.is_home].droplevel("team_id").reindex(games.index)
    away = rates.loc[~context.is_home].droplevel("team_id").reindex(games.index)
    paired = pd.concat([home.rename("lambda_home"), away.rename("lambda_away")], axis=1)
    if not np.isfinite(paired).all().all() or paired.le(0).any().any():
        raise ValueError("Missing or invalid goal rates")
    return paired


def run_m2(
    features: pd.DataFrame,
    y: pd.Series,
    context: pd.DataFrame,
    games: pd.DataFrame,
    game_id: int,
    started: float,
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, dict[int, float]], dict[str, Any]]:
    configs = signed_configurations(_signed(LADDER))
    f5, glm = configs["f5"], configs["glm_base"]
    recipes = (
        ("T11 F5", XGBGoalConfig(**f5.parameters), f5.features, f5.half_life),
        ("T12 GLM base", GLMGoalConfig(**glm.parameters), glm.features, glm.half_life),
        ("T14 R0", GLMGoalConfig("r0"), ("is_home",), None),
        ("T14 R1", GLMGoalConfig("r1"), ("is_home", "elo_diff"), None),
    )
    predictions: dict[str, list[pd.DataFrame]] = {}
    losses: dict[str, dict[int, float]] = {}
    coefficients: list[dict[str, object]] = []
    shap: list[pd.DataFrame] = []
    for label, config, columns, half_life in recipes:
        start = config.training_start if isinstance(config, GLMGoalConfig) else 8
        for season in TEST_SEASONS:
            train = context.season_id.between(start, season - 1)
            test = context.season_id.eq(season)
            if context.loc[train, "date"].max() >= context.loc[test, "as_of"].min():
                raise ValueError(f"Noncausal fold: {label} season {season}")
            target_games = games.loc[games.season_id.eq(season)]
            X = features.loc[:, list(columns)]
            model = (
                GLMGoalModel(config, record_training_log=False)
                if isinstance(config, GLMGoalConfig)
                else XGBGoalModel(config, record_training_log=False)
            )
            weights = (
                None
                if half_life is None
                else pd.Series(
                    time_weights(context.loc[train, "season_id"], season, half_life),
                    index=context.index[train],
                )
            )
            model.fit(X.loc[train], y.loc[train], weights, context=context.loc[train])
            rates = model.predict(X.loc[test], context=context.loc[test])
            pair = game_rates(rates, context.loc[test], target_games)
            predictions.setdefault(label, []).append(m2_predictions(label, target_games, pair))
            train_rates = model.predict(X.loc[train], context=context.loc[train])
            losses.setdefault(label, {})[season] = float(
                poisson_nll(y.loc[train], train_rates).mean()
            )
            if label == "T12 GLM base" and isinstance(model, GLMGoalModel):
                coefficients.extend(
                    dict(
                        season_id=season,
                        term=term,
                        coefficient=float(value),
                        exp=float(np.exp(value)),
                    )
                    for term, value in model.coefficients.items()
                )
            if isinstance(model, XGBGoalModel):
                prepared, _ = _features(X.loc[test])
                if model._estimator is None:
                    raise ValueError("Missing fitted F5 estimator")
                matrix = xgb.DMatrix(prepared, enable_categorical=True, nthread=1)
                values = (
                    model._estimator.get_booster().predict(matrix, pred_contribs=True).astype(float)
                )
                np.testing.assert_allclose(np.exp(values.sum(axis=1)), rates, rtol=1e-6, atol=0)
                shap.append(
                    pd.DataFrame(values, index=rates.index, columns=[*columns, "bias"]).assign(
                        season_id=season
                    )
                )
            deadline(started)

    maher = configs["maher"]
    maher_config = GoalUnit("maher", maher.parameters, maher.features, 25).configuration()
    if not isinstance(maher_config, MaherGoalConfig):
        raise ValueError("Signed Maher configuration must be Maher")
    # The roster reader uses target-free inputs. The development-only GoalData
    # container would reject the two registered test seasons.
    roster = season_roster(cast(GoalData, SimpleNamespace(context=context, X=features)))
    X = features.assign(team_id=context.team_id).loc[:, list(maher.features)]
    strengths = pd.DataFrame()
    label = "T13 Maher"
    for season in TEST_SEASONS:
        test = context.loc[context.season_id.eq(season)]
        day_rates = []
        for as_of, day in test.groupby("as_of", sort=True):
            history = context.date.lt(as_of)
            daily_model = MaherGoalModel(maher_config, roster=roster, record_training_log=False)
            daily_model.fit(
                X.loc[history],
                y.loc[history],
                context=context.loc[history],
                as_of=as_of,
                prediction_features=X.loc[day.index],
            )
            day_rates.append(daily_model.predict(X.loc[day.index], context=day))
            if game_id in day.index.get_level_values("game_id"):
                strengths = daily_model.parameters.assign(log_home_advantage=daily_model.log_gamma)
            deadline(started)
        pair = game_rates(pd.concat(day_rates), test, games.loc[games.season_id.eq(season)])
        predictions.setdefault(label, []).append(m2_predictions(label, games.loc[pair.index], pair))
        train_rates = daily_model.predict(X.loc[history], context=context.loc[history])
        losses.setdefault(label, {})[season] = float(
            poisson_nll(y.loc[history], train_rates).mean()
        )
    if strengths.empty:
        raise ValueError("Missing Maher strengths for registered game")
    return (
        predictions,
        losses,
        {
            "glm_coefficients": pd.DataFrame(coefficients),
            "f5_shap": pd.concat(shap).reset_index(),
            "maher_strengths": strengths.reset_index(),
        },
    )


def m2_predictions(
    label: str,
    games: pd.DataFrame,
    pair: pd.DataFrame,
    *,
    max_goals: int | None = None,
    validation: bool = False,
) -> pd.DataFrame:
    rates = pair.to_numpy(float)
    p = (
        outcome_probabilities(poisson_score_matrix(pair.lambda_home, pair.lambda_away))
        if max_goals is None
        else poisson_outcomes(rates, max_goals=max_goals)[0]
    )
    frame = hda_frame(label, games, p, validation=validation).join(pair, validate="1:1")
    frame["poisson_nll"] = (
        poisson_nll(games[GOALS].to_numpy().ravel(), rates.ravel()).reshape(-1, 2).mean(axis=1)
    )
    return frame


def ruler(
    features: pd.DataFrame, games: pd.DataFrame, spec: Any
) -> tuple[list[pd.DataFrame], dict[int, float]]:
    label = "T22 EXP-002"
    X = games[["season_id", "elo_diff"]].copy()
    for side in ("home", "away"):
        keys = pd.MultiIndex.from_arrays(
            [games.index, games[f"{side}_team_id"]], names=features.index.names
        )
        for field in ("gf", "ga"):
            X[f"{side}_{field}"] = features[f"{field}_venue_ewma5"].reindex(keys).to_numpy(float)
    results, losses = [], {}
    for season in TEST_SEASONS:
        train, test = X.loc[X.season_id.lt(season)], X.loc[X.season_id.eq(season)]
        model = FormPoissonPredictor(with_elo=True, with_form=True, log_offset=spec.log_offset)
        model.fit(train, games.loc[train.index, GOALS])
        pair = pd.DataFrame(
            model.predict_goals(test), columns=["lambda_home", "lambda_away"], index=test.index
        )
        results.append(m2_predictions(label, games.loc[test.index], pair, max_goals=spec.max_goals))
        losses[season] = float(
            poisson_nll(
                games.loc[train.index, GOALS].to_numpy().ravel(), model.predict_goals(train).ravel()
            ).mean()
        )
    return results, losses


def m3_matrix(
    games: pd.DataFrame, fitted: ScoreFit
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    home, away = games.lambda_home.to_numpy(float), games.lambda_away.to_numpy(float)
    matrix, _ = score_matrices(home, away, games.late.to_numpy(bool), fitted)
    return matrix, match_probabilities(matrix, tail_outcome_fractions(home, away))


def run_m3(
    forecasts: dict[str, list[pd.DataFrame]],
    development: dict[str, pd.DataFrame],
    configs: dict[str, dict[str, Any]],
    game_facts: pd.DataFrame,
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, dict[int, float]], pd.DataFrame]:
    predictions: dict[str, list[pd.DataFrame]] = {}
    losses: dict[str, dict[int, float]] = {}
    coefficients: list[dict[str, object]] = []
    for pair, label in M3_NAMES.items():
        config = configs[pair]
        source = config["lambda_model"]
        upstream = forecasts[SOURCES[source]]
        out_of_fold = [
            game_facts.loc[fold.index].join(fold[["lambda_home", "lambda_away"]])
            for fold in upstream
        ]
        for season, test in zip(TEST_SEASONS, out_of_fold, strict=True):
            train = (
                development[source]
                if season == 26
                else pd.concat([development[source], out_of_fold[0]])
            )
            if (
                set(train.season_id) != set(range(11, season))
                or train.date.max() >= test.as_of.min()
            ):
                raise ValueError(f"Wrong M3 chronology: {pair}, season {season}")
            fitted = fit_scores(
                cast(Candidate, config["candidate"]),
                train.lambda_home.to_numpy(float),
                train.lambda_away.to_numpy(float),
                train.late.to_numpy(bool),
                train[GOALS].to_numpy(np.int64),
                time_weights(train.season_id, season, config["half_life"]),
            )
            matrix, p = m3_matrix(test, fitted)
            frame = hda_frame(label, test, p).assign(
                **exact_scores(matrix, test[GOALS].to_numpy(np.int64))
            )
            frame[GRID_COLUMNS] = matrix.reshape(-1, 36)
            predictions.setdefault(label, []).append(frame)
            if fitted.candidate != "C0":
                train_matrix, _ = m3_matrix(train, fitted)
                losses.setdefault(label, {})[season] = float(
                    exact_scores(train_matrix, train[GOALS].to_numpy(np.int64))[
                        "exact_log_loss"
                    ].mean()
                )
            coefficients.extend(
                dict(pair=pair, season_id=season, parameter=i, coefficient=value)
                for i, value in enumerate(fitted.coefficients)
            )
    return predictions, losses, pd.DataFrame(coefficients)


def signed_goal_references(games: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Re-score signed M2 lambda rows using the original comparison convention."""
    ladder = _signed(LADDER)
    manifest = _signed(LADDER.with_name("validation_views.manifest.json"))
    binding = manifest["binding"]
    if binding["report_sha256"] != digest(LADDER.read_bytes()):
        raise ValueError("EXP-005 validation does not match the ladder")
    units = {SOURCES[key]: config.units() for key, config in signed_configurations(ladder).items()}
    for key, columns in (("r0", ("is_home",)), ("r1", ("is_home", "elo_diff"))):
        units[f"T14 {key.upper()}"] = tuple(
            GoalUnit("glm", {"recipe": key, "training_start": 8}, columns, season)
            for season in range(11, 26)
        )
    references = {}
    for label, runs in units.items():
        frames = []
        for run in runs:
            path = LADDER.with_name(run.unit_id + ".json")
            if digest(path.read_bytes()) != binding["sources"][path.name]:
                raise ValueError(f"Changed EXP-005 unit for {label}, season {run.season}")
            payload = _signed(path)
            rates = pd.DataFrame(payload["per_team"]).set_index(["game_id", "team_id"])
            part = games.loc[games.season_id.eq(run.season)]
            pair = game_rates(rates["lambda"], rates[["is_home"]], part)
            frames.append(m2_predictions(label, part, pair, validation=True))
        references[label] = pd.concat(frames)
    return references


def validation_frames(
    games: pd.DataFrame,
    development: dict[str, pd.DataFrame],
    baselines: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    validation = signed_goal_references(games)
    for label, source in (("T8 1/3", "uniform"), ("T9 B0", "b0"), ("T10 Elo E0050", "elo")):
        frame = baselines[source]
        validation[label] = hda_frame(
            label, games.loc[frame.index], frame.to_numpy(float), validation=True
        )
    root = Path("reports/experiments/EXP-002/full")
    metadata = json.loads((root / "metadata.json").read_bytes())
    path = Path("data/derived/exp002/predictions.parquet")
    if digest(path.read_bytes()) != metadata["files"][path.name]["sha256"]:
        raise ValueError("EXP-002 validation predictions digest mismatch")
    ruler_results = pd.read_parquet(path, filters=[("config_id", "==", "P_ewma5_venue_elo")])
    ruler_results = ruler_results.set_index("game_id").sort_index()
    pair = ruler_results[["lambda_home", "lambda_away"]]
    validation["T22 EXP-002"] = m2_predictions(
        "T22 EXP-002",
        games.loc[pair.index],
        pair,
        max_goals=10,
        validation=True,
    )
    verified(EXP / "manifest.json")
    records = json.loads((EXP / "fold_parameters.json").read_bytes())
    for pair, label in M3_NAMES.items():
        source = development[pair.split("/")[0]]
        grids = replay(source, pair, records[pair])
        facts = source.loc[grids.index]
        frame = hda_frame(label, facts, grids[PROBABILITIES].to_numpy(float), validation=True)
        matrix = grids[GRID_COLUMNS].to_numpy(float).reshape(-1, 6, 6)
        validation[label] = frame.assign(**exact_scores(matrix, facts[GOALS].to_numpy(np.int64)))
    return validation


def metrics_tables(
    predictions: dict[str, pd.DataFrame],
    validation: dict[str, pd.DataFrame],
    games: pd.DataFrame,
    losses: dict[str, dict[int, float]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics, calibration, comparisons = [], [], []
    for model, test in predictions.items():
        val = validation[model]
        windows = {
            "26": test.loc[test.season_id.eq(26)],
            "27": test.loc[test.season_id.eq(27)],
            "26–27": test,
            "13–25": val.loc[val.season_id.ge(13)],
            "21–25": val.loc[val.season_id.ge(21)],
        }
        kind = "hda_log_loss"
        if "exact_log_loss" in test:
            kind = "exact_log_loss"
        if "poisson_nll" in test:
            kind = "poisson_nll"
            windows["11–25"] = val
        summary = {}
        for scope, frame in windows.items():
            if frame.empty:
                raise ValueError(f"Missing metrics input for {model}, {scope}")
            if scope == "26–27":
                evaluate_hda(model, frame, frame[PROBABILITIES].to_numpy(float))
            values = summarize(
                frame.drop(columns=GRID_COLUMNS + ["lambda_home", "lambda_away"], errors="ignore")
            )
            summary[scope] = values[kind]
            if kind == "poisson_nll":
                r0_frame, r1_frame = (
                    (predictions["T14 R0"], predictions["T14 R1"])
                    if scope in {"26", "27", "26–27"}
                    else (validation["T14 R0"], validation["T14 R1"])
                )
                r0, r1 = (
                    item.loc[frame.index, "poisson_nll"].mean() for item in (r0_frame, r1_frame)
                )
                values["elo_contribution_pct"] = float(100 * (r0 - values[kind]) / (r0 - r1))
                values["goal_geometric"] = float(np.exp(-values[kind]))
                goals = games.loc[frame.index, GOALS].to_numpy(float).ravel()
                rates = frame[["lambda_home", "lambda_away"]].to_numpy(float).ravel()
                order = np.argsort(rates, kind="stable")
                for decile, idx in enumerate(np.array_split(order, 10), 1):
                    calibration.append(
                        dict(
                            model=model,
                            scope=scope,
                            decile=decile,
                            rows=len(idx),
                            predicted=float(rates[idx].mean()),
                            observed=float(goals[idx].mean()),
                        )
                    )
            metrics.append(dict(model=model, scope=scope, games=len(frame), **values))
        comparisons.append(
            dict(
                model=model,
                metric=kind,
                train_26=losses.get(model, {}).get(26),
                train_27=losses.get(model, {}).get(27),
                validation=summary["11–25" if kind == "poisson_nll" else "13–25"],
                validation_recent=summary["21–25"],
                test_26=summary["26"],
                test_27=summary["27"],
                pooled=summary["26–27"],
            )
        )
    return pd.DataFrame(metrics), pd.DataFrame(calibration), pd.DataFrame(comparisons)


def table(frame: pd.DataFrame) -> str:
    """Render a portable Markdown table with enough digits to compare losses."""
    rows = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = [
            "—" if pd.isna(value) else f"{value:.6f}" if isinstance(value, float) else str(value)
            for value in row
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def findings(metrics: pd.DataFrame) -> str:
    """Describe changes between the preregistered scopes and the leakage gate."""
    indexed = metrics.set_index(["model", "scope"])
    f5 = indexed.loc["T15 F5/C4"]
    eligible = metrics.loc[metrics.scope.isin(["26", "27"])]
    minimum = eligible.loc[eligible.hda_log_loss.idxmin()]
    return (
        "## ממצאים\n\n"
        f"- הסף עבר בכל התצורות. הערך הנמוך בעונה בודדת היה "
        f"{minimum.hda_log_loss:.6f} ({minimum.model}, עונה {minimum.scope}).\n"
        f"- ב-F5/C4, log loss מדויק עלה מ-{f5.loc['13–25', 'exact_log_loss']:.6f} בוולידציה "
        f"ל-{f5.loc['26–27', 'exact_log_loss']:.6f} ב-test. באותם חלונות, log loss בית/תיקו/חוץ "
        f"ירד מ-{f5.loc['13–25', 'hda_log_loss']:.6f} ל-{f5.loc['26–27', 'hda_log_loss']:.6f}.\n"
        f"- ב-test המאוחד, Elo קיבל {indexed.at[('T10 Elo E0050', '26–27'), 'hda_log_loss']:.6f} "
        "בבית/תיקו/חוץ. התצורות נשמרו לפי הרישום המוקדם."
    )


def publish(
    forecasts: dict[str, list[pd.DataFrame]],
    losses: dict[str, dict[int, float]],
    diagnostics: dict[str, Any],
    features: pd.DataFrame,
    games: pd.DataFrame,
    game: int,
    validation: dict[str, pd.DataFrame],
    configs: dict[str, dict[str, Any]],
    started: float,
) -> None:
    predictions = {name: pd.concat(parts).sort_index() for name, parts in forecasts.items()}
    ids = games.index[games.season_id.isin(TEST_SEASONS)]
    if any(not p.index.equals(ids) for p in predictions.values()):
        raise ValueError("B2 prediction coverage differs from registered fixtures")
    metrics, bins, train = metrics_tables(predictions, validation, games, losses)
    result = games.loc[game, [*GOALS, "home_team_id", "away_team_id", "date", "outcome"]]
    single = pd.DataFrame([f.loc[game].rename(name) for name, f in predictions.items()])
    match_probs = single[PROBABILITIES].assign(p_actual=single[PROBABILITIES[int(result.outcome)]])
    lambdas = single[["lambda_home", "lambda_away"]].dropna()
    walkthrough_features = features.loc[[game]].reset_index()
    team_ids = [int(result.home_team_id), int(result.away_team_id)]
    shap = diagnostics["f5_shap"].loc[lambda d: d.game_id.eq(game)]
    strength = diagnostics["maher_strengths"].loc[lambda d: d.team_id.isin(team_ids)]
    chain = {
        "game_id": game,
        "result": json.loads(result.to_json(date_format="iso")),
        "lambda": json.loads(lambdas.to_json(orient="index")),
        "hda": json.loads(match_probs.to_json(orient="index")),
        "score_matrices": {
            name: predictions[name].loc[game, GRID_COLUMNS].to_numpy(float).reshape(6, 6).tolist()
            for name in M3_NAMES.values()
        },
        "m0": json.loads(walkthrough_features.to_json(orient="records", date_format="iso")),
        "f5_shap": json.loads(shap.to_json(orient="records")),
        "maher_strengths": json.loads(strength.to_json(orient="records")),
    }
    files = {}
    for name, frame in {
        "predictions": pd.concat(predictions, names=["model"]).reset_index(),
        "scope_metrics": metrics,
        "lambda_calibration": bins,
        "train_validation_test": train,
        **diagnostics,
    }.items():
        stream = io.BytesIO()
        frame.to_parquet(stream, index=False)
        files[f"{name}.parquet"] = stream.getvalue()
    files["walkthrough.json"] = journal_bytes(chain)
    manifest = envelope(
        dict(
            format_version=1,
            test_seasons=list(TEST_SEASONS),
            counts=COUNTS,
            walkthrough_game_id=game,
            files={name: digest(raw) for name, raw in files.items()},
            configuration_ids={pair: conf["config_id"] for pair, conf in configs.items()},
            snapshot_sha256=digest((ROOT / "manifest.json").read_bytes()),
            ladder_sha256=digest(LADDER.read_bytes()),
        )
    )
    files["manifest.json"] = manifest
    deadline(started)
    for name, raw in files.items():
        path = OUTPUT / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite signed B2 output: {name}")
    for name, raw in files.items():
        path = OUTPUT / name
        if not path.exists():
            atomic_bytes(path, raw)
    verified(OUTPUT / "manifest.json")
    sections = [
        "# T-016 · דוח B2",
        f"237 משחקים בעונה 26 ו-239 בעונה 27. המשחק `{game}` נרשם ב-commit לפני כל תחזית. "
        f"הריצה ארכה {monotonic() - started:.1f} שניות. סף 0.98 נבדק בכל עונה ובשתיהן יחד.",
        findings(metrics),
        "## הפסד באימון, בוולידציה וב-test\n\n" + table(train),
        "ריק בעמודת אימון משמעו שאין התאמה. אצל Maher הפסד האימון חושב על ההיסטוריה "
        "של ההתאמה היומית האחרונה בכל קיפול. אצל M3 התאמנו על λ מחוץ לקיפול מעונות 11–25 "
        "או 11–26. האחוז מתרומת Elo מחושב יחסית ל-R0 ול-R1 באותו חלון.",
        "## בית, תיקו וחוץ\n\n"
        + table(
            metrics[
                [
                    "model",
                    "scope",
                    "games",
                    "hda_log_loss",
                    "hda_rps",
                    "hda_brier",
                    "accuracy",
                    "ece",
                    "hda_geometric",
                ]
            ]
        ),
        "## שערים\n\n"
        + table(
            metrics.loc[
                metrics.poisson_nll.notna(),
                ["model", "scope", "poisson_nll", "elo_contribution_pct", "goal_geometric"],
            ]
        ),
        "## כיול λ לפי עשירונים\n\n" + table(bins),
        "## תוצאות מדויקות ותיקו\n\n"
        + table(
            metrics.loc[
                metrics.exact_log_loss.notna(),
                [
                    "model",
                    "scope",
                    "exact_log_loss",
                    "goal_difference_rps",
                    "energy",
                    "exact_brier",
                    "predicted_draw",
                    "observed_draw",
                ],
            ]
        ),
        "## מקדמי GLM\n\n" + table(diagnostics["glm_coefficients"]),
        "## מקדמי M3\n\n" + table(diagnostics["m3_coefficients"]),
        f"## דוגמת השרשרת · {game}\n\n"
        f"תוצאה בפועל {int(result.home_goals)}:{int(result.away_goals)}",
        "### פיצ'רי M0\n\n" + table(walkthrough_features.T.rename_axis("feature").reset_index()),
        "### תוחלות שערים\n\n" + table(lambdas.rename_axis("model").reset_index()),
        "### בית, תיקו וחוץ\n\n" + table(match_probs.rename_axis("model").reset_index()),
        "### כוחות Maher\n\n" + table(strength),
        "### SHAP של F5\n\n" + table(shap.T.rename_axis("term").reset_index()),
    ]
    ticks = ["0", "1", "2", "3", "4", "5+"]
    for name, matrix in chain["score_matrices"].items():
        sections.append(
            f"### {name}\n\n"
            + table(
                pd.DataFrame(matrix, index=ticks, columns=ticks)
                .rename_axis("בית / חוץ")
                .reset_index()
            )
        )
    sections.append(
        "החיזויים, המדדים והחומרים ל-B3 נשמרו ב-`data/derived/test_snapshot/` עם SHA-256."
    )
    atomic_bytes(REPORT, ("\n\n".join(sections) + "\n").encode())


def run() -> None:
    started = monotonic()
    game = registered_game()
    snapshot = b1_envelope((ROOT / "manifest.json").read_bytes())
    if snapshot["status"] != "complete" or snapshot["seasons"] != SEASONS:
        raise ValueError("B1 snapshot is incomplete")
    elo = read_block("elo", snapshot)
    games = load_matches(elo)
    key = pd.MultiIndex.from_arrays([games.index, games.home_team_id], names=elo.index.names)
    games["elo_diff"] = elo.elo_diff.reindex(key).to_numpy(float)
    if not np.isfinite(games.elo_diff).all():
        raise ValueError("Missing Elo inputs")
    if game not in games.index or games.at[game, "season_id"] != 27:
        raise ValueError("Missing registered walkthrough game")
    features, y, context = goal_rows(read_block("prematch_v2", snapshot), games)
    verified(V2 / "manifest.json")
    verified(CONFIGS / "manifest.json")
    configs = {pair: _signed(CONFIGS / (pair.replace("/", "_") + ".json")) for pair in PAIRS}
    development, references, bindings = load_inputs()
    for pair, config in configs.items():
        source = config["lambda_model"]
        if (
            config["pair"] != pair
            or config["lambda_config_id"] != bindings["lambda_config_ids"][source]
        ):
            raise ValueError(f"Frozen M3 configuration mismatch: {pair}")
    root = Path("reports/experiments/EXP-002/full")
    spec_path = root / "experiment.yaml"
    if (
        digest(spec_path.read_bytes())
        != json.loads((root / "metadata.json").read_bytes())["files"][spec_path.name]["sha256"]
    ):
        raise ValueError("Changed EXP-002 specification")
    spec = load_form_experiment(spec_path)
    with threadpool_limits(limits=1):
        validation = validation_frames(games, development, references)
    target = games.loc[games.season_id.isin(TEST_SEASONS)].copy()
    timing = context.groupby(level="game_id").as_of.first()
    rounds = features.groupby("game_id").rounds_to_stage_end.max()
    target = target.assign(
        as_of=timing.reindex(target.index), late=rounds.reindex(target.index).le(3)
    )
    if timing.reindex(target.index).isna().any() or rounds.reindex(target.index).isna().any():
        raise ValueError("Missing match timing or rounds to end of stage")
    with threadpool_limits(limits=1):
        forecasts, losses = run_baselines(games, elo_half_life())
        forecasts["T22 EXP-002"], losses["T22 EXP-002"] = ruler(features, games, spec)
        m2, m2_losses, diagnostics = run_m2(features, y, context, games, game, started)
        forecasts.update(m2)
        losses.update(m2_losses)
        m3, m3_losses, coefficients = run_m3(m2, development, configs, target)
        forecasts.update(m3)
        losses.update(m3_losses)
        diagnostics["m3_coefficients"] = coefficients
    deadline(started)
    publish(
        forecasts,
        losses,
        diagnostics,
        features,
        games,
        game,
        validation,
        configs,
        started,
    )


if __name__ == "__main__":
    run()
