"""EXP-006: signed development inputs, chronological score folds, and selection."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from ligat.evaluate.goals_experiment import load_goal_experiment
from ligat.evaluate.goals_lambda_bundle import (
    _digest,
    _native_folds,
    layer_data,
    load_bundle_summary,
)
from ligat.evaluate.goals_runner import goal_provenance, load_goal_inputs
from ligat.evaluate.lambda_layer import (
    LAMBDA_ROOT,
    LambdaLayerConfig,
    join_lambda_games,
    load_lambda_layer,
    write_lambda_layer,
)
from ligat.evaluate.m3_metrics import calibration_errors, exact_scores, hda_scores
from ligat.evaluate.selection import paired_statistics, rule8
from ligat.evaluate.selection_rules import (
    LeakageSuspectedError,
    close_configurations,
    leakage_check,
    metric_disagreement_entry,
    metric_disagreement_selection,
    recent_leader_flag,
)
from ligat.models.m3_scores import (
    Candidate,
    fit_scores,
    match_probabilities,
    score_matrices,
    tail_outcome_fractions,
)
from ligat.models.ordered_logit import time_weights

LAMBDA_MODELS = ("f5", "glm_base", "maher")
VALIDATION_SEASONS = tuple(range(13, 26))
LAMBDA_SEASONS = tuple(range(11, 26))
EXACT = "exact_log_loss"
HDA = "hda_log_loss"
MARGIN = "goal_difference_rps"
PROBABILITIES = ["p_home", "p_draw", "p_away"]
GRID_COLUMNS = [f"p_{i}_{j}" for i in range(6) for j in range(6)]
GOALS = ["home_goals", "away_goals"]
R1_ROOT = Path("data/derived/m2_lambda_r1_v1")


@dataclass(frozen=True)
class Correction:
    """A preregistered correction and, for C3, its seasonal half-life."""

    candidate: Candidate
    half_life: float | None = None

    @property
    def identifier(self) -> str:
        """Keep the three C3 configurations distinguishable in outputs and comparisons."""
        if self.half_life is None:
            return self.candidate
        return f"{self.candidate}-h{self.half_life:g}"


CORRECTIONS = (
    Correction("C0"),
    Correction("C1"),
    Correction("C2"),
    Correction("C3", 1),
    Correction("C3", 2),
    Correction("C3", 4),
    Correction("C4"),
)


def _baseline(path: Path, manifest_file: Path, games: pd.DataFrame, **filters: str) -> pd.DataFrame:
    import json

    identity = json.loads(manifest_file.read_bytes())
    matches = [
        record["sha256"]
        for name, record in identity["files"].items()
        if (manifest_file.parent / name).resolve() == path.resolve()
    ]
    if matches != [_digest(path.read_bytes())]:
        raise ValueError(f"Unexpected EXP-001 baseline checksum: {path}")
    frame = (
        pd.read_parquet(
            path,
            filters=[("season_id", "in", list(VALIDATION_SEASONS))]
            + [(field, "==", value) for field, value in filters.items()],
        )
        .set_index("game_id")
        .sort_index()
    )
    if (
        not frame.index.equals(games.index)
        or not frame.season_id.eq(games.season_id).all()
        or not frame.outcome.eq(games.outcome).all()
        or not frame.fold.eq(games.season_id - 10).all()
    ):
        raise ValueError(f"EXP-001 baseline population differs from EXP-006: {path}")
    return frame.loc[:, PROBABILITIES]


def load_inputs(
    *, read_only: bool = False
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify the approved M2 bundle and pair signed rates with observed development goals."""
    import json

    spec = load_goal_experiment()
    data = layer_data(load_goal_inputs(spec))
    bundle = load_bundle_summary(spec, data)
    provenance = goal_provenance(data, prematch_version=spec.raw["inputs"]["prematch_version"])
    r1 = LambdaLayerConfig(
        "glm", {"recipe": "r1", "training_start": 8}, ("is_home", "elo_diff"), "as_evaluated"
    )
    load_r1 = load_lambda_layer if read_only else write_lambda_layer
    layer = load_r1(r1, data, R1_ROOT, provenance=provenance, evaluation_root=spec.output)
    native, _ = _native_folds(spec.output, r1, provenance, data)
    exported = layer.set_index(["game_id", "team_id"]).sort_index()
    if not native.index.equals(exported.index):
        raise ValueError("R1 native and exported keys differ")
    np.testing.assert_array_equal(
        native["lambda"].to_numpy().view(np.uint64), exported["lambda"].to_numpy().view(np.uint64)
    )
    layers = {
        model: pd.read_parquet(
            LAMBDA_ROOT / model / "lambda.parquet",
            filters=[("season_id", "in", list(LAMBDA_SEASONS))],
        )
        for model in LAMBDA_MODELS
    }
    layers["r1"] = layer
    targets = data.context.assign(goals=data.y, rounds=data.X.rounds_to_stage_end)
    sides = [targets.loc[targets.is_home.eq(home)].droplevel("team_id") for home in (True, False)]
    home, away = sides
    if not home.index.equals(away.index) or not home.index.is_unique:
        raise ValueError("Target game IDs must be unique on each side")
    away = away.reindex(home.index)
    if (
        not home.season_id.eq(away.season_id).all()
        or not home.as_of.eq(away.as_of).all()
        or home.rounds.isna().any()
        or away.rounds.isna().any()
    ):
        raise ValueError("Inconsistent match dates or missing end-of-stage counts")
    identity = home[["season_id", "date", "as_of"]].assign(
        home_goals=home.goals,
        away_goals=away.goals,
        late=np.maximum(home.rounds, away.rounds).le(3),
        outcome=np.select([home.goals.gt(away.goals), home.goals.eq(away.goals)], [0, 1], 2),
    )
    by_model = {}
    for model, frame in layers.items():
        paired = join_lambda_games(frame, data)
        facts = identity.loc[identity.season_id.isin(LAMBDA_SEASONS)].sort_index()
        if not paired.index.equals(facts.index) or not paired.as_of.eq(facts.as_of).all():
            raise ValueError(f"Goal and lambda coverage differ for {model}")
        by_model[model] = paired.join(facts.drop(columns=["season_id", "as_of"]), validate="1:1")
    games = identity.loc[identity.season_id.isin(VALIDATION_SEASONS)].sort_index()
    elo_root = Path("data/derived/elo")
    calibration = Path("reports/experiments/EXP-001")
    elo_config = json.loads((elo_root / "elo_E0050_prematch.metadata.json").read_bytes())[
        "config_id"
    ]
    baselines = {
        "uniform": pd.DataFrame(1 / 3, index=games.index, columns=PROBABILITIES),
        "b0": _baseline(
            elo_root / "exp001_b0_predictions.parquet", calibration / "manifest.json", games
        ),
        "elo": _baseline(
            elo_root / "exp001_predictions_combined.parquet",
            calibration / "combined/metadata.json",
            games,
            config_id=elo_config,
        ),
    }
    signatures = {
        "m2_lambda_manifest_sha256": _digest((LAMBDA_ROOT / "manifest.json").read_bytes()),
        "r1_manifest_sha256": _digest((R1_ROOT / "manifest.json").read_bytes()),
        "lambda_config_ids": {
            name: str(frame.config_id.iloc[0]) for name, frame in by_model.items()
        },
        "ladder_sha256": bundle["ladder_sha256"],
        "match_input_sha256": provenance.input_sha256,
        "baseline_sha256": {
            "b0": _digest((elo_root / "exp001_b0_predictions.parquet").read_bytes()),
            "elo": _digest((elo_root / "exp001_predictions_combined.parquet").read_bytes()),
        },
    }
    return by_model, baselines, signatures


def evaluate_pair(
    games: pd.DataFrame, correction: Correction
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Fit each validation season on previous seasons only, and score held-out matches."""
    if set(games.season_id) != set(LAMBDA_SEASONS):
        raise ValueError("Expected only the complete 11–25 lambda seasons")
    parts, matrices, records = [], [], []
    for season in VALIDATION_SEASONS:
        train = games.loc[games.season_id.lt(season)]
        val = games.loc[games.season_id.eq(season)]
        if set(train.season_id) != set(range(11, season)) or train.date.max() >= val.as_of.min():
            raise ValueError(f"Chronological boundary crossed for {season}")
        train_home = train.lambda_home.to_numpy(float)
        train_away = train.lambda_away.to_numpy(float)
        train_late = train.late.to_numpy(bool)
        fitted = fit_scores(
            correction.candidate,
            train_home,
            train_away,
            train_late,
            train[GOALS].to_numpy(np.int64),
            time_weights(train.season_id, season, correction.half_life),
        )
        _, train_clipped = score_matrices(train_home, train_away, train_late, fitted)
        home, away = val.lambda_home.to_numpy(float), val.lambda_away.to_numpy(float)
        matrix, clipped = score_matrices(home, away, val.late.to_numpy(bool), fitted)
        probabilities = match_probabilities(matrix, tail_outcome_fractions(home, away))
        scores = exact_scores(matrix, val[GOALS].to_numpy(np.int64))
        scores.update(hda_scores(probabilities, val.outcome.to_numpy(np.int64)))
        part = val[["season_id", "outcome"]].assign(**scores)
        part[PROBABILITIES] = probabilities
        parts.append(part)
        grid = pd.DataFrame(matrix.reshape(len(val), 36), index=val.index, columns=GRID_COLUMNS)
        grid[PROBABILITIES] = probabilities
        matrices.append(grid.assign(season_id=season, train_end_season=season - 1))
        records.append(
            dict(
                season_id=season,
                train_end_season=season - 1,
                training_games=len(train),
                games=len(val),
                train_clipped=train_clipped,
                clipped=clipped,
                coefficients=list(fitted.coefficients),
                half_life=correction.half_life,
            )
        )
    return pd.concat(parts), pd.concat(matrices), records


def summarize(part: pd.DataFrame) -> dict[str, float]:
    """Average per-game losses and compute pooled calibration and geometric probabilities."""
    scores = part.drop(columns=["season_id", "outcome", *PROBABILITIES]).mean().to_dict()
    scores.update(calibration_errors(part[PROBABILITIES].to_numpy(float), part.outcome.to_numpy()))
    scores["hda_geometric"] = float(np.exp(-scores[HDA]))
    if EXACT in scores:
        scores["exact_geometric"] = float(np.exp(-scores[EXACT]))
    return {key: float(value) for key, value in scores.items()}


def fold_scores(predictions: pd.DataFrame, identifier: str) -> pd.DataFrame:
    """Keep all folds in the identical development population used by rules 4, 8 and 10."""
    records = [
        dict(
            season_id=season,
            fold=season - 10,
            config_id=identifier,
            games=len(part),
            deep_fold=True,
            **summarize(part),
        )
        for season, part in predictions.groupby("season_id", sort=True)
    ]
    scores = pd.DataFrame(records)
    try:
        leakage_check(scores, score=HDA, threshold=0.98)
    except LeakageSuspectedError as exc:
        raise LeakageSuspectedError(f"EXP-006 leakage stop for {identifier}") from exc
    return scores


def _paired(candidate: pd.DataFrame, reference: pd.DataFrame, score: str) -> dict[str, Any]:
    stats = paired_statistics(candidate, reference, score=score)
    row = asdict(stats)
    row["differences"] = stats.differences.to_dict(orient="records")
    return row


def _close(evidence: dict[str, pd.DataFrame], score: str, simple: list[str]) -> dict[str, Any]:
    close = close_configurations(evidence, score=score, simplicity_order=simple)
    return dict(
        proposal=close.proposal,
        scores=close.ranking.scores,
        winners=list(close.ranking.winners),
        close=list(close.close),
        comparisons=close.comparisons.to_dict(orient="records"),
    )


def select_pairs(folds: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Apply the preregistered RPS gate, paired entry rule and simplicity ordering."""
    all_pairs = {
        f"{model}/{c.identifier}": folds[f"{model}/{c.identifier}"]
        for model in LAMBDA_MODELS
        for c in CORRECTIONS
    }
    by_metric = {}
    for metric in (EXACT, HDA):
        screening, proposals = {}, {}
        for model in LAMBDA_MODELS:
            names = [f"{model}/{c.identifier}" for c in CORRECTIONS]
            base = folds[names[0]]
            accepted = {names[0]: base}
            for name in names[1:]:
                frame = folds[name]
                gate = paired_statistics(frame, base, score=MARGIN)
                assert gate.mean_improvement is not None and gate.se is not None
                passes_gate = gate.mean_improvement >= -gate.se
                decision = rule8(paired_statistics(frame, base, score=metric), version=2)
                screening[name] = dict(
                    passes_rps_gate=passes_gate,
                    rps_gate=_paired(frame, base, MARGIN),
                    rule8=decision.status,
                    entry=_paired(frame, base, metric),
                    rule8_criteria=dict(
                        mean=decision.mean_exceeds_se,
                        recent_count=decision.recent_count_passes,
                        recent_mean=decision.recent_mean_positive,
                    ),
                )
                if passes_gate and decision.passes:
                    accepted[name] = frame
            proposals[model] = _close(accepted, metric, [n for n in names if n in accepted])
        eligible = {p["proposal"]: folds[p["proposal"]] for p in proposals.values()}
        simple = sorted(
            eligible,
            key=lambda n: (n.split("/")[1].split("-")[0], LAMBDA_MODELS.index(n.split("/")[0])),
        )
        recent = recent_leader_flag(all_pairs, score=metric)
        by_metric[metric] = dict(
            screening=screening,
            within_model=proposals,
            between_models=_close(eligible, metric, simple),
            rule6=dict(
                flag=recent.flag,
                deep=list(recent.deep_ranking.winners),
                recent=list(recent.last5_ranking.winners),
                recent_scores=recent.last5_ranking.scores,
            ),
        )
    primary = by_metric[EXACT]["between_models"]["proposal"]
    parallel = by_metric[HDA]["between_models"]["proposal"]
    gap = _paired(folds[primary], folds[parallel], EXACT)
    split = primary != parallel and abs(gap["mean_improvement"]) > gap["se"]
    display_pair = parallel if split else primary
    elo_stats = paired_statistics(folds[display_pair], folds["elo"], score=HDA)
    clears_elo = bool(rule8(elo_stats, version=2).passes)
    assert elo_stats.mean_improvement is not None
    rps_rank = close_configurations(all_pairs, score=MARGIN, simplicity_order=list(all_pairs))
    exact_rank = close_configurations(all_pairs, score=EXACT, simplicity_order=list(all_pairs))
    return dict(
        primary=primary,
        parallel=parallel,
        split=split,
        parallel_primary_gap=gap,
        display_pair=display_pair,
        clears_elo=clears_elo,
        display_hda="elo" if not clears_elo and elo_stats.mean_improvement < 0 else display_pair,
        elo_rule8=_paired(folds[display_pair], folds["elo"], HDA),
        by_metric=by_metric,
        rule10=dict(
            selection=metric_disagreement_selection(exact_rank, rps_rank),
            exact_winners=list(exact_rank.ranking.winners),
            rps_winners=list(rps_rank.ranking.winners),
            entries=[
                name
                for name, frame in all_pairs.items()
                if not name.endswith("/C0")
                and metric_disagreement_entry(
                    paired_statistics(frame, folds[name.split("/")[0] + "/C0"], score=EXACT),
                    paired_statistics(frame, folds[name.split("/")[0] + "/C0"], score=MARGIN),
                )
            ],
        ),
        subthreshold_folds={
            name: frame.loc[frame[HDA].lt(0.98), "season_id"].tolist()
            for name, frame in folds.items()
            if frame[HDA].lt(0.98).any()
        },
    )


def run() -> None:
    """Evaluate each eligible pair and R1 baseline, then publish the complete experiment."""
    from ligat.evaluate.m3_publication import publish

    models, references, source = load_inputs()
    folds: dict[str, pd.DataFrame] = {}
    forecasts, matrices, parameters = {}, {}, {}
    with threadpool_limits(limits=1):
        for model, games in models.items():
            for correction in CORRECTIONS if model != "r1" else CORRECTIONS[:1]:
                identifier = f"{model}/{correction.identifier}"
                prediction, matrix, fitted = evaluate_pair(games, correction)
                folds[identifier] = fold_scores(prediction, identifier)
                forecasts[identifier], matrices[identifier], parameters[identifier] = (
                    prediction,
                    matrix,
                    fitted,
                )
        games = models["f5"].loc[lambda p: p.season_id.isin(VALIDATION_SEASONS)]
        for name, probabilities in references.items():
            prediction = games[["season_id", "outcome"]].join(probabilities, validate="1:1")
            metrics = hda_scores(
                prediction[PROBABILITIES].to_numpy(float), prediction.outcome.to_numpy()
            )
            forecasts[name] = prediction.assign(**metrics)
            folds[name] = fold_scores(forecasts[name], name)
    decision = select_pairs(folds)
    publish(folds, forecasts, matrices, parameters, decision, source)


if __name__ == "__main__":
    run()
