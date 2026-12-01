"""Replay the frozen EXP-006 folds and publish the H-SH39 configurations."""

import io
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from ligat.evaluate.goals_lambda_bundle import _digest, _signed
from ligat.evaluate.goals_runner import _payload_digest
from ligat.evaluate.m3_experiment import (
    EXACT,
    GOALS,
    GRID_COLUMNS,
    HDA,
    PROBABILITIES,
    load_inputs,
    summarize,
)
from ligat.evaluate.m3_metrics import exact_scores, hda_scores
from ligat.models.m3_scores import (
    Candidate,
    ScoreFit,
    match_probabilities,
    score_matrices,
    tail_outcome_fractions,
)
from ligat.models.training_log import atomic_bytes, journal_bytes

EXP = Path("data/derived/exp006")
V1 = Path("data/derived/m3_scores_v1")
V2 = Path("data/derived/m3_scores_v2")
CONFIGS = Path("data/derived/m3_test_configs_v1")
PAIRS = ("f5/C4", "f5/C0", "glm_base/C4", "maher/C2")


def verified(path: Path) -> dict[str, Any]:
    """Verify the manifest signature and each of its immediate artifact digests."""
    manifest = _signed(path)
    for name, digest in manifest["files"].items():
        if _digest((path.parent / name).read_bytes()) != digest:
            raise ValueError(f"Bad digest: {name}")
    return manifest


def envelope(payload: dict[str, Any]) -> bytes:
    """Serialize using the EXP-006 signature convention."""
    return journal_bytes(dict(payload=payload, sha256=_payload_digest(payload)))


def replay(frame: pd.DataFrame, pair: str, records: list[dict[str, Any]]) -> pd.DataFrame:
    """Predict held-out development rows using only the supplied saved parameters."""
    if [r["season_id"] for r in records] != list(range(13, 26)):
        raise ValueError(f"Missing saved folds for {pair}")
    candidate = cast(Candidate, pair.split("/")[1].split("-")[0])
    parts = []
    for record in records:
        season = record["season_id"]
        games = frame.loc[frame.season_id.eq(season)]
        if len(games) != record["games"] or record["train_end_season"] != season - 1:
            raise ValueError(f"Unexpected coverage for {pair} season {season}")
        fit = ScoreFit(candidate, tuple(record["coefficients"]))
        home, away = games.lambda_home.to_numpy(float), games.lambda_away.to_numpy(float)
        matrix, clipped = score_matrices(home, away, games.late.to_numpy(bool), fit)
        if clipped != record["clipped"]:
            raise ValueError(f"Clipping differs for {pair} season {season}")
        p = match_probabilities(matrix, tail_outcome_fractions(home, away))
        grid = pd.DataFrame(matrix.reshape(len(games), 36), index=games.index, columns=GRID_COLUMNS)
        grid[PROBABILITIES] = p
        parts.append(grid.assign(season_id=season, train_end_season=season - 1))
    return pd.concat(parts)


def check_scores(grid: pd.DataFrame, facts: pd.DataFrame, pair: str) -> dict[str, float]:
    """Compare every metric at the precision of the signed EXP-006 results and A1."""
    facts = facts.reindex(grid.index)
    matrix = grid[GRID_COLUMNS].to_numpy(float).reshape(-1, 6, 6)
    p = grid[PROBABILITIES].to_numpy(float)
    scores = facts[["season_id", "outcome"]].assign(
        **exact_scores(matrix, facts[GOALS].to_numpy(np.int64)),
        **hda_scores(p, facts.outcome.to_numpy(np.int64)),
    )
    scores[PROBABILITIES] = p
    expected = pd.read_csv(EXP / "scope_metrics.csv", float_precision="round_trip").set_index(
        ["scope", "pair"]
    )
    for scope, rows in (("13–25", scores), ("21–25", scores.loc[scores.season_id.ge(21)])):
        actual = summarize(rows)
        reference = expected.loc[(scope, pair)]
        np.testing.assert_allclose(
            list(actual.values()),
            reference[list(actual)].to_numpy(float),
            rtol=0,
            atol=1e-14,
            err_msg=f"A1 mismatch: {scope} {pair}",
        )
        if actual[HDA] < 0.98:
            raise ValueError(f"Leakage stop for {pair} in {scope}")
    return summarize(scores)


def run() -> None:
    """Publish only after a round-trip of the proposed Parquet matches A1."""
    experiment = verified(EXP / "manifest.json")
    verified(V1 / "manifest.json")
    fitted = json.loads((EXP / "fold_parameters.json").read_bytes())
    original = _signed(V1 / "frozen_config.json")
    models, _, inputs = load_inputs()
    if inputs != experiment["sources"]:
        raise ValueError("A2 input provenance differs from EXP-006")
    configs = {PAIRS[1]: original}
    for pair in (PAIRS[0], *PAIRS[2:]):
        model, candidate = pair.split("/")
        conf = {k: v for k, v in original.items() if k != "config_id"}
        conf.update(
            pair=pair,
            candidate=candidate,
            lambda_model=model,
            lambda_config_id=inputs["lambda_config_ids"][model],
            half_life=fitted[pair][0]["half_life"],
            display_hda=pair,
        )
        conf["config_id"] = "m3-" + _payload_digest(conf)
        configs[pair] = conf
    conf = configs[PAIRS[0]]
    with threadpool_limits(limits=1):
        grid = replay(models["f5"], PAIRS[0], fitted[PAIRS[0]])
        grid = grid.assign(config_id=conf["config_id"], lambda_config_id=conf["lambda_config_id"])
        stream = io.BytesIO()
        grid.reset_index().sort_values("game_id", ignore_index=True).to_parquet(stream, index=False)
        raw = stream.getvalue()
        roundtrip = pd.read_parquet(io.BytesIO(raw)).set_index("game_id").reindex(grid.index)
        actual = check_scores(roundtrip, models["f5"], PAIRS[0])
    report = Path("data/reports/T-015/A1_report.md").read_text(encoding="utf-8")
    section = report.split("## כל הזוגות וקווי הבסיס · 13–25", 1)[1].split("\n## ", 1)[0]
    line = next(line for line in section.splitlines() if line.startswith("| f5/C4 |"))
    header = next(line for line in section.splitlines() if line.startswith("| pair |"))
    displayed = dict(zip(header.split("|"), line.split("|"), strict=True))
    for label, metric in actual.items():
        if displayed[f" {label} "].strip() != f"{metric:.6f}":
            raise ValueError(f"Displayed A1 metric mismatch: {label}")
    layer = {"scores.parquet": raw, "frozen_config.json": envelope(conf)}
    config_files = {pair.replace("/", "_") + ".json": envelope(c) for pair, c in configs.items()}
    files = {}
    for directory, entries in ((V2, layer), (CONFIGS, config_files)):
        manifest = dict(
            format_version=1,
            rows=len(grid),
            seasons=list(range(13, 26)),
            chosen_pair=PAIRS[0],
            config_id=conf["config_id"],
            sources=inputs,
            files={name: _digest(data) for name, data in entries.items()},
        )
        files.update({directory / name: data for name, data in entries.items()})
        files[directory / "manifest.json"] = envelope(manifest)
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Existing signed A2 artifact differs: {path}")
    for path, data in files.items():
        if not path.exists():
            atomic_bytes(path, data)
    print(f"{len(grid)} rows; exact={actual[EXACT]:.6f}; HDA={actual[HDA]:.6f}")


if __name__ == "__main__":
    run()
