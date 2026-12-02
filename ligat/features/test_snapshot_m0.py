"""Build the T-016 feature snapshot with explicit seasons and exact frozen checks."""

import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from types import FunctionType, ModuleType
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import yaml

from ligat.analysis.prepare import AnalysisTables, load_analysis_tables
from ligat.data.repository import Repository
from ligat.features import elo, form, pipeline, prematch_v2, season_context
from ligat.features.form_artifacts import E0050_PARAMS
from ligat.features.table_state import INPUT_COLUMNS, TableStateBlock, game_rows
from ligat.models.training_log import atomic_bytes, journal_bytes
from ligat.simulate.rules import SeasonRules, load_season_rules

DEVELOPMENT = tuple(range(8, 26))
TEST = (26, 27)
SNAPSHOT = (*DEVELOPMENT, *TEST)
GAME_COUNTS = {26: 237, 27: 239}
ROOT = Path("data/derived/test_snapshot_m0_v1")
_DERIVED = Path("data/derived")
FROZEN = {
    "table_state": _DERIVED / "prematch/table_state_v2.parquet",
    "elo": _DERIVED / "elo/elo_E0050_prematch.parquet",
    "form": _DERIVED / "form/form_v1.parquet",
    "season_context": _DERIVED / "prematch/season_context_v1.parquet",
    "prematch_v1": _DERIVED / "prematch/prematch_v1.parquet",
    "prematch_v2": _DERIVED / "prematch/prematch_v2.parquet",
}
OUTPUT_NAMES = {
    "table_state": "table_state_v3.parquet",
    "elo": "elo_E0050_v2.parquet",
    "form": "form_v2.parquet",
    "season_context": "season_context_v2.parquet",
    "prematch_v1": "prematch_v1_test.parquet",
    "prematch_v2": "prematch_v2_test.parquet",
}
_TIME_LIMITS = {
    "input": 6300,
    "table_state": 540,
    "elo": 180,
    "form": 360,
    "season_context": 360,
    "prematch_v1": 23400,
    "prematch_v2": 23400,
    "causality": 23400,
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extend_builders(
    module: ModuleType, names: tuple[str, ...], **dependencies: Any
) -> dict[str, Any]:
    """Use the frozen algorithms under a separate, test-only season policy.

    The development module's globals and code files are never edited. Rebind the
    functions that call a season-sensitive validator so transitive calls resolve
    the same explicit policy. Unrelated arithmetic keeps its original functions.
    """
    bindings = vars(module).copy()
    bindings.update(DEVELOPMENT_SEASONS=SNAPSHOT, **dependencies)
    for name in names:
        original = getattr(module, name)
        bound = FunctionType(
            original.__code__, bindings, name, original.__defaults__, original.__closure__
        )
        bound.__kwdefaults__ = original.__kwdefaults__
        bindings[name] = bound
    return {name: bindings[name] for name in names}


@dataclass(frozen=True)
class SnapshotBuilders:
    """The five season-sensitive entry points, isolated from their development defaults."""

    elo: Callable[..., Any]
    form: Callable[..., Any]
    context: Callable[..., Any]
    prematch_v1: Callable[..., pd.DataFrame]
    prematch_v2: Callable[..., pd.DataFrame]


def snapshot_builders() -> SnapshotBuilders:
    """Extend validation to the 8–27 snapshot without changing frozen code or rules."""
    snapshot_elo = _extend_builders(elo, ("_games", "prepare_elo", "compute_elo"))
    snapshot_form = _extend_builders(
        form, ("_rows", "neutral_form_values", "form_opening_values", "compute_form")
    )
    snapshot_context = _extend_builders(
        season_context,
        ("_rows", "season_value_inputs", "completed_sporting_positions", "compute_season_context"),
        form_opening_values=snapshot_form["form_opening_values"],
    )
    snapshot_v1 = _extend_builders(
        pipeline,
        ("_validate_identity", "_validate_blocks", "validate_prematch_frame", "build_prematch"),
        PREMATCH_ROWS=pipeline.PREMATCH_ROWS + 2 * sum(GAME_COUNTS.values()),
    )
    snapshot_v2 = _extend_builders(
        prematch_v2, ("_prepare_sources", "build_prematch_v2_additions", "build_prematch_v2")
    )
    return SnapshotBuilders(
        snapshot_elo["compute_elo"],
        snapshot_form["compute_form"],
        snapshot_context["compute_season_context"],
        snapshot_v1["build_prematch"],
        snapshot_v2["build_prematch_v2"],
    )


def load_snapshot_tables(repository: Repository) -> tuple[AnalysisTables, dict[int, list[int]]]:
    """Load both explicit populations and reject mismatches in input types or coverage."""
    development = load_analysis_tables(repository, seasons=list(DEVELOPMENT))
    test = load_analysis_tables(repository, seasons=list(SNAPSHOT))
    for name, frame in vars(development).items():
        extended = getattr(test, name)
        pd.testing.assert_series_equal(frame.dtypes, extended.dtypes, obj=f"{name} dtypes")
        levels = frame.index.levels if isinstance(frame.index, pd.MultiIndex) else [frame.index]
        other = (
            extended.index.levels if isinstance(extended.index, pd.MultiIndex) else [extended.index]
        )
        if frame.index.names != extended.index.names or (
            tuple(level.dtype for level in levels) != tuple(level.dtype for level in other)
        ):
            raise ValueError(f"Input index schema differs from development: {name}")
    rows = test.team_matches.reset_index()
    games = test.match_table
    if (
        set(games.season_id) != set(SNAPSHOT)
        or set(rows.season_id) != set(SNAPSHOT)
        or rows.loc[:, list(INPUT_COLUMNS)].isna().any().any()
        or games.index.hasnans
        or games[["home_team_id", "away_team_id"]].isna().any().any()
    ):
        raise ValueError("Test input requires seasons 8–27 and complete feature keys/values")
    for name, frame in vars(test).items():
        seasons = (
            frame["season_id"]
            if "season_id" in frame
            else (
                frame.index.get_level_values("season_id")
                if "season_id" in frame.index.names
                else []
            )
        )
        if not set(seasons) <= set(SNAPSHOT):
            raise ValueError(f"Unexpected season in {name}")
    if (
        games.loc[games.season_id.isin(DEVELOPMENT)].index.tolist()
        != development.match_table.index.tolist()
    ):
        raise ValueError("Development match keys differ from the extended input")
    schedule = yaml.safe_load(Path("config/match_overrides.yaml").read_text(encoding="utf-8"))
    exclusions = {}
    for season, expected in GAME_COUNTS.items():
        keys = games.index[games.season_id.eq(season)]
        technical = sorted(
            game
            for game, row in schedule["matches"].items()
            if row["season_id"] == season and row["action"] == "drop" and row["verified"]
        )
        if len(keys) != expected or len(technical) != 240 - expected or keys.isin(technical).any():
            raise ValueError(f"Test season {season} does not match approved technical exclusions")
        exclusions[season] = technical
    return test, exclusions


def assert_identical(actual: pd.DataFrame, expected: pd.DataFrame, *, label: str) -> None:
    """Check frame identity and the bits of every floating-point value, without casting."""
    pd.testing.assert_frame_equal(actual, expected, check_exact=True, obj=label)
    for column in expected.select_dtypes(include="floating"):
        old, new = (np.asarray(frame[column]) for frame in (expected, actual))
        if old.dtype.kind != "f":
            raise ValueError(f"Unsupported floating bit representation: {label}.{column}")
        np.testing.assert_array_equal(
            new.view(f"u{new.dtype.itemsize}"),
            old.view(f"u{old.dtype.itemsize}"),
            err_msg=f"{label}.{column} float bits",
        )


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=True)
    return buffer.getvalue()


def _development_rows(frame: pd.DataFrame, game_ids: pd.Index) -> pd.DataFrame:
    return frame.loc[frame.index.get_level_values("game_id").isin(game_ids)]


def _write_once(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Existing snapshot output differs: {path}")
        return
    atomic_bytes(path, content)


def _signed(payload: dict[str, Any]) -> bytes:
    return journal_bytes({"payload": payload, "sha256": _digest(journal_bytes(payload))})


def _save_block(
    root: Path, name: str, frame: pd.DataFrame, matches: pd.DataFrame
) -> tuple[pd.DataFrame, str]:
    old_file = FROZEN[name]
    metadata = json.loads(old_file.with_suffix(".metadata.json").read_bytes())
    old_bytes = old_file.read_bytes()
    checksum = _digest(old_bytes)
    if checksum != metadata["artifact_sha256"] or metadata["seasons"] != list(DEVELOPMENT):
        raise ValueError(f"Invalid development reference for {name}")
    frozen = pd.read_parquet(io.BytesIO(old_bytes))
    raw = _parquet(frame)
    published = pd.read_parquet(io.BytesIO(raw))
    game_ids = published.index.get_level_values("game_id")
    if (
        game_ids.nunique() != len(matches)
        or not game_ids.isin(matches.index).all()
        or len(published) != 2 * len(matches)
        or not published.index.is_unique
        or not published.groupby(level="game_id").size().eq(2).all()
    ):
        raise ValueError(f"Snapshot coverage differs from input matches: {name}")
    if "season_id" in published and not np.array_equal(
        published.season_id.to_numpy(), matches.season_id.reindex(game_ids).to_numpy()
    ):
        raise ValueError(f"Snapshot seasons differ from input matches: {name}")
    dev_ids = matches.index[matches.season_id.isin(DEVELOPMENT)]
    assert_identical(_development_rows(published, dev_ids), frozen, label=name)
    directory = root / name
    filename = OUTPUT_NAMES[name]
    record = _signed(
        dict(
            component=name,
            artifact=filename,
            artifact_sha256=_digest(raw),
            seasons=list(SNAPSHOT),
            rows=len(published),
            columns=list(published),
            index_columns=list(published.index.names),
            development_reference=old_file.as_posix(),
            development_sha256=checksum,
            development_rows=len(frozen),
            canonical_format="parquet",
        )
    )
    for dest, contents in ((directory / filename, raw), (directory / "manifest.json", record)):
        _write_once(dest, contents)
    return published, _digest(record)


def _compute_block(
    name: str,
    tables: AnalysisTables,
    rules: dict[int, SeasonRules],
    previous: dict[str, pd.DataFrame],
    builders: SnapshotBuilders,
) -> pd.DataFrame:
    if name == "table_state":
        return TableStateBlock(rules).compute(tables)
    if name == "elo":
        return builders.elo(tables, previous["table_state"].nothing_to_play, E0050_PARAMS).prematch
    if name == "form":
        return builders.form(tables, rules).features
    if name == "season_context":
        return builders.context(tables, rules).features
    if name == "prematch_v1":
        return builders.prematch_v1(**previous)
    if name == "prematch_v2":
        return builders.prematch_v2(previous["prematch_v1"], previous["form"])
    raise ValueError(f"Unknown snapshot block: {name}")


def _check_causality(
    tables: AnalysisTables,
    rules: dict[int, SeasonRules],
    original: dict[str, pd.DataFrame],
    builders: SnapshotBuilders,
) -> dict[int, dict[str, Any]]:
    rows = game_rows(tables)
    match_dates = tables.match_table.date.dt.normalize()
    if not original["prematch_v2"].as_of.eq(original["prematch_v2"].date.dt.normalize()).all():
        raise ValueError("Snapshot as_of disagrees with the local calendar")
    results = {}
    for season in TEST:
        dates = match_dates.loc[tables.match_table.season_id.eq(season)]
        ordered_days = dates.drop_duplicates().sort_values()
        cutoff = ordered_days.iloc[len(ordered_days) // 2]
        changed = dates.index[dates.ge(cutoff)]
        protected = dates.index[dates.le(cutoff)]
        team_rows = tables.team_matches.copy()
        mask = team_rows.index.get_level_values("game_id").isin(changed)
        for side, column in ((True, "goals_scored"), (False, "goals_conceded")):
            affected = mask & team_rows.is_home.eq(side)
            team_rows.loc[affected, column] += 1
        changed_matches = tables.match_table.copy()
        changed_matches.loc[changed, "home_goals"] += 1
        revised = replace(tables, team_matches=team_rows, match_table=changed_matches)
        recomputed: dict[str, pd.DataFrame] = {}
        for name in FROZEN:
            frame = _compute_block(name, revised, rules, recomputed, builders)
            recomputed[name] = pd.read_parquet(io.BytesIO(_parquet(frame)))
            first = _development_rows(recomputed[name], protected)
            second = _development_rows(original[name], protected)
            assert_identical(first, second, label=f"as_of {season}/{name}")
        results[season] = dict(
            cutoff=cutoff.isoformat(),
            protected_games=len(protected),
            changed_games=len(changed),
            same_day_games=int(rows.loc[rows.season_id.eq(season)].as_of.eq(cutoff).sum() // 2),
        )
    return results


def _elapsed(stage: str, started: float) -> float:
    elapsed = perf_counter() - started
    if elapsed > _TIME_LIMITS[stage]:
        raise TimeoutError(f"B1 exceeded its A0 time limit for {stage}: {elapsed:.2f}s")
    return elapsed


def run(root: Path = ROOT) -> dict[str, Any]:
    """Run B1 in order, stopping on any coverage, equality or causality failure."""
    if (
        not root.resolve().is_relative_to(_DERIVED.resolve())
        or root.resolve() == _DERIVED.resolve()
    ):
        raise ValueError("T-016 outputs require a dedicated derived directory")
    if any(root.resolve().is_relative_to(path.parent.resolve()) for path in FROZEN.values()):
        raise ValueError("T-016 cannot publish inside an existing development layer")
    started = perf_counter()
    tables, technical = load_snapshot_tables(Repository())
    timings = {"input": _elapsed("input", started)}
    print(f"input: {timings['input']:.2f}s, coverage {GAME_COUNTS}", flush=True)
    rules = {s: rule for s, rule in load_season_rules().items() if s in SNAPSHOT}
    if set(rules) != set(SNAPSHOT):
        raise ValueError("Missing competition rules for test snapshot")
    builders = snapshot_builders()
    blocks: dict[str, pd.DataFrame] = {}
    manifests = {}
    for name in FROZEN:
        started = perf_counter()
        frame = _compute_block(name, tables, rules, blocks, builders)
        _elapsed(name, started)
        blocks[name], manifests[name] = _save_block(root, name, frame, tables.match_table)
        timings[name] = _elapsed(name, started)
        print(f"{name}: 8–25 bit identity pass, {timings[name]:.2f}s", flush=True)
    started = perf_counter()
    leakage = _check_causality(tables, rules, blocks, builders)
    timings["causality"] = _elapsed("causality", started)
    recorded = dict(
        format_version=1,
        seasons=list(SNAPSHOT),
        test_counts=GAME_COUNTS,
        excluded_games=technical,
        manifests=manifests,
        as_of_probes=leakage,
        status="complete",
    )
    _write_once(root / "manifest.json", _signed(recorded))
    return dict(timings=timings, **recorded)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
