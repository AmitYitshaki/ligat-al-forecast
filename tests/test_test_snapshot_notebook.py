import json
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from ligat.viz.test_snapshot import (
    ELO,
    elo_composition,
    lambda_path_figures,
    lambda_path_summary,
    paired_losses,
)


def test_snapshot_paired_errors_use_same_game_and_sample_standard_error() -> None:
    predictions = pd.DataFrame(
        {
            "game_id": [1, 2, 3, 2, 1, 3],
            "model": [ELO] * 3 + ["candidate"] * 3,
            "hda_log_loss": [1.0, 2.0, 1.5, 3.0, 0.0, 1.5],
        }
    )
    row = paired_losses(predictions).set_index("model").loc["candidate"]
    assert row.games == 3
    assert row.improvement == pytest.approx(0)
    assert row.se == pytest.approx(1 / np.sqrt(3))
    assert row.z == pytest.approx(0)
    assert np.isnan(paired_losses(predictions).set_index("model").at[ELO, "z"])
    with pytest.raises(ValueError, match="same games"):
        paired_losses(predictions.iloc[:-1])


def test_test_notebook_has_no_direction_marks_or_account_paths() -> None:
    import re

    notebook = Path("notebooks/explore/test_snapshot.ipynb")
    rendered = json.dumps(json.loads(notebook.read_text(encoding="utf-8")), ensure_ascii=False)
    module = Path("ligat/viz/test_snapshot.py").read_text(encoding="utf-8")
    assert not any(chr(mark) in rendered + module for mark in (0x200E, 0x200F))
    assert not re.search(r"(?i)(?:[a-z]:[/\\]+users[/\\]+|/home/|/Users/)", rendered)


def test_elo_composition_uses_validation_cutoffs_and_test_weights() -> None:
    val = pd.DataFrame({"elo_diff": range(1, 9), "hda_log_loss": [4, 4, 3, 3, 2, 2, 1, 1]})
    test = pd.DataFrame({"elo_diff": [1, 3, 5, 7, 8, 9], "hda_log_loss": [0.5] * 6})
    table, adjusted = elo_composition(val, test)
    assert table.val_games.tolist() == [2, 2, 2, 2]
    assert table.test_games.tolist() == [1, 1, 1, 3]
    assert adjusted == pytest.approx(2.0)


def test_lambda_paths_keep_equal_groups_and_error_crosses() -> None:
    frame = pd.DataFrame(
        {
            "lambda_home": np.linspace(0.5, 2.0, 10),
            "lambda_away": [1.0] * 10,
            "home_goals": [0, 2] * 5,
            "away_goals": [1, 3] * 5,
            "outcome": [2, 2] * 5,
        }
    )
    models = {"F5": frame}
    groups = lambda_path_summary(models)
    assert groups.games.tolist() == [2] * 5
    assert groups.se_home.tolist() == pytest.approx([1.0] * 5)
    assert groups.se_away.tolist() == pytest.approx([1.0] * 5)
    assert groups.lambda_home.is_monotonic_increasing
    scatter, paths = lambda_path_figures(models, groups)
    assert len(scatter.data) == 3
    assert len(paths.data) == 2
    assert tuple(scatter.layout.xaxis.range) == tuple(paths.layout.yaxis.range)
    assert paths.data[1].error_x.array is not None and paths.data[1].error_y.array is not None


def test_lambda_paths_support_ten_groups_without_dropping_a_match() -> None:
    frame = pd.DataFrame(
        {
            "lambda_home": np.linspace(0.5, 2.0, 21),
            "lambda_away": np.ones(21),
            "home_goals": np.arange(21) % 3,
            "away_goals": np.arange(21) % 2,
        }
    )
    summary = lambda_path_summary({"F5": frame}, groups=10)
    assert summary.group.tolist() == list(range(1, 11))
    assert summary.games.tolist() == [3] + [2] * 9
    assert summary.games.sum() == 21
