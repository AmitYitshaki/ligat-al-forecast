import json
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from ligat.viz.test_snapshot import ELO, paired_losses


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
