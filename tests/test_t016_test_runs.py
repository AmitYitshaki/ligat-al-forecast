import hashlib

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from ligat.evaluate.test_runs import b1_envelope, evaluate_hda, game_rates
from ligat.models.training_log import journal_bytes


def test_b1_manifest_uses_journal_signature() -> None:
    payload = {"seasons": [26, 27], "status": "complete"}
    digest = hashlib.sha256(journal_bytes(payload)).hexdigest()
    assert b1_envelope(journal_bytes({"payload": payload, "sha256": digest})) == payload
    with pytest.raises(ValueError, match="Invalid B1 manifest signature"):
        b1_envelope(journal_bytes({"payload": {**payload, "status": "changed"}, "sha256": digest}))


def test_b2_stops_on_below_threshold_for_a_single_season() -> None:
    games = pd.DataFrame({"season_id": [26], "outcome": [0]})
    with pytest.raises(ValueError, match=r"T19 STOP: candidate, season\(s\) 26"):
        evaluate_hda("candidate", games, np.array([[0.5, 0.3, 0.2]]))
    assert evaluate_hda("candidate", games, np.array([[1 / 3] * 3])) == pytest.approx(np.log(3))


def test_b2_pairs_goal_rates_by_game_and_home_flag() -> None:
    index = pd.MultiIndex.from_tuples(
        [(2, 4), (1, 2), (2, 3), (1, 3)], names=["game_id", "team_id"]
    )
    rates = pd.Series([0.8, 1.1, 1.9, 2.3], index=index)
    context = pd.DataFrame({"is_home": [False, True, True, False]}, index=index)
    games = pd.DataFrame(index=pd.Index([1, 2], name="game_id"))
    result = game_rates(rates, context, games)
    np.testing.assert_array_equal(result.to_numpy(), [[1.1, 2.3], [1.9, 0.8]])
