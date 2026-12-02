"""Focused guards for the T-016 feature snapshot and its frozen inputs."""

import io

import numpy as np
import pandas as pd
import pytest

from ligat.features import elo, form, pipeline, prematch_v2, season_context
from ligat.features.test_snapshot_m0 import SNAPSHOT, assert_identical, snapshot_builders


def test_snapshot_adapters_preserve_frozen_development_defaults():
    modules = (elo, form, season_context, pipeline, prematch_v2)
    before = [tuple(module.DEVELOPMENT_SEASONS) for module in modules]
    builders = snapshot_builders()
    assert [
        function.__globals__["DEVELOPMENT_SEASONS"]
        for function in (
            builders.elo,
            builders.form,
            builders.context,
            builders.prematch_v1,
            builders.prematch_v2,
        )
    ] == [SNAPSHOT] * len(modules)
    assert [tuple(module.DEVELOPMENT_SEASONS) for module in modules] == before
    assert pipeline.PREMATCH_ROWS == 8630
    assert builders.prematch_v1.__globals__["PREMATCH_ROWS"] == 9582


def test_equal_parquet_reads_keep_frozen_identity_without_output_cast():
    frame = pd.DataFrame(
        {"value": [1.25, -0.0]},
        index=pd.MultiIndex.from_arrays(
            [[1, 2], pd.array([10, 11], dtype="Int64")], names=["game_id", "team_id"]
        ),
    )
    raw = io.BytesIO()
    frame.to_parquet(raw)
    actual = pd.read_parquet(raw)
    expected = pd.read_parquet(raw)
    assert str(frame.index.levels[1].dtype) == "Int64"
    assert_identical(actual, expected, label="synthetic snapshot")
    actual.loc[(2, 11), "value"] = 0.0
    assert not np.signbit(actual.loc[(2, 11), "value"])
    with pytest.raises(AssertionError, match="float bits"):
        assert_identical(actual, expected, label="synthetic snapshot")
