from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from ligat.evaluate.test_runs import M3_NAMES
from ligat.viz.model_names import (
    MODELS,
    TEST_IDS,
    model_figure,
    model_name,
    order_by_family,
    sort_results,
)
from ligat.viz.test_snapshot import snapshot_table


def test_approved_names_are_unique_within_each_notebook() -> None:
    assert len(TEST_IDS) == 13 and set(M3_NAMES.values()) <= TEST_IDS.keys()
    for keys in (TEST_IDS, MODELS):
        assert len({model_name(key).name for key in keys}) == len(keys)
        assert len([key for key in keys if model_name(key).name.endswith("★")]) == 1
    assert model_name("T15 F5/C4") == model_name("f5/C4")
    assert model_name("glm_base/C3-h2").name.endswith("מחצית 2 עונות")
    with pytest.raises(KeyError):
        model_name("unknown")


def test_signed_identifiers_are_mapped(real_tables) -> None:
    paths = [
        Path("data/derived") / sub
        for sub in ("test_snapshot/scope_metrics.parquet", "exp006/scope_metrics.csv")
    ]
    if not all(path.is_file() for path in paths):
        pytest.skip("The signed metrics stay local")
    test_keys = pd.read_parquet(paths[0], columns=["model"]).model.unique()
    dev_keys = pd.read_csv(paths[1], usecols=["pair"]).pair.unique()
    assert set(test_keys) == TEST_IDS.keys()
    for keys in (test_keys, dev_keys):
        assert len({model_name(key).name for key in keys}) == len(keys)


def test_sorting_keeps_full_precision_and_marks_the_best() -> None:
    values = pd.DataFrame(
        {
            "model": ["T11 F5", "T8 1/3", "T10 Elo E0050", "T15 F5/C4"],
            "loss": [1.00002, 0.9, 1.00004, 1.00001],
        }
    )
    sorted_results = sort_results(values, "loss")
    assert sorted_results.model.tolist() == ["T15 F5/C4", "T11 F5", "T10 Elo E0050", "T8 1/3"]
    assert sorted_results.attrs["highlight_rows"] == (0,)
    pd.testing.assert_frame_equal(
        sorted_results.set_index("model").sort_index(), values.set_index("model").sort_index()
    )
    family_order = order_by_family(values, "loss")
    assert family_order.model.tolist() == [
        "T8 1/3",
        "T10 Elo E0050",
        "T11 F5",
        "T15 F5/C4",
        "ממוצע",
        "חציון",
    ]
    assert family_order.attrs["highlight_rows"] == (1,)
    assert family_order.loss.iloc[-2:].tolist() == pytest.approx(
        [values.loss.mean(), values.loss.median()]
    )
    markup = snapshot_table(values, metric="loss")
    assert markup.count('style="font-weight:bold;') == 1
    assert "1.0000" in markup and "T15" not in markup


def test_figure_keeps_numeric_data_and_uses_family_color() -> None:
    original = go.Figure(go.Scatter(name="f5/C4", x=[1, 2], y=[0.1, 0.7]))
    labelled = model_figure(original)
    assert original.data[0].name == "f5/C4"
    assert labelled.data[0].name == model_name("f5/C4").name
    assert labelled.data[0].line.color == model_name("f5/C4").color
    assert labelled.data[0].y == original.data[0].y
