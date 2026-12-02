import json
import re
from base64 import b64decode
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from numpy.typing import NDArray

from ligat.evaluate.m3_a2 import PAIRS
from ligat.evaluate.m3_experiment import GRID_COLUMNS
from ligat.viz import m3_notebook as viz
from ligat.viz.m3_notebook import (
    SCORE_MAP_PAIRS,
    SENSITIVITY_METRICS,
    _heatmaps,
    _rank_hits,
    baseline_chart,
    dixon_coles_example,
    draw_calibration,
    fold_data,
    four_cells,
    likelihood_profile,
    loss_training_chart,
    normalized_score_chart,
    poisson_example,
    season_chart,
    season_forecasts,
    sensitivity_chart,
    shape_effect_chart,
    shape_gallery,
    source_shape_chart,
    stage_rho,
    table,
)

NOTEBOOK = Path("notebooks/explore/06_scores.ipynb")


def test_score_rank_uses_matrix_order_for_equal_probabilities() -> None:
    matrix = np.zeros((2, 6, 6))
    matrix[:, 3, :2] = 0.5
    metrics, ranks, first = _rank_hits(matrix, np.array([18, 19]))
    assert ranks.tolist() == [1, 2]
    assert first.tolist() == [18, 18]
    assert metrics["expected_top_1"] == 0.5


def test_hit_examples_pick_by_date_then_id_and_keep_score_ties_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games = [20, 11, 22, 10, 12]
    facts = pd.DataFrame(
        {
            "season_id": [25] * 5,
            "date": pd.to_datetime(
                ["2024-01-03", "2024-01-02", "2024-01-01", "2024-01-03", "2024-01-01"]
            ),
            "home_goals": [0, 1, 1, 0, 1],
            "away_goals": [0, 1, 1, 0, 1],
            "lambda_home": [1.2] * 5,
            "lambda_away": [0.8] * 5,
        },
        index=games,
    )
    grid = pd.DataFrame(np.zeros((5, 36)), columns=GRID_COLUMNS, index=games)
    grid.loc[10, ["p_0_0", "p_1_1"]] = 0.3
    grid.loc[22, ["p_0_0", "p_0_1", "p_1_1"]] = [0.3, 0.3, 0.2]

    def read_teams(
        path: Path, *, columns: list[str], filters: list[tuple[str, str, Any]]
    ) -> pd.DataFrame:
        assert path.name == "matches.parquet"
        assert filters == [("season_id", "==", 25), ("game_id", "in", [10, 22])]
        return pd.DataFrame([[10, 1061, 1005], [22, 1005, 1061]], columns=columns)

    monkeypatch.setattr(pd, "read_parquet", read_teams)
    summaries, top = viz.hit_examples(
        {"models": {"f5": facts}, "grids": {"f5/C4": grid}},
        {"ranks": {"F5/C4": [1, 2, 3, 1, 4]}},
    )
    assert summaries.game_id.tolist() == [10, 22]
    assert summaries.result.tolist() == ["0:0", "1:1"]
    assert summaries.iloc[0].away_team == summaries.iloc[1].home_team == "מכבי חיפה"
    assert summaries["rank"].tolist() == [1, 3]
    assert top.loc[top.example.eq("א"), "score"].tolist()[:2] == ["0:0", "1:1"]
    assert top.loc[top.example.eq("ב"), "score"].tolist()[:3] == ["0:0", "0:1", "1:1"]


def test_example_scores_report_exact_log_loss_and_stable_realized_rank() -> None:
    grid = pd.DataFrame(np.zeros((1, 36)), columns=GRID_COLUMNS, index=[25])
    grid.loc[25, ["p_0_0", "p_0_1", "p_2_1"]] = [0.2, 0.1, 0.1]
    grid = grid.assign(p_home=0.3, p_draw=0.3, p_away=0.4)
    facts = pd.DataFrame({"lambda_home": [1.2], "lambda_away": [1.4]}, index=[25])
    scores = viz.example_scores(
        {
            "models": {key: facts for key in ("f5", "glm_base", "maher")},
            "grids": {pair: grid for pair in PAIRS},
        },
        25,
        2,
        1,
    )
    assert scores["rank"].tolist() == [3] * 4
    assert scores["mode"].tolist() == ["0:0"] * 4
    np.testing.assert_allclose(scores.exact_log_loss.to_numpy(float), -np.log(0.1))


def _plot_values(values: Any) -> NDArray[np.float64]:
    if isinstance(values, dict):
        array = np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"])
        shaped = (
            array.reshape(tuple(int(n) for n in values["shape"].split(",")))
            if "shape" in values
            else array
        )
        return shaped.astype(float)
    return np.asarray(values, dtype=float)


def test_shape_gallery_uses_fold_25_and_distinguishes_end_of_stage() -> None:
    fits = {
        "C1": [0.05],
        "C2": [-0.06],
        "C3-h1": [-0.01],
        "C3-h2": [-0.02],
        "C3-h4": [-0.03],
        "C4": [-0.08, -0.02, 0.13],
    }
    bundle = {
        "records": {
            f"f5/{name}": [
                {"season_id": 24, "coefficients": [0.0] * len(coefs)},
                {"season_id": 25, "coefficients": coefs},
            ]
            for name, coefs in fits.items()
        }
    }
    table = shape_gallery(bundle).set_index("score")
    assert list(table.index) == ["0:0", "1:1", "2:2", "1:0", "0:1"]
    assert table.at["0:0", "F5/C2"] == pytest.approx(1.1056)
    assert table.at["2:2", "F5/C2"] == 1
    assert table.iloc[0, -2] > 1 > table.iloc[0, -1]
    chart = shape_effect_chart(table.reset_index(), "השוואה")
    np.testing.assert_allclose(_plot_values(chart.data[1].y), table["F5/C2"])
    assert chart.layout.shapes[0].y0 == chart.layout.shapes[0].y1 == 1


def test_stage_rho_uses_raw_gap_and_one_late_offset() -> None:
    bundle = {
        "records": {
            "f5/C4": [{"season_id": 25, "coefficients": [-0.08, -0.02, 0.13]}],
        }
    }
    rows, figure = stage_rho(bundle)
    assert rows.gap.iloc[-1] == 1.5
    assert rows.regular.iloc[-1] == pytest.approx(-0.11)
    np.testing.assert_allclose(rows.late - rows.regular, 0.13)
    np.testing.assert_allclose(_plot_values(figure.data[1].y), rows.late)


def test_season_chart_reuses_game_aligned_draw_probabilities() -> None:
    facts = pd.DataFrame(
        {
            "season_id": [13, 13, 14],
            "home_goals": [1, 2, 3],
            "away_goals": [1, 0, 1],
            "outcome": [1, 0, 0],
            "lambda_home": [1.0, 2.0, 3.0],
            "lambda_away": [0.5, 1.0, 2.0],
        }
    )
    grids = {pair: pd.DataFrame({"p_draw": [0.1, 0.3, 0.5]}) for pair in SCORE_MAP_PAIRS}
    bundle = {
        "models": {name: facts for name in ("f5", "glm_base", "maher", "r1")},
        "grids": grids,
    }
    rows = season_forecasts(bundle, fold_data(bundle))
    assert rows["F5"].tolist() == [2.25, 5.0]
    assert rows["F5/C4"].tolist() == [0.2, 0.5]
    figure = season_chart(rows)
    assert len(figure.data) == 11
    np.testing.assert_allclose(_plot_values(figure.data[-1].y), [0.2, 0.5])
    grids["f5/C4"] = grids["f5/C4"].iloc[:2]
    with pytest.raises(ValueError, match="unpaired"):
        season_forecasts(bundle, fold_data(bundle))


def test_sensitivity_heatmaps_share_zero_center_and_seven_metrics() -> None:
    metrics = list(SENSITIVITY_METRICS)
    pre = pd.DataFrame([[1] * 7, [-2] * 7], columns=metrics).assign(scenario=["ראשון", "שני"])
    walk = pre.copy()
    walk[metrics[-1]] = [0, 3]
    chart = sensitivity_chart(pre, walk)
    assert (
        chart.layout.coloraxis.cmin,
        chart.layout.coloraxis.cmid,
        chart.layout.coloraxis.cmax,
    ) == (
        -3,
        0,
        3,
    )
    assert [trace.coloraxis for trace in chart.data] == ["coloraxis", "coloraxis"]
    np.testing.assert_array_equal(_plot_values(chart.data[1].z), walk[metrics])


def test_loss_training_chart_uses_same_observed_draw_line_for_both_shapes() -> None:
    table = pd.DataFrame(
        [("ρ", "Energy", -0.04, 0.26), ("δ", "Energy", -0.112, 0.237)],
        columns=["family", "loss", "parameter", "draw"],
    )
    chart = loss_training_chart(table, 0.269)
    assert len(chart.data) == 4
    assert [shape.x0 for shape in chart.layout.shapes] == [0.269, 0.269]
    np.testing.assert_allclose(_plot_values(chart.data[-1].x), [0.237])


def test_normalized_score_chart_uses_each_metrics_own_minimum() -> None:
    table = pd.DataFrame([["2:2", 4, 1], ["3:2", 4, 2]], columns=["forecast", "exact", "margin"])
    chart = normalized_score_chart(table)
    np.testing.assert_allclose(_plot_values(chart.data[0].y), [1, 1])
    np.testing.assert_allclose(_plot_values(chart.data[1].y), [1, 2])


def test_source_shape_chart_keeps_scores_on_original_scale() -> None:
    table = pd.DataFrame(
        [("F5/C0", 2.78), ("F5/C4", 2.77), ("R1/C0", 2.79)],
        columns=["pair", "exact_log_loss"],
    )
    chart = source_shape_chart(table)
    assert list(chart.data[0].x) == ["F5", "R1"]
    np.testing.assert_allclose(_plot_values(chart.data[0].y), [2.78, 2.79])
    assert chart.data[1].name == "C4"


def test_draw_calibration_counts_matches_in_each_probability_bin() -> None:
    facts = pd.DataFrame({"outcome": [1, 0, 1]}, index=[7, 8, 9])
    grid = pd.DataFrame({"p_draw": [0.22, 0.28, 0.33]}, index=facts.index)
    bundle = {
        "models": {"f5": facts},
        "grids": {pair: grid for pair in ("f5/C0", "f5/C4", "maher/C2")},
    }
    rows, chart = draw_calibration(bundle)
    assert rows.groupby("pair").games.sum().tolist() == [3, 3, 3]
    assert [trace.name for trace in chart.data[1:]] == ["F5/C0", "F5/C4", "Maher/C2"]
    np.testing.assert_allclose(_plot_values(chart.data[1].y), [0.5, 1.0])


def test_baseline_chart_subtracts_from_elo_and_separates_references() -> None:
    rows = [
        (25, key, score)
        for key, score in (
            ("elo", 1.0),
            ("f5/C0", 0.98),
            ("f5/C4", 1.01),
            ("r1/C0", 1.02),
            ("uniform", 1.1),
            ("b0", 1.08),
        )
    ]
    chart = baseline_chart(
        {"folds": pd.DataFrame(rows, columns=["season_id", "config_id", "hda_log_loss"])}
    )
    assert [trace.yaxis for trace in chart.data] == ["y", "y", "y", "y2", "y2"]
    assert _plot_values(chart.data[0].y) == pytest.approx([0.02])
    assert _plot_values(chart.data[1].y) == pytest.approx([-0.01])


def _markdown_sources() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    ]


def test_four_cells_show_dixon_coles_multipliers() -> None:
    frame = four_cells(
        {"records": {"f5/C0": [{"coefficients": []}], "f5/C2": [{"coefficients": [-0.1]}]}}
    ).set_index("shape")
    cells = ["0:0", "1:0", "0:1", "1:1"]
    assert [frame.at["C2", cell].split()[-1] for cell in cells] == [
        "×1.1760",
        "×0.8900",
        "×0.8400",
        "×1.1000",
    ]
    assert all(frame.at["C0", cell].endswith("×1.0000") for cell in cells)


def test_actual_score_marker_keeps_home_on_vertical_axis() -> None:
    grid = np.full((6, 6), 1 / 36)
    fig = _heatmaps([("F5/C4", grid), ("F5/C0", grid)], (2, 1))
    for marker in (fig.data[1], fig.data[3]):
        assert list(marker.x) == ["1"]
        assert list(marker.y) == ["2"]


def test_score_notebook_and_its_module_contain_no_direction_marks() -> None:
    marks = r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
    content = json.dumps(json.loads(NOTEBOOK.read_text(encoding="utf-8")), ensure_ascii=False)
    module = Path("ligat/viz/m3_notebook.py").read_text(encoding="utf-8")
    assert not re.search(marks, content + module)
    figure_json = _heatmaps([("תוצאה 1:0", np.full((6, 6), 1 / 36))]).to_json()
    rendered = json.dumps(json.loads(figure_json), ensure_ascii=False)
    assert not re.search(marks, rendered)


def test_score_notebook_markdown_has_explicit_rtl_wrappers() -> None:
    sections = _markdown_sources()
    assert sections
    for section in sections:
        assert section.startswith('<div dir="rtl"')
        assert section.endswith("\n\n</div>")
    assert sum(section.count("<style>") for section in sections) == 1
    assert all('<bdi dir="ltr">Elo</bdi>' not in section for section in sections)


def test_metric_chapter_keeps_each_subsection_in_its_own_cell() -> None:
    headings = [
        re.findall(r"^### 4\.([1-6]) ", re.sub(r"</?bdi[^>]*>", "", source), re.MULTILINE)
        for source in _markdown_sources()
    ]
    assert [matches for matches in headings if matches] == [[str(i)] for i in range(1, 7)]


def test_poisson_example_keeps_score_and_outcome_probability_scales() -> None:
    matrix, hda, figure = poisson_example()
    assert matrix.shape == (6, 6)
    assert matrix.sum() == pytest.approx(1.0)
    assert hda.sum() == pytest.approx(1.0)
    assert [f"{matrix[h, a]:.2%}" for h, a in ((0, 0), (1, 1), (1, 0))] == [
        "6.72%",
        "11.83%",
        "10.75%",
    ]
    assert [f"{value:.1%}" for value in hda] == ["49.0%", "24.9%", "26.2%"]
    values = figure.data[0].z
    if isinstance(values, dict):
        values = np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"]).reshape(6, 6)
    np.testing.assert_array_equal(values, matrix)


def test_comparison_table_formats_values_without_rounding_its_input() -> None:
    frame = pd.DataFrame({"exact_log_loss": [2.789903], "draw_rate": [0.2375]})
    before = frame.copy()
    rendered = table(
        frame,
        {"exact_log_loss": "הפסד מדויק", "draw_rate": "שיעור תיקו"},
        percent=("draw_rate",),
    )
    assert "2.7899</bdi>" in rendered and "23.8%</bdi>" in rendered
    pd.testing.assert_frame_equal(frame, before)


def test_chapter_three_keeps_tex_commands_and_score_cells() -> None:
    source = next(
        source
        for source in _markdown_sources()
        if re.search(r"^## (?:<bdi dir=\"ltr\">3</bdi>|3) ·", source, re.MULTILINE)
    )
    assert r"\rho=-0.06" in source
    assert r"\tau_{00}" in source
    assert not any(chr(code) in source for code in (8, 12, 13))
    example = dixon_coles_example().set_index("score")
    assert [example.at[score, "C2"].split()[-1] for score in ("0:0", "1:1", "1:0", "0:1")] == [
        "×1.1056",
        "×1.0600",
        "×0.9340",
        "×0.9040",
    ]


def test_score_notebook_has_a_separate_data_chapter() -> None:
    assert sum("\n## 1א · הדאטה\n" in section for section in _markdown_sources()) == 1


def test_c2_profile_excludes_validation_and_checks_saved_rho() -> None:
    games = pd.DataFrame(
        dict(
            season_id=[11, 12, 13],
            lambda_home=[1.0] * 3,
            lambda_away=[1.0] * 3,
            late=[False] * 3,
            home_goals=[0, 0, 3],
            away_goals=[0, 0, 2],
        )
    )
    fold = dict(season_id=13, training_games=2, half_life=None, coefficients=[-0.15])
    bundle = {"models": {"f5": games}, "records": {"f5/C2": [fold]}}
    profile, fig = likelihood_profile(bundle, noise=0.000723)
    assert profile.at[0, "rho_grid"] == pytest.approx(-0.15)
    assert profile.at[0, "gain"] == pytest.approx(np.log(1.15))
    assert (fig.data[0].x[0], fig.data[0].x[-1]) == (-0.15, 0.05)
    assert sum(size > 0 for size in fig.data[0].marker.size) == 1
    assert fig.layout.shapes[-1].y1 - fig.layout.shapes[-1].y0 == pytest.approx(0.000723)
    fold["coefficients"] = [-0.14]
    with pytest.raises(ValueError, match="C2 profile differs"):
        likelihood_profile(bundle)
