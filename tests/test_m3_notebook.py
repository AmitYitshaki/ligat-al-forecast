import json
import re
from base64 import b64decode
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from ligat.viz.m3_notebook import (
    _heatmaps,
    _rank_hits,
    dixon_coles_example,
    four_cells,
    likelihood_profile,
    poisson_example,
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
    profile, fig = likelihood_profile(bundle)
    assert profile.at[0, "rho_grid"] == pytest.approx(-0.15)
    assert profile.at[0, "gain"] == pytest.approx(np.log(1.15))
    assert (fig.data[0].x[0], fig.data[0].x[-1]) == (-0.15, 0.05)
    assert sum(size > 0 for size in fig.data[0].marker.size) == 1
    fold["coefficients"] = [-0.14]
    with pytest.raises(ValueError, match="C2 profile differs"):
        likelihood_profile(bundle)
