import json
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from ligat.viz.m3_notebook import _heatmaps, dixon_coles_example, four_cells, likelihood_profile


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
    marks = (chr(0x200E), chr(0x200F))
    notebook = Path("notebooks/explore/06_scores.ipynb")
    content = json.dumps(json.loads(notebook.read_text(encoding="utf-8")), ensure_ascii=False)
    module = Path("ligat/viz/m3_notebook.py").read_text(encoding="utf-8")
    assert all(mark not in content and mark not in module for mark in marks)
    figure_json = _heatmaps([("תוצאה 1:0", np.full((6, 6), 1 / 36))]).to_json()
    rendered = json.dumps(json.loads(figure_json), ensure_ascii=False)
    assert all(mark not in rendered for mark in marks)


def test_chapter_three_keeps_tex_commands_and_score_cells() -> None:
    notebook = json.loads(Path("notebooks/explore/06_scores.ipynb").read_text(encoding="utf-8"))
    source = next(
        source
        for cell in notebook["cells"]
        if (source := "".join(cell["source"])).startswith("## 3 ·")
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
    content = json.loads(Path("notebooks/explore/06_scores.ipynb").read_text(encoding="utf-8"))
    sections = [
        "".join(cell["source"]) for cell in content["cells"] if cell["cell_type"] == "markdown"
    ]
    assert sum(section.startswith("## 1א · הדאטה") for section in sections) == 1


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
