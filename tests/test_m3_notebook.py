import numpy as np

from ligat.viz.m3_notebook import _heatmaps, four_cells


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
