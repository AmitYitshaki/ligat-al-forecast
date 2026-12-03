"""Display names and ordering for the signed M2 and M3 identifiers."""

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]


@dataclass(frozen=True)
class ModelName:
    name: str
    family: str
    color: str
    meaning: str


BASELINE = "קווי בסיס"
GOALS = "תוחלת שערים"
MATRIX = "מטריצת תוצאות"
FAMILY_ORDER = (BASELINE, "Elo", GOALS, MATRIX)
_BASE = {
    "uniform": ModelName("⅓ לכל תוצאה", BASELINE, "#6b7280", "הסתברות שווה לבית, לתיקו ולחוץ"),
    "b0": ModelName("שכיחות הליגה", BASELINE, "#4b5563", "שיעורי בית, תיקו וחוץ באימון"),
    "elo": ModelName("Elo", BASELINE, "#374151", "דירוג כוח עם המרה להסתברויות"),
    "r0": ModelName("שערים: בית בלבד", GOALS, "#1e3a8a", "תוחלת שערים לפי בית וחוץ"),
    "r1": ModelName("שערים: בית ו-Elo", GOALS, "#1e40af", "תוחלת לפי בית ופער כוח"),
    "form": ModelName("שערים: בית, Elo וכושר", GOALS, "#1d4ed8", "תוחלת עם התקפה והגנה אחרונות"),
    "glm_base": ModelName(
        "רגרסיית שערים (GLM)", GOALS, "#2563eb", "רגרסיית Poisson על פיצ׳רי הבסיס"
    ),
    "maher": ModelName(
        "כוחות קבוצה (Maher)", GOALS, "#3b82f6", "כוחות התקפה והגנה נפרדים לכל קבוצה"
    ),
    "f5": ModelName("עצי שערים (F5)", GOALS, "#60a5fa", "עצי XGBoost על פיצ׳רי המשחק"),
}
_SOURCES = {"f5": "עצים", "glm_base": "רגרסיה", "maher": "כוחות קבוצה", "r1": "בית ו-Elo"}
_SHAPES = {
    "C0": "Poisson עצמאי",
    "C1": "ניפוח תיקו",
    "C2": "Dixon-Coles קבוע",
    **{f"C3-h{h}": f"Dixon-Coles עם דעיכה, מחצית {h} עונות" for h in (1, 2, 4)},
    "C4": "תיקון איזון ושלב",
}
_MATRIX_COLORS = {"f5": "#6d28d9", "glm_base": "#7c3aed", "maher": "#8b5cf6", "r1": "#a78bfa"}
_MATRICES = {
    f"{source}/{shape}": ModelName(
        f"{label} + {description}" + (" ★" if (source, shape) == ("f5", "C4") else ""),
        MATRIX,
        _MATRIX_COLORS[source],
        description,
    )
    for source, label in _SOURCES.items()
    for shape, description in _SHAPES.items()
    if source != "r1" or shape == "C0"
}
MODELS = _BASE | _MATRICES
TEST_IDS = {
    "T8 1/3": "uniform",
    "T9 B0": "b0",
    "T10 Elo E0050": "elo",
    "T14 R0": "r0",
    "T14 R1": "r1",
    "T22 EXP-002": "form",
    "T12 GLM base": "glm_base",
    "T13 Maher": "maher",
    "T11 F5": "f5",
    "T15 F5/C4": "f5/C4",
    "T16 F5/C0": "f5/C0",
    "T23 GLM/C4": "glm_base/C4",
    "T24 Maher/C2": "maher/C2",
}
_SOURCE_ALIASES = {"F5": "f5", "GLM": "glm_base", "Maher": "maher", "R1": "r1"}
_ALIASES = TEST_IDS | _SOURCE_ALIASES | {"R0": "r0", "B0": "b0", "Elo E0050": "elo", "⅓": "uniform"}
_ALIASES.update(
    {
        f"{alias}/{shape}": f"{source}/{shape}"
        for alias, source in _SOURCE_ALIASES.items()
        for shape in _SHAPES
        if f"{source}/{shape}" in _MATRICES
    }
)
_PRESENTED = {model.name for model in MODELS.values()}
_LABEL_TOKENS = re.compile(
    r"(?<![\w/])(?:"
    + "|".join(
        re.escape(key)
        for key in sorted(MODELS.keys() | _ALIASES.keys() | _PRESENTED, key=len, reverse=True)
    )
    + r")(?![\w/])"
)


def model_name(identifier: str) -> ModelName:
    """Resolve a known model, raising KeyError for an unexpected internal id."""
    return MODELS[_ALIASES.get(identifier, identifier)]


def model_text(text: str) -> str:
    """Translate existing figure labels before rendering, never rendered HTML."""
    return _LABEL_TOKENS.sub(
        lambda match: match[0] if match[0] in _PRESENTED else model_name(match[0]).name, text
    )


def display_names() -> dict[str, str]:
    return {key: model_name(key).name for key in MODELS.keys() | _ALIASES.keys()}


def model_figure(figure: Any) -> Any:
    """Apply display labels to Plotly properties without modifying the source figure."""
    result = go.Figure(figure)
    labels = display_names()

    def rename(value: Any) -> Any:
        return model_text(value) if isinstance(value, str) else value

    for trace in result.data:
        original = trace.name
        marker = getattr(trace, "marker", None)
        if original in labels and marker is not None and trace.type in {"bar", "scatter"}:
            color = model_name(original).color
            marker.color = color
            if trace.type == "scatter" and trace.line is not None:
                trace.line.color = color
        trace.name = rename(original)
        for prop in ("x", "y", "text", "hovertext"):
            values = getattr(trace, prop, None)
            if isinstance(values, str):
                setattr(trace, prop, rename(values))
            elif values is not None and any(isinstance(value, str) for value in values):
                setattr(trace, prop, [rename(value) for value in values])
    for annotation in result.layout.annotations:
        annotation.text = rename(annotation.text)
    for menu in result.layout.updatemenus:
        for button in menu.buttons:
            button.label = rename(button.label)
    result.layout.title.text = rename(result.layout.title.text)
    for axis in (*result.select_xaxes(), *result.select_yaxes()):
        axis.title.text = rename(axis.title.text)
        if axis.ticktext is not None:
            axis.ticktext = [rename(value) for value in axis.ticktext]
        if axis.tickvals is not None:
            axis.tickvals = [rename(value) for value in axis.tickvals]
        if axis.categoryarray is not None:
            axis.categoryarray = [rename(value) for value in axis.categoryarray]
    return result


def name_card(identifiers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"name": model.name, "family": model.family, "meaning": model.meaning, "code": key}
            for key in identifiers
            for model in (model_name(key),)
        ]
    )


def sort_results(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Sort a results table stably, placing the two naive baselines last."""
    model_keys = df.model.map(lambda identifier: _ALIASES.get(identifier, identifier))
    descending = metric in {"accuracy", "improvement", "hda_geometric", "goal_geometric"}
    result = (
        df.assign(_baseline=model_keys.isin({"uniform", "b0"}))
        .sort_values(["_baseline", metric], ascending=[True, not descending], kind="stable")
        .drop(columns="_baseline")
        .reset_index(drop=True)
    )
    candidates = result.index[result[metric].notna()]
    result.attrs["highlight_rows"] = (int(candidates[0]),) if len(candidates) else ()
    return result


def order_by_family(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Order a descriptive table by family and append numeric mean and median."""

    def family(identifier: str) -> int:
        model = model_name(identifier)
        return FAMILY_ORDER.index("Elo" if model.name == "Elo" else model.family)

    ordered = df.assign(_family=df.model.map(family)).sort_values("_family", kind="stable")
    ordered = ordered.drop(columns="_family").reset_index(drop=True)
    numeric = ordered.select_dtypes(include="number")
    summary = pd.DataFrame(
        [
            {"model": "ממוצע", **numeric.mean().to_dict()},
            {"model": "חציון", **numeric.median().to_dict()},
        ]
    )
    result = pd.concat([ordered, summary], ignore_index=True)
    best = ordered[value].idxmax() if ordered[value].notna().any() else None
    result.attrs["highlight_rows"] = () if best is None else (int(best),)
    return result
