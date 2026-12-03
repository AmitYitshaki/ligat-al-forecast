"""Read-only interpretation of the signed T-016 test snapshot."""

import json
from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]
from scipy.stats import poisson  # type: ignore[import-untyped]

from ligat.evaluate.form_experiment import load_form_experiment
from ligat.evaluate.goal_diagnostics import poisson_score_matrix
from ligat.evaluate.m3_a2 import EXP, verified
from ligat.evaluate.m3_experiment import GRID_COLUMNS, PROBABILITIES, load_inputs
from ligat.evaluate.metrics import EPS, log_loss
from ligat.evaluate.selection import paired_statistics
from ligat.evaluate.test_runs import (
    COUNTS,
    OUTPUT,
    ROOT,
    b1_envelope,
    digest,
    load_matches,
    read_block,
)
from ligat.models.m2_glm import GLMGoalConfig, glm_design
from ligat.viz.m3_notebook import _heatmaps, rtl_figure, table
from ligat.viz.model_names import model_name, order_by_family, sort_results

ELO = "T10 Elo E0050"
F5 = "T11 F5"
GOAL_MODELS = {"F5": F5, "GLM": "T12 GLM base", "Maher": "T13 Maher"}
OUTCOME_STYLE = (
    ("בית", "#2563EB", "circle"),
    ("תיקו", "#9CA3AF", "diamond"),
    ("חוץ", "#F59E0B", "triangle-up"),
)
LOSS_METRICS = {
    "hda_log_loss": "בית/תיקו/חוץ",
    "poisson_nll": "Poisson NLL",
    "exact_log_loss": "תוצאה מדויקת",
}
M0_FEATURES = (
    "elo_diff",
    "gf_venue_ewma5",
    "opp_ga_venue_ewma5",
    "value_avg_log_ratio",
    "rounds_to_stage_end",
    "promoted_in",
    "nothing_to_play",
)
TERMS = {
    "intercept": "תוחלת הבסיס כאשר יתר המשתנים אפס",
    "elo_pre": "חוזק מוחלט של הקבוצה, ביחידות של 400 נקודות",
    "elo_diff": "פער חוזק מול היריבה, ביחידות של 400 נקודות",
    "is_home": "יתרון לקבוצה הביתית",
    "gf_venue_ewma5": "כיבוש לאחרונה במשחקי בית או חוץ לפי תפקיד הקבוצה",
    "opp_ga_venue_ewma5": "ספיגה לאחרונה של היריבה בתפקיד שלה",
    "value_avg_log_ratio": "יתרון בשווי הסגל היחסי",
    "stage_upper": "פלייאוף עליון לעומת העונה הסדירה",
    "stage_middle": "פלייאוף אמצעי לעומת העונה הסדירה",
    "stage_lower": "פלייאוף תחתון לעומת העונה הסדירה",
    "rounds_to_stage_end": "השפעה של מחזור נוסף עד סוף השלב",
    "promoted_in": "השפעה של קבוצה שעלתה באותה עונה",
    "opp_promoted_in": "השפעה של יריבה שעלתה באותה עונה",
}
TABLE_COLUMNS = {
    "model": "מודל",
    "pair": "מטריצת תוצאות",
    "season_id": "עונה",
    "season": "עונה",
    "scope": "תקופה",
    "date": "תאריך",
    "rows": "שורות",
    "games": "משחקים",
    "test_games": "משחקי מבחן",
    "changed_games": "משחקים שחיזוים השתנה",
    "cutoff": "מועד החיתוך",
    "protected_games": "משחקים מוגנים",
    "same_day_games": "משחקים באותו יום",
    "hda_log_loss": "הפסד בית/תיקו/חוץ",
    "hda_rps": "RPS בית/תיקו/חוץ",
    "hda_brier": "Brier בית/תיקו/חוץ",
    "accuracy": "דיוק הניחוש",
    "ece": "שגיאת כיול",
    "hda_geometric": "ממוצע גאומטרי לבית/תיקו/חוץ",
    "poisson_nll": "הפסד Poisson",
    "elo_contribution_pct": "שיפור מעבר לבית, ביחס ל-Elo",
    "goal_geometric": "ממוצע גאומטרי לשערים",
    "exact_log_loss": "הפסד תוצאה מדויקת",
    "goal_difference_rps": "RPS להפרש שערים",
    "energy": "ציון Energy",
    "exact_brier": "Brier לתוצאה מדויקת",
    "predicted_draw": "תיקו חזוי",
    "observed_draw": "תיקו בפועל",
    "actual": "שערים בפועל",
    "predicted": "שערים חזויים",
    "decile": "עשירון",
    "feature": "פיצ׳ר",
    "median": "חציון",
    "q10": "אחוזון 10",
    "q90": "אחוזון 90",
    "parameter": "פרמטר",
    "value": "ערך",
    "team_id": "מזהה קבוצה",
    "team": "קבוצה",
    "log_alpha": "לוג כוח התקפה",
    "log_beta": "לוג כוח הגנה",
    "log_home_advantage": "לוג יתרון הבית",
    "attack": "מכפיל התקפה",
    "defence": "מחלק הגנה",
    "home_multiplier": "מכפיל בית",
    "lambda_home": "תוחלת שערי בית",
    "lambda_away": "תוחלת שערי חוץ",
    "p_home": "בית",
    "p_draw": "תיקו",
    "p_away": "חוץ",
    "p_actual": "הסתברות לתוצאה שקרתה",
    "p_exact": "הסתברות לתוצאה המדויקת",
    "p_actual_exact": "הסתברות לתוצאה המדויקת",
    "rank": "דירוג התא",
    "group": "קבוצה",
    "loss": "הפסד",
    "coefficient": "מקדם",
    "as_of": "מועד החיתוך",
    "checked": "שורות שנבדקו",
    "protected": "מוגן",
    "same_day": "משחקים באותו יום",
}
PERCENT_COLUMNS = {
    "p_home",
    "p_draw",
    "p_away",
    "p_actual",
    "p_exact",
    "p_actual_exact",
    "accuracy",
    "ece",
    "hda_geometric",
    "goal_geometric",
    "predicted_draw",
    "observed_draw",
    "elo_contribution_pct",
    "val_share",
    "test_share",
}
COUNT_COLUMNS = {"games", "rows", "rank", "decile", "group", "test_games", "team_id", "parameter"}
FEATURE_LABELS = {
    "intercept": "בסיס",
    "elo_pre": "דירוג Elo",
    "elo_diff": "פער Elo",
    "is_home": "יתרון בית",
    "gf_venue_ewma5": "כושר כיבוש",
    "opp_ga_venue_ewma5": "כושר ספיגה של היריבה",
    "value_avg_log_ratio": "יחס שווי הסגל",
    "stage_upper": "פלייאוף עליון",
    "stage_middle": "פלייאוף אמצעי",
    "stage_lower": "פלייאוף תחתון",
    "rounds_to_stage_end": "מחזורים לסוף השלב",
    "promoted_in": "קבוצה עולה",
    "opp_promoted_in": "יריבה עולה",
    "nothing_to_play": "אין לקבוצה על מה לשחק",
    "opp_nothing_to_play": "אין ליריבה על מה לשחק",
}
TEST_SEASONS = {26: "עונה 26 (2024/25)", 27: "עונה 27 (2025/26)"}
QUINTILES = ("יתרון חוץ גדול", "יתרון חוץ קטן", "שקול", "יתרון בית קטן", "יתרון בית גדול")
RATE_MODELS = {
    "T11 F5": "f5",
    "T13 Maher": "maher",
    "T12 GLM base": "glm_base",
    "T14 R1": "r1",
}


def snapshot_table(
    frame: pd.DataFrame,
    labels: dict[str, str] | None = None,
    *,
    title: str | None = None,
    metric: str | None = None,
    family_value: str | None = None,
    folded: bool = False,
    precision: dict[str, int] | None = None,
    missing: dict[str, str] | None = None,
) -> str:
    """Format the read-only notebook tables after computations and assertions."""
    view = frame.copy()
    if metric is not None:
        view = sort_results(view, metric)
    if family_value is not None:
        view = order_by_family(view, family_value)
    if "elo_contribution_pct" in view:
        view["elo_contribution_pct"] = view["elo_contribution_pct"] / 100
    translations = TABLE_COLUMNS | (labels or {})
    headers = {col: translations.get(col, col.replace("_", " ")) for col in view}
    digits = {
        col: 0 if col in COUNT_COLUMNS else 4 for col in view.select_dtypes(include="floating")
    }
    markup = table(
        view,
        headers,
        percent=tuple(PERCENT_COLUMNS & set(view)),
        digits=digits | (precision or {}),
        model_labels=True,
        highlight_rows=view.attrs.get("highlight_rows", ()),
        fixed_precision=True,
        missing=missing,
    )
    if title:
        markup = (
            f'<p dir="rtl" style="text-align:right"><strong>{escape(title)}</strong></p>{markup}'
        )
    if folded:
        markup = f'<details dir="rtl"><summary>הטבלה המלאה</summary>{markup}</details>'
    return markup


def load() -> dict[str, Any]:
    """Verify all B2 files, and read only the seasons allowed for this notebook."""
    manifest = verified(OUTPUT / "manifest.json")
    raw = (ROOT / "manifest.json").read_bytes()
    if manifest["test_seasons"] != [26, 27] or manifest["snapshot_sha256"] != digest(raw):
        raise ValueError("T-016 snapshot mismatch")
    b1 = b1_envelope(raw)
    if b1["seasons"] != list(range(8, 28)):
        raise ValueError("Unexpected B1 season range")
    games = load_matches(read_block("elo", b1))
    m0 = read_block("prematch_v2", b1)
    parquet = {
        key.removesuffix(".parquet"): pd.read_parquet(OUTPUT / key)
        for key in manifest["files"]
        if key.endswith(".parquet")
    }
    metrics = parquet["scope_metrics"]
    test = metrics.loc[metrics.scope.isin(["26", "27", "26–27"])]
    if test.hda_log_loss.lt(0.98).any():
        raise ValueError("T19 stop: H/D/A log loss below 0.98")
    forecasts = parquet["predictions"]
    coverage = forecasts.groupby(["model", "season_id"], observed=True).size().unstack()
    if (
        forecasts.duplicated(["model", "game_id"]).any()
        or coverage.to_dict("index") != dict.fromkeys(coverage.index, COUNTS)
        or len(coverage) != 13
    ):
        raise ValueError("Unexpected prediction coverage")
    chain = json.loads((OUTPUT / "walkthrough.json").read_bytes())
    if chain["game_id"] != manifest["walkthrough_game_id"]:
        raise ValueError("T-016 walkthrough signature mismatch")
    return dict(**parquet, b1=b1, games=games, m0=m0, chain=chain)


def paired_losses(predictions: pd.DataFrame) -> pd.DataFrame:
    """Use within-game loss differences against Elo, with sample standard errors."""
    losses = predictions.pivot(index="game_id", columns="model", values="hda_log_loss")
    if losses.isna().any().any() or len(losses) < 2:
        raise ValueError("Every model must score the same games")
    delta = losses.rsub(losses[ELO], axis=0)
    standard_error = delta.std(ddof=1) / np.sqrt(len(delta))
    mean = delta.mean()
    return (
        pd.DataFrame(
            {
                "games": len(delta),
                "log_loss": losses.mean(),
                "improvement": mean,
                "se": standard_error,
                "z": mean / standard_error.where(standard_error.ne(0)),
            }
        )
        .rename_axis("model")
        .reset_index()
    )


def elo_composition(validation: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Keep validation quartile cutoffs fixed and reweight validation loss by test frequencies."""
    gaps = validation.elo_diff.abs()
    edges = [-np.inf, *gaps.quantile([0.25, 0.5, 0.75]), np.inf]
    if (
        not np.isfinite(validation[["elo_diff", "hda_log_loss"]]).all().all()
        or not np.isfinite(test[["elo_diff", "hda_log_loss"]]).all().all()
    ):
        raise ValueError("Elo composition requires complete match-level gaps and losses")
    parts = []
    for label, data in (("val", validation), ("test", test)):
        bins = pd.cut(data.elo_diff.abs(), edges)
        rows = data.groupby(bins, observed=False).hda_log_loss.agg(["size", "mean"])
        if rows["size"].eq(0).any():
            raise ValueError("Elo composition requires support in every bin")
        parts.append(
            pd.DataFrame(
                {
                    f"{label}_games": rows["size"],
                    f"{label}_share": rows["size"] / len(data),
                    f"{label}_loss": rows["mean"],
                }
            )
        )
    summary = pd.concat(parts, axis=1)
    summary.insert(
        0,
        "bin",
        [
            f"עד {edges[1]:.0f}",
            f"{edges[1]:.0f}–{edges[2]:.0f}",
            f"{edges[2]:.0f}–{edges[3]:.0f}",
            f"מעל {edges[3]:.0f}",
        ],
    )
    return summary.reset_index(drop=True), float(summary.val_loss.dot(summary.test_share))


def elo_comparison(
    bundle: dict[str, Any],
    development: dict[str, pd.DataFrame] | None = None,
    baselines: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Join B1 match gaps to B2 held-out losses and the original signed Elo validation."""
    if development is None or baselines is None:
        development, baselines, _ = load_inputs(read_only=True)
    facts = development["f5"].loc[lambda rows: rows.season_id.ge(13)]
    probabilities = baselines["elo"].loc[facts.index, PROBABILITIES]
    validation = facts[["season_id"]].assign(
        hda_log_loss=log_loss(facts.outcome.to_numpy(np.int64), probabilities.to_numpy(float))
    )
    test = bundle["predictions"].loc[lambda rows: rows.model.eq(ELO)].set_index("game_id")
    m0 = bundle["m0"]
    home_gap = m0.loc[m0.is_home, "elo_diff"].droplevel("team_id")
    validation = validation.join(home_gap, validate="1:1")
    test = test.join(home_gap, validate="1:1")
    table, estimate = elo_composition(validation, test)
    periods = (
        ("13–25", range(13, 26), validation),
        ("21–25", range(21, 26), validation),
        ("26", [26], test),
        ("27", [27], test),
        ("26–27", [26, 27], test),
    )
    rows = []
    for scope, years, data in periods:
        part = data.loc[data.season_id.isin(years)]
        team_gaps = m0.loc[m0.season_id.isin(years), "elo_diff"]
        rows.append(
            dict(
                scope=scope,
                games=len(part),
                loss=part.hda_log_loss.mean(),
                elo_p90=team_gaps.quantile(0.9),
            )
        )
    return pd.DataFrame(rows), table, estimate


def validation_rule8() -> tuple[int, float, float]:
    """Read the same signed fold statistics as the Rule 8 table in notebook 06."""
    verified(EXP / "manifest.json")
    folds = pd.read_csv(EXP / "fold_metrics.csv")
    model = folds.loc[folds.config_id.eq("f5/C4")]
    elo = folds.loc[folds.config_id.eq("elo")]
    stats = paired_statistics(model, elo, score="hda_log_loss")
    if stats.mean_improvement is None or stats.se is None:
        raise ValueError("Missing validation evidence for the selected model")
    return len(model), stats.mean_improvement, stats.se


def paired_forest(frame: pd.DataFrame) -> Any:
    ordered = frame.loc[frame.model.ne(ELO)].sort_values(
        "improvement", ascending=False, kind="stable"
    )
    fig = go.Figure(
        go.Scatter(
            x=ordered.improvement,
            y=ordered.model,
            mode="markers",
            error_x={"array": ordered.se, "visible": True},
            marker={"color": [model_name(key).color for key in ordered.model], "size": 8},
            hovertemplate="%{y}<br>שיפור %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="שיפור מזווג מול Elo", xaxis_title="שיפור ב־log loss", height=560)
    return rtl_figure(fig)


def elo_quartile_chart(bins: pd.DataFrame) -> Any:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for period, label, color in (("val", "ולידציה", "#2563eb"), ("test", "מבחן", "#7c3aed")):
        fig.add_bar(x=bins.bin, y=bins[f"{period}_share"], name=f"{label}: חלק", marker_color=color)
        fig.add_scatter(
            x=bins.bin,
            y=bins[f"{period}_loss"],
            name=f"{label}: הפסד Elo",
            mode="markers",
            marker={"color": color, "size": 12, "symbol": "diamond"},
            secondary_y=True,
            hovertemplate="%{y:.4f}",
        )
    fig.update_yaxes(title_text="חלק המשחקים", tickformat=".0%", secondary_y=False)
    fig.update_yaxes(title_text="הפסד Elo", secondary_y=True)
    fig.update_layout(
        title="הרכב פערי הכוח והפסד Elo לפי רבעון",
        xaxis_title="פער Elo מוחלט בנקודות",
        barmode="group",
    )
    return rtl_figure(fig)


def season_loss_chart(losses: pd.DataFrame) -> Any:
    fig = go.Figure()
    for model, row in losses.iterrows():
        fig.add_scatter(
            x=list(TEST_SEASONS.values()),
            y=[row["26"], row["27"]],
            name=model,
            mode="lines+markers",
            hovertemplate="%{y:.4f}",
        )
    fig.update_layout(title="השינוי בהפסד בית/תיקו/חוץ בין עונות המבחן", yaxis_title="log loss")
    return rtl_figure(fig)


def train_val_test_loss(table: pd.DataFrame) -> Any:
    """Group split-specific scores in separate panels so different losses keep their scales."""
    fig = make_subplots(
        rows=3, cols=1, subplot_titles=list(LOSS_METRICS.values()), vertical_spacing=0.13
    )
    splits = (
        ("train_26", "אימון לקיפול 26", "#6B7280"),
        ("train_27", "אימון לקיפול 27", "#9CA3AF"),
        ("validation", "ולידציה", "#2563EB"),
        ("validation_recent", "ולידציה 21–25", "#0891B2"),
        ("test_26", "מבחן 26", "#9333EA"),
        ("test_27", "מבחן 27", "#F59E0B"),
    )
    for panel, key in enumerate(LOSS_METRICS, 1):
        rows = sort_results(table.loc[table.metric.eq(key)], "pooled")
        for column, label, color in splits:
            plotted = rows.loc[rows[column].notna()]
            fig.add_bar(
                x=plotted.model,
                y=plotted[column],
                name=label,
                marker_color=color,
                legendgroup=column,
                showlegend=panel == 1,
                row=panel,
                col=1,
            )
        fig.update_yaxes(title_text="ממוצע הפסד", row=panel, col=1)
    fig.update_layout(title="הפסד לפי שלב ההערכה", barmode="group", height=980)
    return rtl_figure(fig)


def feature_overlap(m0: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Describe development predictors on the fitted GLM scale, without targets."""
    rows = m0.loc[m0.season_id.between(9, 25)]
    design = glm_design(rows, GLMGoalConfig("base", 9)).drop(columns="intercept")
    flags = ["nothing_to_play", "opp_nothing_to_play"]
    design = design.join(rows[flags].astype(float))
    vifs = {}
    for column in design:
        values = design[column].to_numpy(float)
        predictors = design.drop(columns=column).assign(intercept=1).to_numpy(float)
        beta = np.linalg.lstsq(predictors, values, rcond=None)[0]
        residual = values - predictors @ beta
        tss = np.square(values - values.mean()).sum()
        rss = np.square(residual).sum()
        vifs[column] = tss / rss if rss > np.finfo(float).eps * tss else np.inf
    return design.corr(), pd.Series(vifs, name="vif").sort_values(ascending=False, kind="stable")


def overlap_heatmap(correlations: pd.DataFrame) -> Any:
    labels = correlations.columns.map(FEATURE_LABELS)
    fig = go.Figure(
        go.Heatmap(
            z=correlations.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            texttemplate="%{z:.2f}",
            colorbar={"title": "מתאם פירסון"},
        )
    )
    fig.update_layout(title="מתאמי הפיצ׳רים בסולם האימון", height=720)
    fig.update_yaxes(autorange="reversed")
    return rtl_figure(fig)


def vif_chart(vifs: pd.Series) -> Any:
    fig = go.Figure(
        go.Bar(
            x=vifs,
            y=vifs.index.map(FEATURE_LABELS),
            orientation="h",
            marker_color="#2563eb",
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        )
    )
    for cutoff in (5, 10):
        fig.add_vline(x=cutoff, line_dash="dash", line_color="#6b7280")
    fig.update_layout(title="עד כמה הפיצ׳רים חופפים", xaxis_title="VIF", height=510)
    fig.update_yaxes(autorange="reversed")
    return rtl_figure(fig)


def coefficient_chart(frame: pd.DataFrame) -> Any:
    fig = go.Figure()
    for season, rows in frame.groupby("season_id", sort=True):
        fig.add_bar(
            x=rows.exp,
            y=rows.term.map(FEATURE_LABELS),
            name=TEST_SEASONS[season],
            orientation="h",
            hovertemplate="%{y}: ×%{x:.3f}<extra></extra>",
        )
    fig.add_vline(x=1, line_dash="dash", line_color="#6b7280")
    label = model_name("T12 GLM base").name
    fig.update_layout(
        title=f"{label}: מכפילים על תוחלת השערים",
        barmode="group",
        xaxis_title="מכפיל על קצב השערים",
        height=620,
    )
    fig.update_yaxes(autorange="reversed")
    return rtl_figure(fig)


def example_hda_chart(frame: pd.DataFrame) -> Any:
    ordered = order_by_family(frame, "p_home").iloc[: len(frame)]
    names = ordered.model.map(lambda identifier: model_name(identifier).name)
    fig = go.Figure()
    for column, (label, color, _) in zip(
        ("p_home", "p_draw", "p_away"), OUTCOME_STYLE, strict=True
    ):
        fig.add_bar(
            x=ordered[column],
            y=names,
            orientation="h",
            name=label,
            marker_color=color,
            hovertemplate="%{y}<br>%{x:.1%}",
        )
    fig.update_layout(title="בית, תיקו וחוץ במשחק הדוגמה", barmode="stack", height=600)
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return rtl_figure(fig)


def loss_change_chart(table: pd.DataFrame) -> Any:
    fig = make_subplots(
        rows=3, cols=1, subplot_titles=list(LOSS_METRICS.values()), vertical_spacing=0.09
    )
    for panel, metric in enumerate(LOSS_METRICS, 1):
        rows = sort_results(table.loc[table.metric.eq(metric)], "pooled")
        for season, color in ((26, "#2563eb"), (27, "#9333ea")):
            delta = rows[f"test_{season}"] - rows.validation
            fig.add_scatter(
                x=delta,
                y=rows.model,
                name=TEST_SEASONS[season],
                mode="markers",
                marker_color=color,
                legendgroup=str(season),
                showlegend=panel == 1,
                hovertemplate="%{y}<br>שינוי %{x:+.4f}<extra></extra>",
                row=panel,
                col=1,
            )
        fig.add_vline(x=0, line_dash="dash", line_color="#6b7280", row=panel, col=1)
        fig.update_yaxes(autorange="reversed", row=panel, col=1)
    fig.update_layout(title="שינוי ההפסד מוולידציה למבחן", height=1120)
    fig.update_xaxes(title_text="הפסד מבחן פחות הפסד ולידציה", row=3, col=1)
    return rtl_figure(fig)


def example_outcomes(bundle: dict[str, Any]) -> pd.DataFrame:
    """Score the observed example under each B2 forecast, using its native score support."""
    chain = bundle["chain"]
    game = chain["game_id"]
    home, away = (int(chain["result"][field]) for field in ("home_goals", "away_goals"))
    rows = bundle["predictions"].loc[lambda records: records.game_id.eq(game)]
    ruler_support = load_form_experiment().max_goals
    records = []
    for row in rows.to_dict(orient="records"):
        model = row["model"]
        probabilities = np.array([row[col] for col in GRID_COLUMNS], dtype=float)
        if np.isfinite(probabilities).all():
            grid = probabilities.reshape(6, 6)
        elif not np.isfinite([row["lambda_home"], row["lambda_away"]]).all():
            grid = None
        elif model == "T22 EXP-002":
            goals = np.arange(ruler_support + 1)
            grid = np.outer(
                poisson.pmf(goals, row["lambda_home"]), poisson.pmf(goals, row["lambda_away"])
            )
            grid /= grid.sum()
        else:
            grid = poisson_score_matrix([row["lambda_home"]], [row["lambda_away"]])[0]
        result = dict(model=model, p_home=row["p_home"], hda_log_loss=row["hda_log_loss"])
        if grid is not None:
            p = float(grid[home, away])
            exact = -np.log(max(p, EPS))
            saved_loss = row["exact_log_loss"]
            if np.isfinite(saved_loss) and not np.isclose(saved_loss, exact, rtol=0, atol=1e-14):
                raise ValueError(f"Example score differs from signed B2 for {model}")
            result.update(p_exact=p, rank=1 + np.count_nonzero(grid > p), exact_log_loss=exact)
        records.append(result)
    return pd.DataFrame(records)


def heldout_lambda_matches(bundle: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Adapt B2 to the same paired-match contract consumed by both lambda figures."""
    games = bundle["games"][["home_goals", "away_goals"]]
    forecasts = bundle["predictions"]
    return {
        model: forecasts.loc[forecasts.model.eq(label)]
        .set_index("game_id")
        .join(games, validate="1:1")
        for model, label in GOAL_MODELS.items()
    }


def lambda_path_summary(models: Mapping[str, pd.DataFrame], *, groups: int = 5) -> pd.DataFrame:
    """Use balanced groups of the signed home-minus-away rate for each model."""
    if groups < 2:
        raise ValueError("Lambda paths require at least two groups")
    parts = []
    columns = ["lambda_home", "lambda_away", "home_goals", "away_goals"]
    for model, data in models.items():
        if (
            len(data) < 2 * groups
            or not data.index.is_unique
            or not np.isfinite(data[columns]).all().all()
        ):
            raise ValueError(f"Cannot group incomplete game pairs for {model}")
        ordered = data.sort_index().assign(gap=data.lambda_home - data.lambda_away)
        ordered = ordered.sort_values("gap", kind="stable")
        for group, indexes in enumerate(np.array_split(np.arange(len(ordered)), groups), 1):
            rows = ordered.iloc[indexes]
            means = rows[columns].mean()
            errors = rows[["home_goals", "away_goals"]].sem()
            parts.append(
                dict(
                    model=model,
                    group=group,
                    games=len(rows),
                    **means.to_dict(),
                    se_home=errors.home_goals,
                    se_away=errors.away_goals,
                    delta_home=means.home_goals - means.lambda_home,
                    delta_away=means.away_goals - means.lambda_away,
                )
            )
    return pd.DataFrame(parts)


def lambda_path_figures(
    models: Mapping[str, pd.DataFrame],
    summary: pd.DataFrame,
    *,
    quintiles: tuple[str, ...] = (),
) -> tuple[Any, Any]:
    """Build paired rate scatterplots and mean paths on the same scale for both notebooks."""
    names = list(models)
    scatter = make_subplots(rows=1, cols=len(names), subplot_titles=names)
    paths = make_subplots(rows=1, cols=len(names), subplot_titles=names)
    upper = max(
        max(float(data[["lambda_home", "lambda_away"]].max().max()) for data in models.values()),
        float((summary.home_goals + summary.se_home).max()),
        float((summary.away_goals + summary.se_away).max()),
    )
    limit = float(np.ceil(upper * 2) / 2)
    for panel, (name, data) in enumerate(models.items(), 1):
        for outcome, (label, color, symbol) in enumerate(OUTCOME_STYLE):
            rows = data.loc[data.outcome.eq(outcome)]
            scatter.add_scatter(
                x=rows.lambda_home,
                y=rows.lambda_away,
                name=label,
                mode="markers",
                legendgroup=label,
                showlegend=panel == 1,
                marker={"color": color, "symbol": symbol, "size": 5, "opacity": 0.55},
                customdata=rows.index,
                hovertemplate="משחק %{customdata}<br>בית %{x:.2f}<br>חוץ %{y:.2f}",
                row=1,
                col=panel,
            )
        rows = summary.loc[summary.model.eq(name)].sort_values("group")
        group_label = "חמישון" if quintiles else "קבוצה"
        hover = (
            f"{group_label} %{{customdata[0]}}, %{{customdata[1]}} משחקים"
            "<br>בית %{x:.2f}<br>חוץ %{y:.2f}"
        )
        display_groups = rows.group.map(dict(enumerate(quintiles, 1))) if quintiles else rows.group
        display_data = rows.assign(group=display_groups)[["group", "games"]]
        for home, away, label, color in (
            ("lambda_home", "lambda_away", "חזוי", "#2563EB"),
            ("home_goals", "away_goals", "בפועל", "#9333EA"),
        ):
            errors = (
                {}
                if label == "חזוי"
                else {"error_x": {"array": rows.se_home}, "error_y": {"array": rows.se_away}}
            )
            paths.add_scatter(
                x=rows[home],
                y=rows[away],
                name=label,
                mode="lines+markers+text",
                text=display_groups,
                textposition="top center",
                marker={"color": color},
                legendgroup=label,
                showlegend=panel == 1,
                customdata=display_data,
                hovertemplate=hover,
                row=1,
                col=panel,
                **errors,
            )
        for fig in (scatter, paths):
            fig.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=limit,
                y1=limit,
                row=1,
                col=panel,
                line={"color": "#6B7280", "dash": "dash"},
            )
            fig.update_xaxes(range=[0, limit], title_text="שערי בית", row=1, col=panel)
            fig.update_yaxes(
                range=[0, limit],
                title_text="שערי חוץ" if panel == 1 else None,
                scaleanchor="x" if panel == 1 else f"x{panel}",
                row=1,
                col=panel,
            )
    scatter.update_layout(title="תוחלות שערים לפי התוצאה בפועל", height=470)
    paths.update_layout(title="תוחלות ושערים בפועל לפי פער החיזוי, עם ±1 SE", height=470)
    return rtl_figure(scatter), rtl_figure(paths)


def coefficients(bundle: dict[str, Any]) -> pd.DataFrame:
    """Explain increments on the fitted design scale for both GLM fits."""
    data = bundle["glm_coefficients"].copy()
    data["meaning"] = data.term.map(TERMS)
    if data.meaning.isna().any():
        raise ValueError("Missing explanation for GLM term")
    return data


def glm_example(bundle: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct the signed two rates as exp of the full design dot product."""
    game = bundle["chain"]["game_id"]
    input_rows = bundle["m0"].loc[[game]].sort_values("is_home", ascending=False)
    beta = bundle["glm_coefficients"].query("season_id == 27").set_index("term").coefficient
    design = glm_design(input_rows, GLMGoalConfig("base", 9))
    contributions = design.mul(beta, axis="columns")
    log_rates = contributions.sum(axis=1)
    rates = np.exp(log_rates)
    signed = bundle["predictions"].query("game_id == @game and model == 'T12 GLM base'")
    np.testing.assert_allclose(
        rates.to_numpy(),
        signed[["lambda_home", "lambda_away"]].to_numpy().ravel(),
        rtol=0,
        atol=1e-12,
    )
    terms = pd.DataFrame(
        {
            "term": design.columns,
            "beta": beta.reindex(design.columns).to_numpy(),
            "home_value": design.iloc[0].to_numpy(),
            "home_product": contributions.iloc[0].to_numpy(),
            "away_value": design.iloc[1].to_numpy(),
            "away_product": contributions.iloc[1].to_numpy(),
        }
    )
    return terms, pd.DataFrame(
        {"side": ["בית", "חוץ"], "log_lambda": log_rates.to_numpy(), "lambda": rates.to_numpy()}
    )


def shap_charts(bundle: dict[str, Any]) -> tuple[Any, Any]:
    """Display overall absolute effects and signed home/away terms for the example."""
    shap = bundle["f5_shap"].set_index(["game_id", "team_id", "season_id"])
    terms = shap.drop(columns="bias")
    importance = terms.abs().mean().sort_values()
    first = go.Figure(go.Bar(x=importance, y=importance.index.map(FEATURE_LABELS), orientation="h"))
    first.update_layout(
        title=f"{F5}: השפעה ממוצעת של כל פיצ׳ר, 476 משחקי המבחן",
        xaxis_title="תרומה מוחלטת ממוצעת ללוג תוחלת השערים",
        yaxis_title="פיצ׳ר",
        height=480,
    )
    gid = bundle["chain"]["game_id"]
    game = terms.loc[(gid, slice(None), 27), :]
    fact = bundle["chain"]["result"]
    second = go.Figure()
    for team, label in (
        (fact["home_team_id"], "הפועל באר שבע"),
        (fact["away_team_id"], "מכבי תל אביב"),
    ):
        values = game.xs(team, level="team_id").iloc[0]
        second.add_bar(x=values, y=values.index.map(FEATURE_LABELS), name=label, orientation="h")
    second.add_vline(x=0)
    second.update_layout(
        title=f"{F5}: איך כל פיצ'ר הזיז את קצב השערים במשחק הדוגמה",
        xaxis_title="תרומה ללוג תוחלת השערים",
        yaxis_title="פיצ׳ר",
        barmode="group",
        height=560,
    )
    return rtl_figure(first), rtl_figure(second)


def maher_example(bundle: dict[str, Any]) -> pd.DataFrame:
    rows = pd.DataFrame(bundle["chain"]["maher_strengths"])
    return rows.assign(
        attack=np.exp(rows.log_alpha),
        defence=np.exp(rows.log_beta),
        home_multiplier=np.exp(rows.log_home_advantage),
    )


def example_matrices(bundle: dict[str, Any]) -> Any:
    chain = bundle["chain"]
    result = chain["result"]
    figure = _heatmaps(
        [(name, np.asarray(grid)) for name, grid in chain["score_matrices"].items()],
        (min(result["home_goals"], 5), min(result["away_goals"], 5)),
    )
    figure.update_layout(title="ארבע תחזיות לתוצאה המדויקת במשחק הדוגמה")
    return rtl_figure(figure)


def goals_by_season(bundle: dict[str, Any]) -> pd.DataFrame:
    games = bundle["games"]
    frame = games.assign(goals=(games.home_goals + games.away_goals).astype(float))
    actual = frame.groupby("season_id").goals.agg(["size", "mean"]).reset_index()
    f5 = bundle["predictions"].query("model == @F5")
    expected = f5.assign(total=f5.lambda_home + f5.lambda_away).groupby("season_id").total.mean()
    return actual.rename(columns={"size": "games", "mean": "actual"}).assign(
        predicted=actual.season_id.map(expected)
    )


def goal_forecasts_by_season(
    bundle: dict[str, Any], development: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Align the five models' out-of-fold and test rates on the observed seasons."""
    source = Path("data/derived/exp002/predictions.parquet")
    envelope = Path("reports/experiments/EXP-002/full/metadata.json")
    checksums = json.loads(envelope.read_bytes())["files"]
    if digest(source.read_bytes()) != checksums[source.name]["sha256"]:
        raise ValueError("EXP-002 validation predictions digest mismatch")
    columns = ["season_id", "lambda_home", "lambda_away"]
    references = {model: development[key][columns] for model, key in RATE_MODELS.items()}
    references["T22 EXP-002"] = pd.read_parquet(
        source,
        columns=columns,
        filters=[("config_id", "==", "P_ewma5_venue_elo"), ("season_id", "<=", 25)],
    )
    outcomes = goals_by_season(bundle).drop(columns="predicted").set_index("season_id")
    forecasts = bundle["predictions"]
    for model, prediction in references.items():
        test = forecasts.loc[forecasts.model.eq(model), columns]
        combined = pd.concat([prediction, test], ignore_index=True)
        totals = combined.lambda_home + combined.lambda_away
        outcomes[model] = totals.groupby(combined.season_id).mean()
    return outcomes.reset_index()


def goal_rate_chart(frame: pd.DataFrame) -> Any:
    fig = go.Figure(go.Bar(x=frame.season_id, y=frame.actual, name="בפועל", marker_color="#cbd5e1"))
    fig.add_vrect(x0=25.5, x1=27.5, fillcolor="#fef3c7", opacity=0.65, layer="below", line_width=0)
    for model in [*RATE_MODELS, "T22 EXP-002"]:
        covered = frame.loc[frame[model].notna()]
        fig.add_scatter(
            x=covered.season_id,
            y=covered[model],
            name=model,
            mode="lines+markers",
            hovertemplate="עונה %{x}: %{y:.2f}<extra></extra>",
        )
    fig.update_layout(title="שיא שערים: קצב הליגה בפועל ומחוץ לקיפול", yaxis_title="שערים למשחק")
    return rtl_figure(fig)


def calibration_chart(calibration: pd.DataFrame) -> Any:
    fig = go.Figure()
    limit = calibration[["predicted", "observed"]].max().max()
    fig.add_scatter(
        x=[0, limit],
        y=[0, limit],
        name="כיול מושלם",
        mode="lines",
        line={"color": "#6b7280", "dash": "dot"},
    )
    for (model, scope), rows in calibration.groupby(["model", "scope"], sort=False):
        label = "ולידציה 13–25" if scope == "13–25" else "מבחן"
        style = "dash" if scope == "13–25" else "solid"
        name = model_name(model)
        fig.add_scatter(
            x=rows.predicted,
            y=rows.observed,
            name=f"{name.name}: {label}",
            mode="lines+markers",
            line={"color": name.color, "dash": style},
            visible=True if model == F5 else "legendonly",
            customdata=rows.decile,
            hovertemplate="עשירון %{customdata}<br>חזוי %{x:.2f}<br>בפועל %{y:.2f}",
        )
    fig.update_layout(
        title="כיול השערים: ולידציה ומבחן",
        xaxis_title="שערים חזויים לקבוצה",
        yaxis_title="שערים בפועל לקבוצה",
    )
    fig.update_xaxes(range=[0, limit * 1.04])
    fig.update_yaxes(range=[0, limit * 1.04], scaleanchor="x", scaleratio=1)
    return rtl_figure(fig)


def feature_ranges(frame: pd.DataFrame) -> Any:
    features = tuple(
        feature
        for feature in M0_FEATURES
        if feature not in {"rounds_to_stage_end", "promoted_in", "nothing_to_play"}
    )
    fig = make_subplots(
        rows=len(features), cols=1, subplot_titles=[FEATURE_LABELS[f] for f in features]
    )
    styles = (
        ("13–25", "ולידציה 13–25", "#64748b"),
        ("26", TEST_SEASONS[26], "#2563eb"),
        ("27", TEST_SEASONS[27], "#7c3aed"),
    )
    for panel, feature in enumerate(features, 1):
        for scope, label, color in styles:
            row = frame.loc[frame.feature.eq(feature) & frame.scope.eq(scope)].iloc[0]
            fig.add_scatter(
                x=[row["median"]],
                y=[label],
                mode="markers",
                name=label,
                marker={"color": color, "size": 7},
                showlegend=panel == 1,
                legendgroup=scope,
                error_x={
                    "array": [row.q90 - row["median"]],
                    "arrayminus": [row["median"] - row.q10],
                    "symmetric": False,
                },
                row=panel,
                col=1,
            )
    fig.update_layout(title="סחיפת פיצ׳רים בין הוולידציה למבחן", height=780)
    return rtl_figure(fig)


def drift_charts(bundle: dict[str, Any]) -> tuple[Any, Any]:
    goals = goals_by_season(bundle)
    fig = go.Figure(
        go.Bar(
            x=goals.season_id,
            y=goals.actual,
            name="בפועל",
            customdata=goals.games,
            hovertemplate="עונה %{x}<br>%{y:.2f} שערים<br>%{customdata} משחקים",
        )
    )
    test = goals.loc[goals.season_id.ge(26)]
    fig.add_scatter(x=test.season_id, y=test.predicted, mode="markers+lines", name="תחזית F5")
    fig.update_layout(title=f"{F5}: שיא שערים חדש בשתי עונות המבחן", yaxis_title="שערים למשחק")
    deciles = bundle["lambda_calibration"].query('scope == "26–27"')
    upper = float(deciles[["predicted", "observed"]].to_numpy().max())
    calibration = go.Figure(
        go.Scatter(x=[0, upper], y=[0, upper], name="כיול מושלם", line={"dash": "dash"})
    )
    for name, part in deciles.groupby("model", sort=False):
        calibration.add_scatter(
            x=part.predicted,
            y=part.observed,
            name=name,
            customdata=part[["decile", "rows"]],
            mode="lines+markers",
            hovertemplate=(
                "חזוי %{x:.2f}<br>בפועל %{y:.2f}<br>"
                "עשירון %{customdata[0]}<br>%{customdata[1]} שורות"
            ),
        )
    calibration.update_layout(
        title="כיסוי קצב השערים בעשירוני התחזית",
        xaxis_title="λ חזוי לקבוצה",
        yaxis_title="שערים בפועל לקבוצה",
    )
    return rtl_figure(fig), rtl_figure(calibration)


def feature_drift(bundle: dict[str, Any]) -> pd.DataFrame:
    data = bundle["m0"]
    rows: list[dict[str, object]] = []
    for scope, years in (("13–25", range(13, 26)), ("26", [26]), ("27", [27])):
        period = data.loc[data.season_id.isin(years), list(M0_FEATURES)].astype(float)
        rows.extend(
            dict(
                scope=scope,
                feature=feature,
                rows=len(period),
                median=values.median(),
                q10=values.quantile(0.1),
                q90=values.quantile(0.9),
            )
            for feature, values in period.items()
        )
    return pd.DataFrame(rows)
