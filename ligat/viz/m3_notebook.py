"""Read-only tables and figures for the score-model walkthrough."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]
import plotly.io as pio  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from ligat.evaluate.goals_lambda_bundle import _signed
from ligat.evaluate.m3_a2 import EXP, PAIRS, V2, replay, verified
from ligat.evaluate.m3_experiment import GOALS, GRID_COLUMNS, PROBABILITIES, load_inputs
from ligat.evaluate.m3_metrics import exact_scores, hda_scores
from ligat.evaluate.metrics import EPS
from ligat.evaluate.selection import paired_statistics, rule8
from ligat.models.m3_scores import (
    Candidate,
    ScoreFit,
    match_probabilities,
    score_matrices,
    tail_outcome_fractions,
)
from ligat.viz.presentation import display_table
from ligat.viz.presentation import rtl_figure as project_rtl

BLUE = "#2563eb"
GREEN = "#059669"
LABELS = {"uniform": "⅓", "elo": "Elo E0050", "b0": "B0"}
MODEL_LABELS = {"f5": "F5", "glm_base": "GLM", "maher": "Maher", "r1": "R1"}
BASELINES = ("uniform", "b0", "elo", "r1/C0", "f5/C0", "f5/C4")
RULE_LABELS = {"passes": "עובר", "fails": "נכשל", "insufficient_evidence": "אין די ראיות"}
_DIRECTION_MARKS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e"))


def rtl_output(content: str) -> str:
    """Right-align a notebook output and keep its table columns in RTL order."""
    return (
        '<div dir="rtl" class="notebook-rtl" style="text-align:right">'
        "<style>.notebook-rtl table{margin-left:auto;margin-right:0;direction:rtl}"
        ".notebook-rtl :is(p,li,th,td){text-align:right}</style>"
        f"{content}</div>"
    )


def figure_html(figure: Any) -> str:
    """Create a self-contained output so the direction applies in both viewers."""
    if figure.layout.title.text:
        figure.update_layout(title={"x": 1, "xref": "paper", "xanchor": "right"})
    # Keep numerical axes and Plotly's controls in their original order.
    plot = pio.to_html(figure, full_html=False, include_plotlyjs=True)
    return rtl_output(
        "<style>.notebook-rtl .js-plotly-plot svg text{unicode-bidi:plaintext}</style>"
        f'<div dir="ltr">{plot}</div>'
    )


def rtl_figure(figure: Any) -> Any:
    """Apply the project style and use Plotly layout for direction."""
    styled = project_rtl(figure)
    payload = json.dumps(json.loads(styled.to_json()), ensure_ascii=False)
    return pio.from_json(payload.translate(_DIRECTION_MARKS))


def table(frame: pd.DataFrame, labels: dict[str, str]) -> str:
    """Render a Hebrew table with six decimals for small differences."""
    return display_table(
        frame,
        labels,
        show_index=False,
        precision={col: 6 for col in frame.select_dtypes(include="floating")},
    ).content


def pair_label(key: str) -> str:
    if "/" not in key:
        return LABELS[key]
    model, shape = key.split("/", 1)
    return f"{MODEL_LABELS[model]}/{shape}"


def load() -> dict[str, Any]:
    """Load the verified results and replay selected matrices from saved coefficients."""
    verified(EXP / "manifest.json")
    verified(V2 / "manifest.json")
    models, _, _ = load_inputs()
    records = json.loads((EXP / "fold_parameters.json").read_bytes())
    with threadpool_limits(limits=1):
        grids = {pair: replay(models[pair.split("/")[0]], pair, records[pair]) for pair in PAIRS}
    return dict(
        models=models,
        records=records,
        grids=grids,
        decision=_signed(EXP / "selection.json"),
        scope=pd.read_csv(EXP / "scope_metrics.csv"),
        folds=pd.read_csv(EXP / "fold_metrics.csv"),
    )


def fold_data(bundle: dict[str, Any]) -> pd.DataFrame:
    games = bundle["models"]["f5"]
    scored = games.loc[games.season_id.ge(13)]
    return (
        scored.assign(goals=scored.home_goals + scored.away_goals, draw=scored.outcome.eq(1))
        .groupby("season_id")
        .agg(games=("goals", "size"), goals_per_game=("goals", "mean"), draw_rate=("draw", "mean"))
        .reset_index()
    )


def likelihood_profile(bundle: dict[str, Any]) -> tuple[pd.DataFrame, Any]:
    """Scan the original C2 objective on F5's training rows without refitting or writing."""
    games = bundle["models"]["f5"]
    rho_grid = np.arange(-150, 51, dtype=float) / 1000
    zero_index = int(np.searchsorted(rho_grid, 0))
    fig = go.Figure()
    rows = []
    for fold in bundle["records"]["f5/C2"]:
        season = fold["season_id"]
        train = games.loc[games.season_id.lt(season)]
        if (
            set(train.season_id) != set(range(11, season))
            or len(train) != fold["training_games"]
            or fold["half_life"] is not None
        ):
            raise ValueError(f"C2 profile training scope differs for season {season}")
        home, away = train.lambda_home.to_numpy(float), train.lambda_away.to_numpy(float)
        late = train.late.to_numpy(bool)
        actual_home, actual_away = np.minimum(train[GOALS].to_numpy(np.int64), 5).T
        positions = np.arange(len(train))
        losses = []
        for rho in rho_grid:
            matrix, _ = score_matrices(home, away, late, ScoreFit("C2", (float(rho),)))
            observed = matrix[positions, actual_home, actual_away]
            losses.append(float(-np.log(np.maximum(observed, EPS)).mean()))
        best = int(np.argmin(losses))
        rho, saved = float(rho_grid[best]), float(fold["coefficients"][0])
        if abs(rho - saved) > 0.002:
            raise ValueError(f"C2 profile differs for season {season}: grid {rho}, saved {saved}")
        gain = losses[zero_index] - losses[best]
        rows.append(dict(season=season, rho_grid=rho, rho_saved=saved, gain=gain))
        fig.add_scatter(
            name=str(season),
            x=rho_grid.tolist(),
            y=losses,
            mode="lines+markers",
            marker={"size": [7 if i == best else 0 for i in range(len(losses))]},
        )
    fig.add_vline(x=0, line_dash="dot")
    fig.update_layout(
        title="פרופיל ההפסד של Dixon–Coles על האימון בכל קיפול",
        xaxis_title="ρ",
        yaxis_title="log loss מדויק",
    )
    return pd.DataFrame(rows), rtl_figure(fig)


def score_summary(bundle: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scope = bundle["scope"]
    scores = scope.loc[scope.scope.eq("13–25") & scope.pair.str.contains("/")].copy()
    view = scores.assign(pair=scores.pair.map(pair_label))
    ranked = view.sort_values("exact_log_loss")
    sources = ranked.loc[ranked.pair.str.endswith("/C0"), ["pair", "exact_log_loss"]]
    shapes = ranked.loc[ranked.pair.str.startswith("F5/"), ["pair", "exact_log_loss"]]
    return sources, shapes, view[["pair", "predicted_draw", "observed_draw"]]


def heldout_reference() -> dict[str, float]:
    """Read the same game-paired comparison as the test notebook."""
    from ligat.evaluate.test_runs import OUTPUT
    from ligat.viz.test_snapshot import ELO, paired_losses

    verified(OUTPUT / "manifest.json")
    predictions = pd.read_parquet(OUTPUT / "predictions.parquet")
    if set(predictions.season_id) != {26, 27}:
        raise ValueError("Unexpected held-out season")
    scores = paired_losses(predictions).set_index("model")
    row = scores.loc["T15 F5/C4"]
    return {
        "games": int(row.games),
        "f5": float(row.log_loss),
        "elo": float(scores.at[ELO, "log_loss"]),
        "gain": float(row.improvement),
        "se": float(row.se),
    }


def example_scores(bundle: dict[str, Any], game: int, home: int, away: int) -> pd.DataFrame:
    rows = []
    for pair in PAIRS:
        facts = bundle["models"][pair.split("/")[0]].loc[game]
        grid = bundle["grids"][pair].loc[game]
        cells = grid[GRID_COLUMNS].to_numpy(float).reshape(6, 6)
        mode_h, mode_a = np.unravel_index(cells.argmax(), cells.shape)
        labels = ("0", "1", "2", "3", "4", "5+")
        rows.append(
            dict(
                pair=pair_label(pair),
                home=facts.lambda_home,
                away=facts.lambda_away,
                **grid[PROBABILITIES].to_dict(),
                p_actual=cells[min(home, 5), min(away, 5)],
                mode=f"{labels[mode_h]}:{labels[mode_a]}",
            )
        )
    return pd.DataFrame(rows)


def four_cells(bundle: dict[str, Any]) -> pd.DataFrame:
    """Show how each correction redistributes the same starting rates."""
    home, away, late = np.array([1.6]), np.array([1.1]), np.array([True])
    base, _ = score_matrices(home, away, late, ScoreFit("C0"))
    rows = []
    for pair, records in bundle["records"].items():
        if not pair.startswith("f5/"):
            continue
        name = pair.split("/")[1]
        fit = ScoreFit(cast(Candidate, name.split("-")[0]), tuple(records[-1]["coefficients"]))
        grid, _ = score_matrices(home, away, late, fit)
        row = {"shape": name}
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            row[f"{i}:{j}"] = f"{grid[0, i, j]:.4f} ×{grid[0, i, j] / base[0, i, j]:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(bundle: dict[str, Any]) -> pd.DataFrame:
    """Repeat the metric sensitivity illustration using only fold-local parameters."""
    games = bundle["models"]["f5"]
    records = bundle["records"]
    parts = []
    for dc, draw in zip(records["f5/C2"], records["f5/C1"], strict=True):
        season = dc["season_id"]
        fold = games.loc[games.season_id.eq(season)]
        train = games.loc[games.season_id.lt(season)]
        h, a = fold.lambda_home.to_numpy(float), fold.lambda_away.to_numpy(float)
        late = fold.late.to_numpy(bool)
        goals = fold[["home_goals", "away_goals"]].to_numpy(np.int64)
        outcomes = fold.outcome.to_numpy(np.int64)
        rho = dc["coefficients"][0]
        rate = (train.lambda_home.mean() + train.lambda_away.mean()) / 2
        scenarios = (
            ("C0", h, a, ScoreFit("C0")),
            ("Dixon–Coles", h, a, ScoreFit("C2", (rho,))),
            ("ניפוח תיקו", h, a, ScoreFit("C1", tuple(draw["coefficients"]))),
            ("תיקון כפול", h, a, ScoreFit("C2", (2 * rho,))),
            ("תיקון הפוך", h, a, ScoreFit("C2", (-rho,))),
            ("כיווץ 30%", 0.7 * h + 0.3 * rate, 0.7 * a + 0.3 * rate, ScoreFit("C0")),
            (
                "הסרת יתרון בית ממוצע",
                h - (train.lambda_home.mean() - rate),
                a + (rate - train.lambda_away.mean()),
                ScoreFit("C0"),
            ),
        )
        means = {}
        for name, home, away, fit in scenarios:
            home, away = np.maximum(home, 1e-6), np.maximum(away, 1e-6)
            matrix, _ = score_matrices(home, away, late, fit)
            p = match_probabilities(matrix, tail_outcome_fractions(home, away))
            metrics = {**exact_scores(matrix, goals), **hda_scores(p, outcomes)}
            means[name] = {key: float(value.mean()) for key, value in metrics.items()}
        part = pd.DataFrame.from_dict(means, orient="index")
        parts.append(part.loc["C0"] - part.drop(index="C0"))
    paired = pd.concat(parts).drop(columns=["predicted_draw", "observed_draw"]).groupby(level=0)
    standard_error = paired.std() / np.sqrt(len(parts))
    return (paired.mean() / standard_error).rename_axis("scenario").reset_index()


def dixon_coles_example() -> pd.DataFrame:
    """Compare independent Poisson to the fixed illustrative rho of -0.06."""
    rows = four_cells(
        {
            "records": {
                "f5/C0": [{"coefficients": []}],
                "f5/C2": [{"coefficients": [-0.06]}],
            }
        }
    ).set_index("shape")
    return rows.T.rename_axis("score").reset_index()


def candidates(bundle: dict[str, Any]) -> pd.DataFrame:
    """Read each signed candidate's primary-window scores as separate numeric columns."""
    scope = bundle["scope"]
    dev = scope.loc[scope.scope.eq("13–25") & scope.pair.str.contains("/")].copy()
    base = dev.set_index("pair").exact_log_loss
    screen = bundle["decision"]["by_metric"]["exact_log_loss"]["screening"]
    dev["delta"] = [
        base.at[p.split("/")[0] + "/C0"] - s
        for p, s in zip(dev.pair, dev.exact_log_loss, strict=True)
    ]
    dev["gate"] = [screen.get(p, {}).get("passes_rps_gate", True) for p in dev.pair]
    dev["pair"] = dev.pair.map(pair_label)
    return dev[
        [
            "pair",
            "exact_log_loss",
            "hda_log_loss",
            "hda_rps",
            "goal_difference_rps",
            "energy",
            "exact_brier",
            "delta",
            "gate",
        ]
    ]


def rule8_table(bundle: dict[str, Any]) -> pd.DataFrame:
    """Show paired evidence from all 13 folds and the last five for each F5 correction."""
    rows = []
    for field, title in (("exact_log_loss", "מדויק"), ("hda_log_loss", "בית/תיקו/חוץ")):
        screen = bundle["decision"]["by_metric"][field]["screening"]
        rows.append(
            {
                "shape": "C0",
                "metric": title,
                "improvement": 0.0,
                "se": 0.0,
                "recent": "0/5",
                "rule8": "קו בסיס",
                "gate": True,
            }
        )
        for pair, result in screen.items():
            if pair.startswith("f5/"):
                entry = result["entry"]
                rows.append(
                    {
                        "shape": pair.split("/")[1],
                        "metric": title,
                        "improvement": entry["mean_improvement"],
                        "se": entry["se"],
                        "recent": f"{entry['last5_folds_better']}/5",
                        "rule8": RULE_LABELS[result["rule8"]],
                        "gate": result["passes_rps_gate"],
                    }
                )
    return pd.DataFrame(rows)


def rho_folds(bundle: dict[str, Any]) -> pd.DataFrame:
    """Expose exact saved coefficients, with each parameter in its own column."""
    records = bundle["records"]
    return pd.DataFrame(
        [
            (c2["season_id"], c2["coefficients"][0], *c4["coefficients"])
            for c2, c4 in zip(records["f5/C2"], records["f5/C4"], strict=True)
        ],
        columns=["season", "rho_c2", "rho0", "rho1", "rho2"],
    )


def candidate_chart(bundle: dict[str, Any]) -> Any:
    """Visualize paired exact-score improvements and their SE against each C0."""
    screen = bundle["decision"]["by_metric"]["exact_log_loss"]["screening"]
    fig = go.Figure(
        go.Bar(
            x=[pair_label(key) for key in screen],
            y=[s["entry"]["mean_improvement"] for s in screen.values()],
            error_y={"type": "data", "array": [s["entry"]["se"] for s in screen.values()]},
            marker_color=[BLUE if s["passes_rps_gate"] else "#dc2626" for s in screen.values()],
        )
    )
    fig.add_hline(y=0)
    return rtl_figure(
        fig.update_layout(title="שיפור מזווג מול C0 ושגיאת התקן", yaxis_title="שיפור ב-log loss")
    )


def draw_panels(bundle: dict[str, Any]) -> tuple[pd.DataFrame, Any, Any, Any]:
    """Show fold coefficients, end-of-stage draws, balance thirds, and calibration."""
    f5 = bundle["models"]["f5"]
    rows = f5.reindex(bundle["grids"]["f5/C4"].index)
    forecast = rows[["late", "outcome"]].assign(
        C0=bundle["grids"]["f5/C0"].p_draw,
        C4=bundle["grids"]["f5/C4"].p_draw,
        actual=rows.outcome.eq(1),
        balance=pd.qcut(
            abs(rows.lambda_home - rows.lambda_away), 3, labels=["קרוב", "אמצעי", "רחוק"]
        ),
    )
    by_stage = (
        forecast.groupby("late")
        .agg(
            games=("actual", "size"),
            C0=("C0", "mean"),
            C4=("C4", "mean"),
            actual=("actual", "mean"),
        )
        .reset_index()
    )
    by_stage["late"] = by_stage.late.map({False: "יתר העונה", True: "סוף שלב"})
    fig = go.Figure()
    for key, pair in (("ρ", "f5/C2"), ("C4", "f5/C4")):
        data = bundle["records"][pair]
        for i in range(len(data[0]["coefficients"])):
            fig.add_scatter(
                x=[r["season_id"] for r in data],
                y=[r["coefficients"][i] for r in data],
                name=key if key == "ρ" else f"C4 β{i}",
                mode="lines+markers",
            )
    fig.add_hline(y=0)
    fig.update_layout(title="פרמטרי התיקון בכל קיפול", xaxis_title="עונה")
    thirds = forecast.groupby("balance", observed=True)[["C0", "C4", "actual"]].mean()
    balance = go.Figure([go.Bar(x=thirds.index, y=thirds[col], name=col) for col in thirds])
    balance.update_layout(title="תיקו לפי שלישי האיזון", barmode="group", yaxis_tickformat=".0%")
    cal = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="כיול מושלם", line={"color": "#64748b"}))
    for index, field in enumerate(PROBABILITIES):
        p = bundle["grids"]["f5/C4"][field]
        y = rows.outcome.eq(index)
        bins = (
            pd.DataFrame({"p": p, "actual": y}).groupby(np.minimum((10 * p).astype(int), 9)).mean()
        )
        cal.add_scatter(
            x=bins.p, y=bins.actual, name=("בית", "תיקו", "חוץ")[index], mode="lines+markers"
        )
    cal.update_layout(title="כיול F5/C4", xaxis_title="הסתברות חזויה", yaxis_title="שכיחות בפועל")
    return by_stage, rtl_figure(fig), rtl_figure(balance), rtl_figure(cal)


def _heatmaps(items: list[tuple[str, Any]], actual: tuple[int, int] | None = None) -> Any:
    fig = make_subplots(rows=1, cols=len(items), subplot_titles=[name for name, _ in items])
    limit = max(float(np.max(grid)) for _, grid in items)
    ticks = ["0", "1", "2", "3", "4", "5+"]
    for i, (_, grid) in enumerate(items, 1):
        fig.add_trace(
            go.Heatmap(z=grid, x=ticks, y=ticks, coloraxis="coloraxis", texttemplate="%{z:.1%}"),
            row=1,
            col=i,
        )
        if actual is not None:
            h, a = actual
            fig.add_scatter(
                x=[ticks[a]],
                y=[ticks[h]],
                mode="markers",
                showlegend=False,
                marker={"symbol": "square-open", "size": 28, "color": GREEN},
                row=1,
                col=i,
            )
        fig.update_xaxes(title="שערי חוץ", row=1, col=i)
        fig.update_yaxes(title="שערי בית" if i == 1 else None, autorange="reversed", row=1, col=i)
    return rtl_figure(
        fig.update_layout(
            coloraxis={
                "colorscale": "Blues",
                "cmin": 0,
                "cmax": limit,
                "colorbar": {"tickformat": ".0%"},
            },
            height=500,
        )
    )


def score_maps(bundle: dict[str, Any]) -> Any:
    """Compare the predicted average score grid to the observed validation frequencies."""
    grid = bundle["grids"]["f5/C4"]
    matches = bundle["models"]["f5"].reindex(grid.index)
    positions = np.minimum(matches[["home_goals", "away_goals"]].to_numpy(int), 5)
    actual = np.bincount(positions[:, 0] * 6 + positions[:, 1], minlength=36).reshape(6, 6) / len(
        grid
    )
    return _heatmaps(
        [("חזוי F5/C4", grid[GRID_COLUMNS].mean().to_numpy().reshape(6, 6)), ("בפועל", actual)]
    )


def example(bundle: dict[str, Any]) -> tuple[int, Any, Any]:
    """Apply the preregistered match rule and mark the observed cell on all four grids."""
    ids = {1061, 1005, 2171, 3595}
    path = Path("data/clean/matches.parquet")
    matches = pd.read_parquet(
        path,
        filters=[("season_id", "==", 25)],
        columns=[
            "game_id",
            "date",
            "round",
            "home_team_id",
            "away_team_id",
            "home_goals",
            "away_goals",
        ],
    )
    row = (
        matches.loc[
            matches["round"].ge(13)
            & matches.home_team_id.isin(ids)
            & matches.away_team_id.isin(ids)
        ]
        .sort_values(["date", "game_id"])
        .iloc[0]
    )
    gid = int(row.game_id)
    items = [
        (
            pair_label(pair),
            bundle["grids"][pair].loc[gid, GRID_COLUMNS].to_numpy(float).reshape(6, 6),
        )
        for pair in PAIRS
    ]
    return gid, row, _heatmaps(items, (min(int(row.home_goals), 5), min(int(row.away_goals), 5)))


def baseline_evidence(bundle: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the signed 13–25 scores and apply the original Rule 8 against Elo."""
    scope = bundle["scope"]
    scores = scope.loc[scope.scope.eq("13–25")].set_index("pair")
    scores = (
        scores.loc[list(BASELINES), ["hda_log_loss", "hda_rps"]]
        .rename(index=pair_label)
        .reset_index()
    )
    folds = bundle["folds"]
    elo = folds.loc[folds.config_id.eq("elo")]
    rows = []
    for pair in ("f5/C0", "f5/C4"):
        stats = paired_statistics(folds.loc[folds.config_id.eq(pair)], elo, score="hda_log_loss")
        decision = rule8(stats, version=2)
        rows.append(
            dict(
                pair=pair_label(pair),
                improvement=stats.mean_improvement,
                se=stats.se,
                recent=stats.last5_folds_better,
                status=RULE_LABELS[decision.status],
            )
        )
    return scores, pd.DataFrame(rows)


def baseline_chart(bundle: dict[str, Any]) -> Any:
    """Compare the two outcome losses against the preregistered references by season."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["log loss", "RPS"])
    folds = bundle["folds"]
    for key in BASELINES:
        rows = folds.loc[folds.config_id.eq(key)]
        for i, field in enumerate(("hda_log_loss", "hda_rps"), 1):
            fig.add_scatter(
                x=rows.season_id,
                y=rows[field],
                name=pair_label(key),
                legendgroup=key,
                showlegend=i == 1,
                mode="lines+markers",
                row=1,
                col=i,
            )
    return rtl_figure(fig.update_layout(title="בית, תיקו וחוץ לפי עונה"))
