"""Read-only tables and figures for the score-model walkthrough."""

import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from ligat.evaluate.goals_lambda_bundle import _signed
from ligat.evaluate.m3_a2 import EXP, PAIRS, V2, check_scores, replay, verified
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
from ligat.viz.seasons import season_label

BLUE = "#2563eb"
GREEN = "#059669"
LABELS = {"uniform": "⅓", "elo": "Elo E0050", "b0": "B0"}
MODEL_LABELS = {"f5": "F5", "glm_base": "GLM", "maher": "Maher", "r1": "R1"}
BASELINES = ("uniform", "b0", "elo", "r1/C0", "f5/C0", "f5/C4")
RULE_LABELS = {"passes": "עובר", "fails": "נכשל", "insufficient_evidence": "אין די ראיות"}
SCORE_MAP_PAIRS = (*PAIRS, "r1/C0")
FIXED_FREQUENCY = "שכיחות קבועה"
ALWAYS_HOME = "תמיד בית"
HIT_METRICS = (
    "top_1",
    "top_3",
    "top_5",
    "expected_top_1",
    "mean_rank",
    "direction",
    "expected_direction",
)
HDA_LABELS = ("בית", "תיקו", "חוץ")
METRIC_SUFFIXES = ("_log_loss", "_rps", "_brier")
_DIRECTION_MARKS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e"))


def rtl_output(content: str) -> str:
    """Right-align a notebook output and keep its table columns in RTL order."""
    return (
        '<div dir="rtl" class="notebook-rtl" style="text-align:right">'
        "<style>.notebook-rtl table{margin-left:auto;margin-right:0;direction:rtl}"
        ".notebook-rtl :is(p,li,th,td){text-align:right}</style>"
        f"{content}</div>"
    )


def _rtl_layout_labels(layout: dict[str, Any]) -> None:
    """Keep mixed Hebrew labels in reading order inside Plotly's SVG renderer."""

    def direction(text: str) -> str:
        if re.search(r"[\u0590-\u05ff]", text) and re.search(r"[A-Za-z0-9]", text):
            return f'<span style="unicode-bidi:plaintext">{text}</span>'
        return text

    for item in (
        layout,
        layout.get("legend", {}),
        *(value for key, value in layout.items() if re.fullmatch(r"[xy]axis\d*", key)),
    ):
        title = item.get("title", {})
        if title.get("text"):
            title["text"] = direction(title["text"])
        if "ticktext" in item:
            item["ticktext"] = [direction(text) for text in item["ticktext"]]
    for annotation in layout.get("annotations", []):
        if annotation.get("text"):
            annotation["text"] = direction(annotation["text"])


def rtl_figure(figure: Any) -> Any:
    """Apply the project style and use Plotly layout for direction."""
    styled = project_rtl(figure)
    if styled.layout.title.text:
        styled.update_layout(title={"x": 1, "xref": "paper", "xanchor": "right"})
    payload = json.dumps(json.loads(styled.to_json()), ensure_ascii=False)
    cleaned = json.loads(payload.translate(_DIRECTION_MARKS))
    _rtl_layout_labels(cleaned["layout"])
    return go.Figure(cleaned)


def table(
    frame: pd.DataFrame,
    labels: dict[str, str],
    *,
    percent: tuple[str, ...] = (),
    digits: dict[str, int] | None = None,
    metric_values: bool = True,
) -> str:
    """Format printed values while retaining the original comparison data."""
    precision = {
        col: 4 if metric_values and col.endswith(METRIC_SUFFIXES) else 6
        for col in frame.select_dtypes(include="floating")
    }
    return display_table(
        frame,
        labels,
        percent=percent,
        show_index=False,
        precision=precision | (digits or {}),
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
    models, references, _ = load_inputs(read_only=True)
    records = json.loads((EXP / "fold_parameters.json").read_bytes())
    with threadpool_limits(limits=1):
        grids = {
            pair: replay(models[pair.split("/")[0]], pair, records[pair])
            for pair in SCORE_MAP_PAIRS
        }
    return dict(
        models=models,
        records=records,
        grids=grids,
        elo=references["elo"],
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


def _rank_hits(matrix: Any, outcomes: Any) -> tuple[dict[str, float], Any, Any]:
    flat = matrix.reshape(-1, 36)
    order = np.argsort(-flat, axis=1, kind="stable")
    ranks = np.argmax(order == outcomes[:, None], axis=1) + 1
    sorted_probs = np.take_along_axis(flat, order, axis=1)
    return (
        {
            **{f"top_{k}": float(np.mean(ranks <= k)) for k in (1, 3, 5)},
            **{
                f"expected_top_{k}": float(sorted_probs[:, :k].sum(axis=1).mean())
                for k in (1, 3, 5)
            },
            "mean_rank": float(ranks.mean()),
        },
        ranks,
        order[:, 0],
    )


def _direction_hits(probabilities: Any, observed: Any) -> tuple[dict[str, float], Any]:
    chosen = probabilities.argmax(axis=1)
    return (
        {
            "direction": float(np.mean(chosen == observed)),
            "expected_direction": float(probabilities.max(axis=1).mean()),
        },
        chosen,
    )


def fold25_hits(bundle: dict[str, Any]) -> dict[str, Any]:
    """Replay the last fold's saved parameters on validation and its training population."""
    facts = bundle["models"]["f5"]
    if set(facts.season_id) != set(range(11, 26)) or not facts.index.is_unique:
        raise ValueError("Unexpected population for fold 25")
    goals = np.minimum(facts[GOALS].to_numpy(np.int64), 5)
    observed_scores = 6 * goals[:, 0] + goals[:, 1]
    training = facts.season_id.lt(25).to_numpy()
    scopes = {"validation": ~training, "training": training}
    if (training.sum(), (~training).sum()) != (3481, 240):
        raise ValueError("Unexpected game counts for fold 25")
    frequencies = np.bincount(observed_scores[training], minlength=36) / training.sum()
    if frequencies.argmax() != 7:
        raise ValueError("The training mode differs from 1:1")
    observed_hda = facts.outcome.to_numpy(np.int64)
    ranks_by_model, modes = {}, {}
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in scopes}
    confusion = None
    draw_probability = None
    for pair in SCORE_MAP_PAIRS:
        model, candidate = pair.split("/")
        games = bundle["models"][model]
        if not games.index.equals(facts.index) or not games[["season_id", "late", *GOALS]].equals(
            facts[["season_id", "late", *GOALS]]
        ):
            raise ValueError(f"Unpaired games for {pair}")
        saved = next(row for row in bundle["records"][pair] if row["season_id"] == 25)
        if saved["train_end_season"] != 24 or saved["training_games"] != int(training.sum()):
            raise ValueError(f"Unexpected training window for {pair}")
        home, away = games.lambda_home.to_numpy(float), games.lambda_away.to_numpy(float)
        matrix, _ = score_matrices(
            home,
            away,
            games.late.to_numpy(bool),
            ScoreFit(cast(Candidate, candidate), tuple(saved["coefficients"])),
        )
        hda = match_probabilities(matrix, tail_outcome_fractions(home, away))
        label = pair_label(pair)
        for scope, mask in scopes.items():
            hit, ranks, first = _rank_hits(matrix[mask], observed_scores[mask])
            direction, chosen = _direction_hits(hda[mask], observed_hda[mask])
            results[scope].append(dict(pair=label, games=int(mask.sum()), **hit, **direction))
            if scope == "validation":
                ranks_by_model[label], modes[label] = ranks, first
                if pair == "f5/C4":
                    confusion = np.zeros((3, 3), dtype=int)
                    np.add.at(confusion, (observed_hda[mask], chosen), 1)
                    draw_probability = float(hda[mask, 1].max())

    elo = bundle["elo"]
    eligible = facts.loc[facts.season_id.ge(13)]
    if not elo.index.equals(eligible.index):
        raise ValueError("Elo coverage differs from seasons 13 through 25")
    for scope, mask in scopes.items():
        fixed = np.broadcast_to(frequencies, (int(mask.sum()), 36))
        hit, ranks, first = _rank_hits(fixed, observed_scores[mask])
        results[scope].append(dict(pair=FIXED_FREQUENCY, games=int(mask.sum()), **hit))
        results[scope].append(
            dict(
                pair=ALWAYS_HOME,
                games=int(mask.sum()),
                direction=float(np.mean(observed_hda[mask] == 0)),
            )
        )
        elo_facts = eligible.loc[
            eligible.season_id.eq(25) if scope == "validation" else eligible.season_id.lt(25)
        ]
        if len(elo_facts) != (240 if scope == "validation" else 2931):
            raise ValueError("Unexpected Elo game count")
        direction, _ = _direction_hits(
            elo.loc[elo_facts.index, PROBABILITIES].to_numpy(float), elo_facts.outcome.to_numpy(int)
        )
        results[scope].append(dict(pair="Elo", games=len(elo_facts), **direction))
        if scope == "validation":
            ranks_by_model[FIXED_FREQUENCY], modes[FIXED_FREQUENCY] = ranks, first

    return dict(
        **{scope: pd.DataFrame(rows).set_index("pair") for scope, rows in results.items()},
        ranks=ranks_by_model,
        modes=modes,
        confusion=confusion,
        draw_probability=draw_probability,
        frequency=float(frequencies[7]),
    )


def hit_precision(confusion: Any) -> pd.DataFrame:
    """Precision is undefined for a class that was never predicted."""
    diagonal = confusion.diagonal()
    predicted = confusion.sum(axis=0)
    observed = confusion.sum(axis=1)
    return pd.DataFrame(
        {
            "outcome": HDA_LABELS,
            "precision": np.divide(
                diagonal, predicted, out=np.full(3, np.nan), where=predicted != 0
            ),
            "recall": np.divide(diagonal, observed, out=np.full(3, np.nan), where=observed != 0),
        }
    )


def hit_figures(hits: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """Plot rank hits, modal cells, direction errors and average confidence."""
    bars = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("ולידציה: עונה 25", "אימון: עונות 11–24"),
    )
    for row, scope in enumerate(("validation", "training"), 1):
        scores = hits[scope].dropna(subset=["top_1"])
        for k, color in ((1, BLUE), (3, "#0f766e"), (5, "#ba5b0c")):
            rate = scores[f"top_{k}"]
            bars.add_bar(
                x=scores.index,
                y=rate,
                error_y={"array": np.sqrt(rate * (1 - rate) / scores.games)},
                name=f"top-{k}",
                marker_color=color,
                legendgroup=str(k),
                showlegend=row == 1,
                row=row,
                col=1,
            )
    bars.update_yaxes(tickformat=".0%", range=[0, 0.65])
    bars.update_layout(title="פגיעה בתוצאות המדויקות המובילות", barmode="group", height=570)

    curve = go.Figure()
    k_values = np.arange(1, 11)
    for label, ranks in hits["ranks"].items():
        curve.add_scatter(
            x=k_values,
            y=(ranks[:, None] <= k_values).mean(axis=0),
            name=label,
            mode="lines+markers",
            line={"dash": "dash"} if label == FIXED_FREQUENCY else None,
        )
    curve.update_xaxes(title="מספר התוצאות שנכללות", dtick=1)
    curve.update_yaxes(tickformat=".0%")
    curve.update_layout(title="פגיעה מצטברת לפי דירוג בעונה 25")

    modal = go.Figure()
    modes = hits["modes"]
    counts = np.array([np.bincount(first, minlength=36) for first in modes.values()])
    ticks = ("0", "1", "2", "3", "4", "5+")
    for cell in map(int, np.flatnonzero(counts.sum(axis=0))):
        modal.add_bar(
            x=list(modes), y=counts[:, cell], name=f"{ticks[cell // 6]}:{ticks[cell % 6]}"
        )
    modal.update_yaxes(title="משחקים")
    modal.update_layout(title="התוצאה בעלת ההסתברות הגבוהה ביותר", barmode="stack")

    confusion = go.Figure(
        go.Heatmap(
            z=hits["confusion"],
            x=HDA_LABELS,
            y=HDA_LABELS,
            texttemplate="%{z}",
            colorscale="Blues",
            hovertemplate="בפועל: %{y}<br>חזוי: %{x}<br>משחקים: %{z}<extra></extra>",
        )
    )
    confusion.update_xaxes(title="חזוי")
    confusion.update_yaxes(title="בפועל", autorange="reversed")
    confusion.update_layout(title="מטריצת בלבול בעונה 25: F5/C4")

    confidence = make_subplots(rows=1, cols=2, subplot_titles=("תוצאה ראשונה", "בית/תיקו/חוץ"))
    validation = hits["validation"]
    for column, (expected, actual) in enumerate(
        (("expected_top_1", "top_1"), ("expected_direction", "direction")), 1
    ):
        rows = validation.dropna(subset=[expected])
        lower = max(0, float(rows[[expected, actual]].min().min()) - 0.01)
        upper = float(rows[[expected, actual]].max().max()) + 0.01
        confidence.add_scatter(
            x=[lower, upper],
            y=[lower, upper],
            mode="lines",
            line={"color": "#64748b", "dash": "dot"},
            showlegend=False,
            hoverinfo="skip",
            row=1,
            col=column,
        )
        confidence.add_scatter(
            x=rows[expected],
            y=rows[actual],
            text=rows.index,
            mode="markers",
            marker={"size": 10, "color": BLUE},
            hovertemplate="%{text}<br>צפוי: %{x:.2%}<br>בפועל: %{y:.2%}<extra></extra>",
            showlegend=False,
            row=1,
            col=column,
        )
        confidence.update_xaxes(
            title="צפוי", range=[lower, upper], tickformat=".0%", row=1, col=column
        )
        confidence.update_yaxes(
            title="בפועל", range=[lower, upper], tickformat=".0%", row=1, col=column
        )
    confidence.update_layout(title="שיעור הפגיעה הצפוי מול שיעור הפגיעה שנמדד")
    return (
        rtl_figure(bars),
        rtl_figure(curve),
        rtl_figure(modal),
        rtl_figure(confusion),
        rtl_figure(confidence),
    )


def season_chart(folds: pd.DataFrame) -> Any:
    """Render the two observed season rates on separate, aligned scales."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, subplot_titles=("שערים למשחק", "תיקו בפועל")
    )
    labels = [season_label(season) for season in folds.season_id]
    for row, (field, fmt) in enumerate((("goals_per_game", ".2f"), ("draw_rate", ".1%")), 1):
        fig.add_scatter(
            x=folds.season_id,
            y=folds[field],
            mode="lines+markers",
            marker_color=BLUE,
            customdata=labels,
            hovertemplate=f"%{{customdata}}<br>%{{y:{fmt}}}<extra></extra>",
            showlegend=False,
            row=row,
            col=1,
        )
        fig.update_yaxes(tickformat=fmt, row=row, col=1)
        fig.update_xaxes(tickvals=folds.season_id.tolist(), ticktext=labels, row=row, col=1)
    fig.update_xaxes(tickangle=-45, row=2, col=1)
    return rtl_figure(fig.update_layout(height=490, title="שערים ותיקו בפועל לפי עונה"))


def poisson_example() -> tuple[Any, Any, Any]:
    """Use the existing 5+ tail allocation for the fixed chapter-one example."""
    home, away = np.array([1.6]), np.array([1.1])
    matrix, _ = score_matrices(home, away, np.array([False]), ScoreFit("C0"))
    rates = match_probabilities(matrix, tail_outcome_fractions(home, away))[0]
    return matrix[0], rates, _heatmaps([("Poisson עצמאי", matrix[0])], digits=2)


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
    dev["decision"] = [_decision_label(screen.get(p)) for p in dev.pair]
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
            "decision",
        ]
    ]


def _decision_label(result: dict[str, Any] | None) -> str:
    if result is None:
        return "קו בסיס"
    if not result["passes_rps_gate"]:
        return "נפסל בשומר הסף"
    if result["rule8"] == "passes":
        return "עובר כלל 8"
    entry = result["entry"]
    if abs(entry["mean_improvement"]) <= entry["se"]:
        return "בתוך הרעש"
    return "לא עבר כלל 8"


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
                "decision": "קו בסיס",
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
                        "decision": _decision_label(result),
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
    """Plot signed paired improvements in one panel per rate source."""
    screen = bundle["decision"]["by_metric"]["exact_log_loss"]["screening"]
    sources = ("f5", "glm_base", "maher")
    fig = make_subplots(
        rows=1, cols=3, shared_xaxes=True, subplot_titles=[MODEL_LABELS[m] for m in sources]
    )
    for column, model in enumerate(sources, 1):
        rows = [
            ("C0", 0.0, 0.0, "קו בסיס"),
            *(
                (
                    key.split("/")[1],
                    s["entry"]["mean_improvement"],
                    s["entry"]["se"],
                    _decision_label(s),
                )
                for key, s in screen.items()
                if key.startswith(model + "/")
            ),
        ]
        _forest_points(fig, rows, row=1, col=column)
    for column in (2, 3):
        fig.update_xaxes(matches="x", row=1, col=column)
    return rtl_figure(fig.update_layout(title="שיפור ב-log loss מדויק מול C0 של אותו מקור"))


def _forest_points(
    figure: Any, rows: list[tuple[str, float, float, str]], *, row: int = 1, col: int = 1
) -> None:
    labels, values, errors, decisions = zip(*rows, strict=True)
    failed = [d == "נפסל בשומר הסף" for d in decisions]
    figure.add_scatter(
        x=values,
        y=labels,
        mode="markers",
        marker={
            "color": ["#dc2626" if flag else BLUE for flag in failed],
            "symbol": ["x" if flag else "circle" for flag in failed],
            "size": 9,
        },
        error_x={"type": "data", "array": errors},
        customdata=list(zip(errors, decisions, strict=True)),
        hovertemplate="%{y}<br>%{x:.4f} ± %{customdata[0]:.4f}<br>%{customdata[1]}<extra></extra>",
        showlegend=False,
        row=row,
        col=col,
    )
    figure.add_vline(x=0, line_dash="dot", row=row, col=col)
    figure.update_yaxes(autorange="reversed", row=row, col=col)
    figure.update_xaxes(tickformat=".4f", row=row, col=col)


def rule8_chart(rules: pd.DataFrame) -> Any:
    titles = ("מדויק", "בית/תיקו/חוץ")
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles)
    for column, metric in enumerate(titles, 1):
        rows = rules.loc[rules.metric.eq(metric), ["shape", "improvement", "se", "decision"]]
        _forest_points(fig, list(rows.itertuples(index=False, name=None)), col=column)
    return rtl_figure(fig.update_layout(title="כלל 8 מול Poisson עצמאי על תוחלות F5"))


def elo_chart(evidence: pd.DataFrame) -> Any:
    fig = make_subplots(rows=1, cols=1)
    rows = evidence[["pair", "improvement", "se", "status"]]
    _forest_points(fig, list(rows.itertuples(index=False, name=None)))
    return rtl_figure(fig.update_layout(title="שיפור ב-log loss בית/תיקו/חוץ מול Elo", height=270))


def draw_rate_chart(rates: pd.DataFrame) -> Any:
    fig = go.Figure(
        go.Scatter(
            x=rates.predicted_draw,
            y=rates.pair,
            mode="markers",
            marker_color=BLUE,
            hovertemplate="%{y}<br>%{x:.1%}<extra></extra>",
        )
    )
    fig.add_vline(x=rates.observed_draw.iloc[0], line_dash="dot")
    fig.update_xaxes(tickformat=".1%")
    fig.update_yaxes(autorange="reversed")
    return rtl_figure(fig.update_layout(height=630, title="תיקו חזוי מול השיעור בפועל"))


def stage_chart(rates: pd.DataFrame) -> Any:
    fig = go.Figure()
    for field, name in (("C0", "C0"), ("C4", "C4"), ("actual", "בפועל")):
        fig.add_bar(
            x=rates.late,
            y=rates[field],
            name=name,
            texttemplate="%{y:.1%}",
            hovertemplate="%{x}<br>%{y:.1%}",
        )
    fig.update_yaxes(tickformat=".1%")
    return rtl_figure(fig.update_layout(barmode="group", title="תיקו לפי חלק העונה"))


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


def _heatmaps(
    items: list[tuple[str, Any]], actual: tuple[int, int] | None = None, *, digits: int = 1
) -> Any:
    fig = make_subplots(rows=1, cols=len(items), subplot_titles=[name for name, _ in items])
    limit = max(float(np.max(grid)) for _, grid in items)
    ticks = ["0", "1", "2", "3", "4", "5+"]
    for i, (_, grid) in enumerate(items, 1):
        fig.add_trace(
            go.Heatmap(
                z=grid, x=ticks, y=ticks, coloraxis="coloraxis", texttemplate=f"%{{z:.{digits}%}}"
            ),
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


def score_maps(bundle: dict[str, Any]) -> tuple[Any, pd.DataFrame]:
    """Compare five signed forecasts on identical games with shared color scales."""
    anchor = bundle["grids"]["f5/C4"]
    matches = bundle["models"]["f5"].reindex(anchor.index)
    positions = np.minimum(matches[["home_goals", "away_goals"]].to_numpy(int), 5)
    actual = np.bincount(positions[:, 0] * 6 + positions[:, 1], minlength=36).reshape(6, 6) / len(
        anchor
    )
    maps = []
    for pair in SCORE_MAP_PAIRS:
        grid = bundle["grids"][pair]
        if not grid.index.equals(anchor.index):
            raise ValueError(f"Score maps use different games for {pair}")
        check_scores(grid, matches, pair)
        predicted = grid[GRID_COLUMNS].mean().to_numpy().reshape(6, 6)
        maps.append((pair_label(pair), predicted, predicted - actual))
    limit = max(float(np.max(np.abs(delta))) for _, _, delta in maps)
    peak = max(float(np.max(m)) for m in [actual, *(p for _, p, _ in maps)])
    fig = make_subplots(
        rows=len(maps),
        cols=3,
        subplot_titles=[
            title for label, _, _ in maps for title in (f"חזוי {label}", "בפועל", "חזוי פחות בפועל")
        ],
        vertical_spacing=0.05,
    )
    ticks = ["0", "1", "2", "3", "4", "5+"]
    rows = []
    for row, (label, predicted, delta) in enumerate(maps, 1):
        for col, values in enumerate((predicted, actual, delta), 1):
            fig.add_heatmap(
                z=values,
                x=ticks,
                y=ticks,
                coloraxis="coloraxis2" if col == 3 else "coloraxis",
                texttemplate="%{z:+.1%}" if col == 3 else "%{z:.1%}",
                row=row,
                col=col,
            )
            fig.update_yaxes(autorange="reversed", row=row, col=col)
            if col == 1:
                fig.update_yaxes(title="שערי בית", row=row, col=col)
        for i, h in enumerate(ticks):
            for j, a in enumerate(ticks):
                rows.append(
                    (
                        label,
                        f"{h}:{a}",
                        float(predicted[i, j]),
                        float(actual[i, j]),
                        float(delta[i, j]),
                    )
                )
    fig.update_xaxes(title="שערי חוץ", row=len(maps))
    fig.update_layout(
        height=1550,
        margin={"r": 100},
        coloraxis={
            "colorscale": "Blues",
            "cmin": 0,
            "cmax": peak,
            "colorbar": {"tickformat": ".1%", "title": "שכיחות", "len": 0.42, "y": 0.75},
        },
        coloraxis2={
            "colorscale": "RdBu",
            "cmin": -limit,
            "cmax": limit,
            "cmid": 0,
            "colorbar": {"tickformat": "+.1%", "title": "הפרש", "len": 0.42, "y": 0.25},
        },
    )
    return rtl_figure(fig), pd.DataFrame(
        rows, columns=["pair", "score", "predicted", "actual", "difference"]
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
