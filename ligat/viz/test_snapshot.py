"""Read-only interpretation of the signed T-016 test snapshot."""

import json
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]

from ligat.evaluate.m3_a2 import verified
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
from ligat.viz.m3_notebook import _heatmaps, rtl_figure

ELO = "T10 Elo E0050"
F5 = "T11 F5"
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
    first = go.Figure(go.Bar(x=importance, y=importance.index, orientation="h"))
    first.update_layout(title="השפעה ממוצעת על log λ בכל משחקי המבחן", height=480)
    gid = bundle["chain"]["game_id"]
    game = terms.loc[(gid, slice(None), 27), :]
    fact = bundle["chain"]["result"]
    second = go.Figure()
    for team, label in (
        (fact["home_team_id"], "הפועל באר שבע"),
        (fact["away_team_id"], "מכבי תל אביב"),
    ):
        values = game.xs(team, level="team_id").iloc[0]
        second.add_bar(x=values, y=values.index, name=label, orientation="h")
    second.add_vline(x=0)
    second.update_layout(
        title="איך כל פיצ'ר הזיז את קצב השערים במשחק הדוגמה", barmode="group", height=560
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
    return _heatmaps(
        [(name, np.asarray(grid)) for name, grid in chain["score_matrices"].items()],
        (min(result["home_goals"], 5), min(result["away_goals"], 5)),
    )


def goals_by_season(bundle: dict[str, Any]) -> pd.DataFrame:
    games = bundle["games"]
    frame = games.assign(goals=(games.home_goals + games.away_goals).astype(float))
    actual = frame.groupby("season_id").goals.agg(["size", "mean"]).reset_index()
    f5 = bundle["predictions"].query("model == @F5")
    expected = f5.assign(total=f5.lambda_home + f5.lambda_away).groupby("season_id").total.mean()
    return actual.rename(columns={"size": "games", "mean": "actual"}).assign(
        predicted=actual.season_id.map(expected)
    )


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
    fig.update_layout(title="שיא שערים חדש בשתי עונות המבחן", yaxis_title="שערים למשחק")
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
