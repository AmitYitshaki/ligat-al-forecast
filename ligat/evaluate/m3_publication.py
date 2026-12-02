"""Versioned publication and the A1 report for the completed EXP-006 run."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from ligat.evaluate.goals_runner import _payload_digest
from ligat.evaluate.m3_experiment import EXACT, GRID_COLUMNS, HDA, PROBABILITIES, summarize
from ligat.models.training_log import atomic_bytes, journal_bytes

EXPERIMENT_ROOT = Path("data/derived/exp006")
SCORES_ROOT = Path("data/derived/m3_scores_v1")
REPORT_PATH = Path("data/reports/T-015/A1_report.md")


def _parquet(frame: pd.DataFrame) -> bytes:
    stream = io.BytesIO()
    frame.to_parquet(stream, index=False)
    return stream.getvalue()


def _signed(payload: dict[str, Any]) -> bytes:
    return journal_bytes({"payload": payload, "sha256": _payload_digest(payload)})


def _table(frame: pd.DataFrame) -> str:
    def display(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}" if np.isfinite(value) else "—"
        return str(value)

    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(map(display, values)) + " |"
        for values in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def _report(summaries: pd.DataFrame, parameters: pd.DataFrame, decision: dict[str, Any]) -> bytes:
    summary = summaries.set_index(["scope", "pair"])
    selected, parallel = decision["primary"], decision["parallel"]
    exact = summary.at[("13–25", selected), EXACT]
    hda = summary.at[("13–25", selected), HDA]
    elo = summary.at[("13–25", "elo"), HDA]
    gap = decision["parallel_primary_gap"]
    elo_evidence = decision["elo_rule8"]
    report = [
        "# T-015 · A1 — תוצאות EXP-006",
        f"הזוג שנבחר למטריצת M3 הוא `{selected}`. בעונות 13–25 ה-log loss המדויק "
        f"הוא {exact:.6f}, וה-log loss של בית/תיקו/חוץ הוא {hda:.6f}. "
        f"ערך Elo E0050 על אותה אוכלוסייה הוא {elo:.6f}.",
        f"הבחירה המקבילה לפי בית/תיקו/חוץ היא `{parallel}`. "
        f"פיצול לפי ה-ש36: **{'כן' if decision['split'] else 'לא'}**. "
        f"מקור בית/תיקו/חוץ לתצוגה לפי ה-ש37: `{decision['display_hda']}`. "
        f"גודל הפער המזווג ב-log loss המדויק הוא {abs(gap['mean_improvement']):.6f}, "
        f"מול שגיאת תקן {gap['se']:.6f}.",
        f"כלל 8 מול Elo **{'עבר' if decision['clears_elo'] else 'לא עבר'}**. "
        f"השיפור המזווג הוא {elo_evidence['mean_improvement']:.6f} "
        f"מול שגיאת תקן {elo_evidence['se']:.6f}, עם שיפור ב-"
        f"{elo_evidence['last5_folds_better']} מחמש העונות האחרונות.",
        "בכל קיפול האימון מתחיל בעונה 11 ומסתיים בעונה שלפני הוולידציה. "
        "C4 מסמן משחק רק כשנותרו לשתי הקבוצות לכל היותר שלושה משחקים בשלב. "
        "בית/תיקו/חוץ מפצל את 5+:5+ לפי Poisson. RPS להפרש שערים משתמש ב-7 קטגוריות "
        "ובהפרש האמיתי בשערים ליעד. ECE הוא ממוצע של שלושת מדדי הכיול לפי תוצאה "
        "עם עשרה תאים שווים לכל תוצאה. שיעורי תיקו וממוצעים גאומטריים מוצגים כשברים.",
    ]
    for scope in ("13–25", "21–25"):
        part = summaries.loc[summaries.scope.eq(scope)].drop(columns="scope")
        report.extend([f"## כל הזוגות וקווי הבסיס · {scope}", _table(part)])
    for metric, evidence in decision["by_metric"].items():
        near = evidence["between_models"]["close"]
        recent = evidence["rule6"]
        report.extend(
            [
                f"## החלטות לפי `{metric}`",
                "כלל 4 בין שכבות λ. הרשימה בטווח שגיאת תקן אחת כוללת "
                + ", ".join(f"`{name}`" for name in near)
                + ".",
                "כלל 6. מובילים ב-13–25 "
                + ", ".join(f"`{name}`" for name in recent["deep"])
                + " ובעונות 21–25 "
                + ", ".join(f"`{name}`" for name in recent["recent"])
                + f". דגל: {'כן' if recent['flag'] else 'לא'}.",
            ]
        )
        layers = [
            dict(
                lambda_model=model,
                proposal=item["proposal"],
                close=", ".join(item["close"]),
            )
            for model, item in evidence["within_model"].items()
        ]
        report.append(_table(pd.DataFrame(layers)))
        screening = [
            dict(
                pair=name,
                rps_gate=item["passes_rps_gate"],
                rule8=item["rule8"],
                improvement=item["entry"]["mean_improvement"],
                se=item["entry"]["se"],
                last5_better=item["entry"]["last5_folds_better"],
            )
            for name, item in evidence["screening"].items()
        ]
        report.append(_table(pd.DataFrame(screening)))
    rule10 = decision["rule10"]
    low = " · ".join(
        f"`{pair}` ({', '.join(map(str, seasons))})"
        for pair, seasons in decision["subthreshold_folds"].items()
    )
    report.extend(
        [
            "## דגלים ובקרות",
            f"דגל בחירה של כלל 10: **{'כן' if rule10['selection'] else 'לא'}**. "
            f"מובילי NLL מדויק: {', '.join(rule10['exact_winners'])}. "
            f"מובילי RPS הפרש שערים: {', '.join(rule10['rps_winners'])}. "
            f"דגלי כניסה בזוגות: {', '.join(rule10['entries']) or 'אין'}.",
            "סף 0.98 נבדק על ממוצע משוקלל לכל זוג. "
            f"קיפולים יחידים מתחת לסף: {low or 'אין'}. "
            "מלוא ראיות הבחירה נשמרו ב-`selection.json`.",
            "## הפרמטרים בקיפולים",
            "סדר מקדמי C4 הוא קבוע, פער λ ודגל שלב. `train_clipped` ו-`clipped` "
            "סופרים את המשחקים שבהם ρ נחתך באימון ובוולידציה, בהתאמה.",
            _table(parameters.drop(columns=["train_end_season", "training_games"])),
        ]
    )
    return ("\n\n".join(report) + "\n").encode("utf-8")


def publish(
    folds: dict[str, pd.DataFrame],
    forecasts: dict[str, pd.DataFrame],
    matrices: dict[str, pd.DataFrame],
    parameters: dict[str, list[dict[str, Any]]],
    decision: dict[str, Any],
    sources: dict[str, Any],
) -> None:
    """Build and validate every output before committing versioned files and manifests."""
    import hashlib

    selected = decision["primary"]
    name, correction = selected.split("/")
    grid = matrices[selected].reset_index().sort_values("game_id", ignore_index=True)
    if (
        grid.game_id.duplicated().any()
        or len(grid) != 3171
        or set(grid.season_id) != set(range(13, 26))
        or not grid.train_end_season.eq(grid.season_id - 1).all()
        or not np.allclose(grid[GRID_COLUMNS].sum(axis=1), 1, rtol=0, atol=1e-12)
        or not np.allclose(grid[PROBABILITIES].sum(axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Selected M3 layer violates the game, history or probability contract")
    frozen = dict(
        format_version=1,
        experiment="EXP-006",
        pair=selected,
        candidate=correction.split("-")[0],
        half_life=parameters[selected][0]["half_life"],
        lambda_model=name,
        lambda_config_id=sources["lambda_config_ids"][name],
        training_start=11,
        minimum_training_seasons=2,
        score_grid="0–4, 5+",
        c4_end_of_stage="max(home, away) <= 3",
        both_5_plus="conditional_independent_poisson",
        fit_loss=EXACT,
        display_hda=decision["display_hda"],
        sources=sources,
    )
    config_id = "m3-" + _payload_digest(frozen)
    grid = grid.assign(config_id=config_id, lambda_config_id=frozen["lambda_config_id"])
    frozen["config_id"] = config_id
    params = pd.DataFrame(
        [dict(pair=pair, **row) for pair, rows in parameters.items() for row in rows]
    )
    summaries = pd.DataFrame(
        [
            dict(scope=scope, pair=pair, games=len(part), **summarize(part))
            for scope in ("13–25", "21–25")
            for pair, results in forecasts.items()
            for part in [results if scope == "13–25" else results.loc[results.season_id.ge(21)]]
        ]
    )
    files = {
        EXPERIMENT_ROOT / "fold_metrics.csv": pd.concat(folds.values())
        .to_csv(index=False)
        .encode(),
        EXPERIMENT_ROOT / "scope_metrics.csv": summaries.to_csv(index=False).encode(),
        EXPERIMENT_ROOT / "fold_parameters.json": journal_bytes(parameters),
        EXPERIMENT_ROOT / "selection.json": _signed(decision),
        SCORES_ROOT / "scores.parquet": _parquet(grid),
        SCORES_ROOT / "frozen_config.json": _signed(frozen),
    }
    if decision["split"]:
        pair = decision["parallel"]
        hda = matrices[pair].loc[:, ["season_id", *PROBABILITIES]].reset_index()
        files[SCORES_ROOT / "parallel_hda.parquet"] = _parquet(hda.assign(pair=pair))
    report = _report(summaries, params, decision)
    for root in (EXPERIMENT_ROOT, SCORES_ROOT):
        manifest = dict(
            format_version=1,
            rows=len(grid),
            seasons=list(range(13, 26)),
            chosen_pair=selected,
            config_id=config_id,
            sources=sources,
            files={
                p.name: hashlib.sha256(raw).hexdigest()
                for p, raw in files.items()
                if p.parent == root
            },
        )
        files[root / "manifest.json"] = _signed(manifest)
    files[REPORT_PATH] = report
    for path, raw in files.items():
        if path.exists() and path.read_bytes() != raw:
            raise FileExistsError(f"Existing output conflicts with EXP-006 publication: {path}")
    for path, raw in files.items():
        if not path.exists():
            atomic_bytes(path, raw)
