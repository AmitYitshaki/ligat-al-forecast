"""Reject invisible bidi controls in tracked text and notebook cells."""

import gzip
import hashlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tests.test_notebook_standard import DIRECTION_CONTROLS, HISTORICAL_TABLE, MARKDOWN_TABLE

EXCEPTIONS = {
    "notebooks/explore/02_league_stats.ipynb": {
        "table_sha256": HISTORICAL_TABLE,
        "reason": "T-017 preserves the exact Markdown of the historical table.",
    },
    "notebooks/explore/03_prematch.ipynb": {
        "saved_output_limit": 8,
        "reason": "Cleaning the saved outputs requires rerunning the notebook and is deferred.",
    },
    "notebooks/explore/04_motivation.ipynb": {
        "saved_output_limit": 1710,
        "reason": "The saved outputs are deferred to the notebook 04 standardization task.",
    },
}
TRACKED_ROOTS = {"docs", "ligat", "tests", "scripts", ".github"}


def _locations(text: str, location: str) -> list[str]:
    return [
        f"{location}:{number}: U+{ord(match[0]):04X}"
        for number, line in enumerate(text.splitlines(), 1)
        for match in DIRECTION_CONTROLS.finditer(line)
    ]


def _strings(data: Any) -> Iterator[str]:
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for key, value in data.items():
            yield key
            yield from _strings(value)
    elif isinstance(data, list):
        for item in data:
            yield from _strings(item)


def test_tracked_text_has_no_direction_marks() -> None:
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf-8").split("\0")
    problems = []
    for path in (Path(name) for name in tracked if name):
        root, *rest = path.parts
        if root not in TRACKED_ROOTS and (rest or path.suffix != ".md"):
            continue
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        problems.extend(_locations(data.decode("utf-8"), path.as_posix()))
    assert not problems, "\n".join(problems)


def test_notebook_cells_and_saved_outputs_have_no_unapproved_direction_marks() -> None:
    problems = []
    for path in sorted(Path("notebooks").rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        book = json.loads(path.read_bytes())
        exception = EXCEPTIONS.get(path.as_posix(), {})
        saved_marks = []
        for number, cell in enumerate(book["cells"], 1):
            location = f"{path.as_posix()} cell {number}"
            if cell["cell_type"] in {"markdown", "code"}:
                source = "".join(cell["source"])
                if cell["cell_type"] == "markdown" and "table_sha256" in exception:
                    for table in MARKDOWN_TABLE.findall(source):
                        if hashlib.sha256(table.encode()).hexdigest() == exception["table_sha256"]:
                            source = source.replace(table, "\n" * table.count("\n"), 1)
                            break
                problems.extend(_locations(source, f"{location} source"))
            for output, data in enumerate(cell.get("outputs", []), 1):
                for item in _strings(data):
                    saved_marks.extend(_locations(item, f"{location} output {output}"))
        if len(saved_marks) > exception.get("saved_output_limit", 0):
            problems.extend(saved_marks)
    assert not problems, "\n".join(problems)
