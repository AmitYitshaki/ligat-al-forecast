"""Check the notebook outline and links from Markdown alone."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest
from bs4 import BeautifulSoup, Tag

NOTEBOOKS = Path("notebooks/explore")
EXCEPTIONS = {
    "04_motivation.ipynb": "Postponed by Amit until after the presentation.",
}
# The historical table must retain its original bytes per T-017.
HISTORICAL_TABLE = "c0a79b44335ddf4478ffa5c6a8dcfa011d41c5a07277ecb8e1352d3f101c195a"
DIRECTION_CONTROLS = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
MARKDOWN_TABLE = re.compile(r"(?m)^(?:[ \t]*\|[^\n]*(?:\n|$)){2,}")


def test_notebook_scope_matches_the_approved_exception() -> None:
    assert set(EXCEPTIONS) == {"04_motivation.ipynb"}
    assert all((NOTEBOOKS / name).is_file() and reason for name, reason in EXCEPTIONS.items())


@pytest.mark.parametrize(
    "path",
    sorted(path for path in NOTEBOOKS.glob("*.ipynb") if path.name not in EXCEPTIONS),
    ids=lambda path: path.stem,
)
def test_notebook_standard(path: Path) -> None:
    cells = json.loads(path.read_text(encoding="utf8"))["cells"]
    markdown = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"]
    assert markdown
    for source in markdown:
        assert source.startswith(
            '<div dir="rtl" class="notebook-rtl" style="text-align:right">\n\n'
        )
        assert source.count('class="notebook-rtl"') == 1
        assert source.endswith("\n\n</div>")
    assert markdown[0].count("<style>") == 1
    assert all("<style>" not in source for source in markdown[1:])
    for cell in cells:
        source = "".join(cell["source"])
        if not DIRECTION_CONTROLS.search(source):
            continue
        assert path.name == "02_league_stats.ipynb" and cell["cell_type"] == "markdown"
        tables = MARKDOWN_TABLE.findall(source)
        protected = [table for table in tables if DIRECTION_CONTROLS.search(table)]
        assert [hashlib.sha256(table.encode()).hexdigest() for table in protected] == [
            HISTORICAL_TABLE
        ]
        assert not DIRECTION_CONTROLS.search(source.replace(protected[0], ""))

    raw = "\n".join(markdown)
    assert not re.search(r"(?m)^\s*#{1,6} +", raw)
    doc = BeautifulSoup(raw, "html.parser")
    headings = doc.find_all(re.compile(r"h[1-6]"))
    assert all(isinstance(heading, Tag) for heading in headings)
    title = headings[0].get_text()
    number = "00" if path.stem == "test_snapshot" else path.name[:2]
    assert headings[0].name == "h1" and title.startswith(f"{number} · ")
    assert [h.get_text() for h in headings[1:4]] == ["על המחברת", "המסקנות", "תוכן עניינים"]
    outline = headings[4:]
    parts = [heading for heading in outline if heading.name == "h2"]
    assert 3 <= len(parts) <= 10
    assert parts[0].get_text() == "A · הקדמה"
    assert parts[-1].get_text().endswith(" · סיכום ומסקנות")
    assert [h.get_text()[0] for h in parts] == [chr(ord("A") + i) for i in range(len(parts))]

    part = ""
    section = sub = 0
    last_section = ""
    for heading in outline:
        assert heading.get("dir") == "rtl"
        label = heading.find("bdi", attrs={"dir": "ltr"})
        assert isinstance(label, Tag)
        expected = label.get_text()
        assert heading.get("id") == "sec-" + expected.lower().replace(".", "-")
        if heading.name == "h2":
            if part:
                assert last_section == "מה למדנו"
            part = expected
            section = sub = 0
        elif heading.name == "h3":
            section += 1
            sub = 0
            assert expected == f"{part}.{section}"
            last_section = heading.get_text().removeprefix(expected).strip()
        else:
            assert heading.name == "h4" and section
            sub += 1
            assert expected == f"{part}.{section}.{sub}"
    assert last_section == "מה למדנו"
    assert [h.get("id") for h in outline[1:4]] == ["sec-a-1", "sec-a-2", "sec-a-3"]

    toc = doc.find("nav", id="notebook-contents")
    assert isinstance(toc, Tag)
    links = toc.find_all("a")
    assert [link.get("href") for link in links] == [f"#{h.get('id')}" for h in outline]
    assert [link.get_text() for link in links] == [h.get_text() for h in outline]
    targets = [str(el["id"]) for el in doc.select("[id]")]
    targets.extend(str(el["name"]) for el in doc.select("a[name]"))
    for heading in outline:
        assert targets.count(heading.get("id")) == 1
    references = re.findall(r"\]\(#([^)\s]+)\)", raw)
    references.extend(str(el["href"])[1:] for el in doc.select('a[href^="#"]'))
    assert all(ref in targets or unquote(ref) in targets for ref in references)
