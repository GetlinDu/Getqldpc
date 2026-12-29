"""Keep local navigation, runnable examples and shot selectors in sync."""

import ast
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "demos/README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def test_documented_examples():
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"@[A-Z_]+@", text), page
        for script in re.findall(r"\bpython\s+([\w./-]+\.py)\b", text):
            assert (ROOT / script).is_file(), (page, script)
        for example in re.findall(r"```python\n(.*?)\n```", text, re.S):
            ast.parse(example, filename=str(page))


@pytest.mark.parametrize("archived", [False, pytest.param(True, marks=pytest.mark.archive)])
def test_local_links_and_heading_anchors(archived):
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for href in re.findall(r'(?:\]\(|(?:src|href)=")([^)"\s]+)', text):
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if target.is_relative_to(ROOT / "results") != archived:
                continue
            assert target.exists(), (page, href)
            if url.fragment and target.suffix == ".md":
                headings = re.findall(r"^#+ +(.+)$", target.read_text(encoding="utf-8"), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert unquote(url.fragment) in anchors, (page, href)


@pytest.mark.archive
def test_documented_archive_inputs_and_shots():
    for page in PAGES:
        for command in page.read_text(encoding="utf-8").splitlines():
            match = re.search(r"--input-dir (results/[\w/.-]+)", command)
            if not match:
                continue
            source = ROOT / match[1]
            if "--confirm" in command:
                source /= "bb288"
            if "--followup" in command:
                source /= "followup"
            assert (source / "report.json").is_file(), (page, command)
            if "replay" in command:
                assert (source / "shots.npz").is_file(), (page, command)
            if "--shot " in command:
                args = dict(re.findall(r"--(cell|shot) (\d+)\b", command))
                assert args.keys() == {"cell", "shot"}, (page, command)
                cell, shot = int(args["cell"]), int(args["shot"])
                cells = json.loads((source / "report.json").read_text(encoding="utf-8"))["cells"]
                assert 0 <= cell < len(cells) and 0 <= shot < cells[cell]["shots"], (page, command)
