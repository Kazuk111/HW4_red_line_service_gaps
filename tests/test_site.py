"""Webpage generator: no hand-typed numbers in the template, strict placeholders, and a full build from results."""

import re
from pathlib import Path

import pytest

from src.build_site import PLACEHOLDER, SITE_TEMPLATE, build, render

ROOT = Path(__file__).resolve().parents[1]
# Tokens that contain digits but are names, not results.
ALLOWED = [r"\bF1\b", r"CC BY 4\.0"]


def visible_template_text(template: str) -> str:
    text = re.sub(r"<!doctype[^>]*>", " ", template, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)          # tags and their attributes (h1, h2, ...)
    text = PLACEHOLDER.sub(" ", text)                # values filled in from results
    for pat in ALLOWED:
        text = re.sub(pat, " ", text)
    return text


def test_template_contains_no_hand_typed_numbers():
    text = visible_template_text(SITE_TEMPLATE.read_text())
    found = sorted(set(re.findall(r"[^\s]*\d[^\s]*", text)))
    assert found == [], f"numbers must come from results files, found in template text: {found}"


def test_render_rejects_missing_and_unused_values():
    with pytest.raises(KeyError):
        render("a {{x}} b", {})
    with pytest.raises(KeyError):
        render("a {{x}} b", {"x": "1", "y": "2"})
    assert render("a {{x}} b", {"x": "1"}) == "a 1 b"


@pytest.mark.skipif(not (ROOT / "results" / "test_alerts_main.json").exists(), reason="results not generated")
def test_build_writes_page_with_all_figures(tmp_path):
    page = build("main", out=tmp_path)
    out = page.read_text()
    assert "{{" not in out and "nan" not in out.lower().split() and "None" not in out
    for src in re.findall(r'src="([^"]+)"', out):
        assert (tmp_path / src).exists(), src
    assert (tmp_path / "style.css").exists() and (tmp_path / ".nojekyll").exists()
