"""Exercise both independent published paths and derived files without model access."""

from pathlib import Path
import subprocess
import sys
from floor13.anchor import summarize
from floor13.visualize import render


def test_no_site_packages():
    result = subprocess.run(
        [sys.executable, "-I", "-S", "verify.py"], check=True, text=True, capture_output=True
    )
    assert "PASS: 546" in result.stdout


def test_portable_views_current(tmp_path):
    render(Path("results/predictions.csv"), tmp_path)
    for filename in ("results.svg", "margins.svg", "explorer.html"):
        assert (tmp_path / filename).read_text(encoding="utf8") == Path("docs", filename).read_text(
            encoding="utf8"
        )


def test_exploratory_controls():
    rows = summarize(Path("traces"), Path("traces/example"))
    assert len(rows) == 9
    assert len({(r["seed"], r["example"]) for r in rows}) == 9
    assert all(isinstance(r["valid"], bool) for r in rows)
