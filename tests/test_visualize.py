"""Synthetic CSV only; neither a model nor embeddings are needed."""

import csv
import xml.etree.ElementTree as ET

import pytest

from floor13.cases import build
from floor13.visualize import METHODS, read_results, render, summarize


def fixture(path):
    rows = []
    for method in METHODS:
        for split, cases in build().items():
            for c in cases:
                goal = f" {c['goal']}"
                pred = f" {c['end'] + 1}"
                if c["id"] == "building-floors-3-8":
                    pred = "</script>"
                elif method != "original" and (c["end"] == 12 or c["id"] == "tickets-3-8"):
                    pred = " 14"
                rows.append(
                    dict(
                        c,
                        method=method,
                        split=split,
                        floor=int(c["floor"]),
                        goal=goal,
                        prediction=pred,
                        correct=int(pred == goal),
                        margin=1.25 if pred == " 14" else -0.5,
                    )
                )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(reversed(rows))


def test_views(tmp_path):
    path = tmp_path / "predictions.csv"
    fixture(path)
    scores = summarize(read_results(path))
    assert scores["original"] == [(0, 9), (9, 9), (0, 53)]
    assert scores["boost"] == [(9, 9), (0, 9), (1, 53)]
    render(path, tmp_path)
    assert "1/53" in ET.parse(tmp_path / "results.svg").getroot().itertext()
    page = (tmp_path / "explorer.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and r"\u003c/script>" in page
    assert "/*DATA*/" not in page


def test_incomplete(tmp_path):
    path = tmp_path / "predictions.csv"
    fixture(path)
    path.write_bytes(path.read_bytes().rsplit(b"\n", 2)[0])
    with pytest.raises(ValueError, match="Missing"):
        read_results(path)
