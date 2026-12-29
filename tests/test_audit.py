"""Regression checks for the interpretation, validation and failure reporting."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from floor13.analyze import margin_summary, overlap_counts
from floor13.anchor import summarize
from floor13.evaluate import select
from floor13.visualize import read_results, render


def test_original_attempts_and_fallback():
    patches, runs = select(Path("traces"))
    assert [r["selected_attempt"] for r in runs.values()] == [2, None, 2]
    assert [sum("rejected" in t for t in r["attempts"]) for r in runs.values()] == [1, 3, 2]
    assert not patches["qwen_37"].any()
    assert patches["qwen_73"].any()
    results = read_results(Path("results/predictions.csv"))
    assert all(c["results"]["qwen_37"] == c["results"]["original"] for c in results)
    assert all(
        c["results"]["qwen_73"]["prediction"] == c["results"]["original"]["prediction"]
        for c in results
    )


def test_invalid_holdout_metadata_is_not_silently_ignored(tmp_path):
    shutil.copytree("data", tmp_path / "data")
    shutil.copytree("results", tmp_path / "results")
    path = tmp_path / "results/predictions.csv"
    raw = path.read_text()
    changed = raw.replace(",Building floors,1,", ",Not the label,1,", 1)
    assert changed != raw
    path.write_text(changed)
    with pytest.raises(ValueError, match="Inconsistent"):
        read_results(path)
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path("verify.py").resolve())],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "wrong case metadata" in result.stderr


def test_fallback_must_match_original(tmp_path):
    shutil.copy("results/predictions.csv", tmp_path)
    meta = json.loads(Path("results/selection.json").read_text())
    meta["qwen_73"]["selected_attempt"] = None
    (tmp_path / "selection.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Fallback predictions"):
        render(tmp_path / "predictions.csv", tmp_path)


def test_reported_diagnostics():
    rows = read_results(Path("results/predictions.csv"))
    for group, change, n in [("skip", 3.512, 9), ("keep", 3.817, 9), ("earlier", 1.074, 54)]:
        result = margin_summary(rows, "qwen_13", group)
        assert result["changed"] == result["n"] == n
        assert result["change"] == pytest.approx(change, abs=0.0005)
    assert overlap_counts(rows, "fit6") == {"overlap": [9, 9], "disjoint": [0, 9]}
    assert overlap_counts(rows, "qwen_13") == {"overlap": [7, 9], "disjoint": [4, 9]}


def test_exploratory_counts():
    rows = summarize(Path("traces"), Path("traces/example"))
    for example, reused, valid in [("0.75", 0, 3), ("1.25", 1, 0), ("3.50", 2, 3)]:
        subset = [r for r in rows if r["example"] == example]
        assert sum(r["contains_example"] for r in subset) == reused
        assert sum(r["valid"] for r in subset) == valid
