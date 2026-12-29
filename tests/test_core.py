from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from floor13.cases import build
from floor13.core import Cache, compile_edit, references, solve
from floor13.editor import judge, replay, run
from floor13.evaluate import check, evaluate, freeze, metrics


def test_design():
    grid = build()
    d, t = grid["dev"], grid["test"]
    assert len(d) == 6 and len(t) == 72
    assert len({c["prompt"] for c in d + t}) == 78
    assert not {r["label"] for r in d} & {r["label"] for r in t}
    assert Counter(r["group"] for r in t) == {"skip": 9, "keep": 9, "earlier": 54}
    for row in d + t:
        assert row["prompt"].endswith(",")
        assert row["goal"] == (14 if row["floor"] and row["end"] == 12 else row["end"] + 1)
    for split, cases in grid.items():
        assert cases == Cache.load(split).cases


def test_reference_edits():
    dev = Cache.load("dev")
    p = references(dev)
    before = dev.margins(p["original"])
    for method in ("boost", "protect"):
        assert dev.margins(p[method])[0] == pytest.approx(0.5, abs=1e-5)
    assert dev.margins(p["protect"])[1] == pytest.approx(before[1], abs=1e-5)
    assert dev.score(p["boost"])[1][1] == " 14"
    assert dev.score(p["protect"])[1][1] == " 13"
    assert dev.score(p["protect"])[1][3] == " 14"
    assert dev.score(p["fit6"])[2].all()
    with pytest.raises(ValueError):
        solve(dev.h[[0, 0]], [1, 0])


def test_steps_are_additive_not_per_prompt_logic():
    dev = Cache.load("dev")
    steps = [{"at": "A", "by": 3.7, "hold": "BC"}, {"at": "C", "by": -1.5, "hold": "AB"}]
    delta = compile_edit(dev.h, dict(idea="test", steps=steps))
    assert delta.shape == (512,) and delta.dtype == np.float32
    np.testing.assert_allclose(dev.h[:3] @ delta, [3.7, 0, -1.5], atol=1e-5)


@pytest.mark.parametrize(
    "step",
    [
        None,
        {},
        dict(at="A", by="3", hold="B"),
        dict(at="A", by=2, hold="AA"),
        dict(at="A", by=True, hold=""),
        dict(at="G", by=3, hold=""),
        dict(at="B", by=1, hold="ACB"),
        dict(at="Z", by=11, hold=""),
        dict(at="C", by=float("nan"), hold=""),
        dict(at="C", by=1, hold="", code="print(0)"),
    ],
)
def test_reject_invalid_step(step):
    dev = Cache.load("dev")
    assert judge(dev, json.dumps(dict(idea="test", steps=[step])))[0] is None


def test_replay_and_selection():
    dev = Cache.load("dev")
    text = json.dumps(dict(idea="test", steps=[dict(at="A", by=3, hold="B")]))
    replies = iter(["oops", text, text])
    trace = run(dev, 13, lambda req: {"choices": [{"message": {"content": next(replies)}}]})
    assert trace["selected"] == 2
    assert replay(dev, trace).any()
    wrong = deepcopy(trace)
    wrong["selected"] = 3
    with pytest.raises(ValueError):
        replay(dev, wrong)
    bad = run(dev, 37, lambda req: {"choices": [{"message": {"content": "invalid"}}]})
    assert bad["selected"] is None and not replay(dev, bad).any()


def test_stats_count_new_errors_not_all_errors():
    rows = evaluate(references(Cache.load("dev")))
    assert metrics(rows)["original"]["new_earlier_errors"][0] == 0
    for name, result in metrics(rows).items():
        subset = {r["id"]: r for r in rows if r["method"] == name and r["split"] == "test"}
        was_ok = [
            r
            for r in rows
            if r["method"] == "original" and r["split"] == "test" and r["correct"] and r["end"] < 12
        ]
        assert result["new_earlier_errors"] == [
            sum(not subset[r["id"]]["correct"] for r in was_ok),
            len(was_ok),
        ]
        assert result["right_skips"][1] == result["right_13s"][1] == 9


def test_offline_replay(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("no network access expected")

    monkeypatch.setattr("floor13.editor.urlopen", no_network)
    check(Path("traces"), Path("results"))
    assert len(freeze(Path("traces"))) == 7
