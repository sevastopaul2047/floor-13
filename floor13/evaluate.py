"""Select on development data first. Test fixed patches and save every prediction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .cases import build
from .core import Cache, references
from .editor import SEEDS, replay


def select(traces):
    """Reconstruct decisions before loading any test data, including failed runs."""
    dev = Cache.load("dev")
    patches = references(dev)
    decisions = {}
    for seed in SEEDS:
        name = f"qwen_{seed}"
        trace = json.loads((traces / f"{name}.json").read_text())
        if trace["seed"] != seed:
            raise ValueError(f"unexpected seed: {name}")
        patches[name] = replay(dev, trace)
        decisions[name] = {
            "selected_attempt": trace["selected"],
            "status": "fallback to original" if trace["selected"] is None else "edit applied",
            "attempts": [
                {
                    "dev_correct": t["rank"][0],
                    "correct_with_margin": t["rank"][1],
                    "norm": -t["rank"][2],
                }
                if t["rank"][0] >= 0
                else {"rejected": t["feedback"]}
                for t in trace["turns"]
            ],
        }
    return patches, decisions


def freeze(traces):
    """Return only the fixed vectors, for use in the walkthrough."""
    return select(traces)[0]


def evaluate(patches):
    rows = []
    for split, expected in build().items():
        cache = Cache.load(split)
        if cache.cases != expected:
            raise ValueError("Dataset differs from the specified grid")
        for method, delta in patches.items():
            margins, predictions, correct = cache.score(delta)
            for case, margin, pred, ok in zip(
                cache.cases, margins, predictions, correct, strict=True
            ):
                rows.append(
                    dict(
                        method=method,
                        split=split,
                        id=case["id"],
                        label=case["label"],
                        floor=int(case["floor"]),
                        size=case["size"],
                        end=case["end"],
                        group=case["group"],
                        prompt=case["prompt"],
                        goal=f" {case['goal']}",
                        prediction=str(pred),
                        correct=int(ok),
                        margin=f"{margin:.6f}",
                    )
                )
    return rows


def metrics(rows):
    base = {r["id"]: r["correct"] for r in rows if r["method"] == "original"}
    output = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        dev = [r for r in group if r["split"] == "dev"]
        test = [r for r in group if r["split"] == "test"]
        earlier = [r for r in test if r["group"] == "earlier" and base[r["id"]]]

        def count(cases):
            return [sum(c["correct"] for c in cases), len(cases)]

        output[method] = {
            "dev_correct": count(dev),
            "right_skips": count([r for r in test if r["group"] == "skip"]),
            "right_13s": count([r for r in test if r["group"] == "keep"]),
            "new_earlier_errors": [len(earlier) - count(earlier)[0], len(earlier)],
            "by_label_correct": {
                s: count([r for r in test if r["label"] == s])
                for s in sorted({r["label"] for r in test})
            },
        }
    return output


def print_table(summary, decisions=None):
    print("Pythia-70M: next-token results. Only the first column uses dev prompts.")
    print(f"{'Method':12}{'Dev':>9}{'Skip':>9}{'Keep 13':>10}{'New earlier errors':>21}")
    for name, scores in summary.items():
        values = [
            "%d/%d" % tuple(scores[k])
            for k in ("dev_correct", "right_skips", "right_13s", "new_earlier_errors")
        ]
        note = ""
        if decisions and name in decisions and decisions[name]["selected_attempt"] is None:
            note = "  (no valid program; original model)"
        print(f"{name:12}{values[0]:>9}{values[1]:>9}{values[2]:>10}{values[3]:>21}{note}")


def save(traces, out):
    patches, decisions = select(traces)
    rows = evaluate(patches)
    summary = metrics(rows)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "patches.npz", **patches)
    with (out / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "selection.json").write_text(json.dumps(decisions, indent=2) + "\n")
    print_table(summary, decisions)


def check(traces, out):
    computed, decisions = select(traces)
    if decisions != json.loads((out / "selection.json").read_text()):
        raise ValueError("editor selection differs")
    with np.load(out / "patches.npz", allow_pickle=False) as archive:
        if list(archive) != list(computed):
            raise ValueError("missing, reordered or extra patches")
        saved = dict(archive)
    for name, delta in computed.items():
        np.testing.assert_allclose(delta, saved[name], atol=1e-8, rtol=1e-6, err_msg=name)
    rows = evaluate(saved)
    with (out / "predictions.csv").open(newline="", encoding="utf8") as f:
        for row, recorded in zip(rows, csv.DictReader(f), strict=True):
            if abs(float(row["margin"]) - float(recorded["margin"])) <= 1.1e-6:
                recorded["margin"] = row["margin"]
            if {k: str(v) for k, v in row.items()} != recorded:
                raise ValueError(f"Prediction differs: {row['method']} {row['id']}")
    summary = metrics(rows)
    if summary != json.loads((out / "metrics.json").read_text()):
        raise ValueError("summary differs")
    print_table(summary, decisions)
    print(
        f"Passed: {len(SEEDS)} editor traces, {len(saved)} patches, {len(rows)} predictions and summary."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write fresh results in a NEW directory rather than checking existing files.",
    )
    args = parser.parse_args()
    if args.write:
        save(args.traces, args.out)
    else:
        check(args.traces, args.out)


if __name__ == "__main__":
    main()
