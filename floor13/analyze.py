"""Post-hoc diagnostics from the saved CSV. No fitting or patch selection."""

import argparse
from pathlib import Path
from statistics import mean

from .visualize import METHODS, read_results


def margin_summary(cases, method, group):
    rows = [c["results"] for c in cases if c["split"] == "test" and c["group"] == group]
    before = [float(r["original"]["margin"]) for r in rows]
    after = [float(r[method]["margin"]) for r in rows]
    shifts = [b - a for a, b in zip(before, after, strict=True)]
    return {
        "n": len(rows),
        "before": mean(before),
        "after": mean(after),
        "change": mean(shifts),
        "increased": sum(d > 0 for d in shifts),
        "changed": sum(d != 0 for d in shifts),
        "max_abs_change": max(map(abs, shifts)),
    }


def overlap_counts(cases, method):
    """Whole, case-insensitive word overlap in the label, not tokenizer overlap."""

    def words(c):
        return set(c["label"].casefold().split())

    seen = set().union(*(words(c) for c in cases if c["split"] == "dev"))
    counts = {"overlap": [0, 0], "disjoint": [0, 0]}
    for case in cases:
        if case["split"] == "test" and case["end"] == 12:
            pair = counts["overlap" if words(case) & seen else "disjoint"]
            pair[0] += int(case["results"][method]["correct"])
            pair[1] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/predictions.csv"))
    args = parser.parse_args()
    cases = read_results(args.input)
    print("Held-out margins for 14 (logit units). Change is relative to the original.")
    print("Method      Group       Before    After   Change   Raised   Changed   Max |change|")
    for method in METHODS:
        for group in ("skip", "keep", "earlier"):
            s = margin_summary(cases, method, group)
            print(
                f"{method:12}{group:9} {s['before']:+8.3f} {s['after']:+8.3f} {s['change']:+8.3f}"
                f"  {s['increased']:3}/{s['n']:<2}   {s['changed']:3}/{s['n']:<2}     {s['max_abs_change']:8.3f}"
            )
    print("\nCorrect after 12 by label word overlap with development labels:")
    for method in METHODS:
        scores = overlap_counts(cases, method)
        print(f"{method:12}" + "  ".join(f"{k}: {a}/{b}" for k, (a, b) in scores.items()))


if __name__ == "__main__":
    main()
