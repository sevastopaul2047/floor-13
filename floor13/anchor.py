"""Exploratory, dev-only check: does Qwen reuse a number in a syntax example?"""

import argparse
import json
from pathlib import Path

from .core import Cache
from .editor import SEEDS, complete, judge, opening, request

VALUES = ("0.75", "1.25", "3.50")


def first_request(dev, seed, value):
    messages = opening(dev)
    template = messages[0]["content"]
    if template.count("1.25") != 1:
        raise ValueError("expected exactly one numeric example")
    messages[0]["content"] = template.replace("1.25", value)
    return request(messages, seed, 0)


def generate(out):
    dev = Cache.load("dev")
    out.mkdir(parents=True, exist_ok=False)
    for value in VALUES:
        if value == "1.25":
            continue  # borrow first calls from primary traces, not additional replications
        for seed in SEEDS:
            req = first_request(dev, seed, value)
            record = {"request": req, "response": complete(req)}
            (out / f"{value}-{seed}.json").write_text(json.dumps(record, indent=2) + "\n")


def summarize(traces, extra):
    dev = Cache.load("dev")
    rows = []
    for value in VALUES:
        for seed in SEEDS:
            if value == "1.25":
                record = json.loads((traces / f"qwen_{seed}.json").read_text())["turns"][0]
            else:
                record = json.loads((extra / f"{value}-{seed}.json").read_text())
            if record["request"] != first_request(dev, seed, value):
                raise ValueError("unexpected request in example study")
            text = record["response"]["choices"][0]["message"]["content"]
            valid = judge(dev, text)[0] is not None
            try:
                amounts = [s["by"] for s in json.loads(text)["steps"]]
            except (KeyError, TypeError, ValueError):
                amounts = []
            rows.append(
                {
                    "example": value,
                    "seed": seed,
                    "valid": valid,
                    "amounts": amounts,
                    "contains_example": float(value) in amounts,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--extra", type=Path, default=Path("traces/example"))
    parser.add_argument(
        "--generate",
        action="store_true",
        help="six live first-turn calls, using a new --extra directory",
    )
    args = parser.parse_args()
    if args.generate:
        generate(args.extra)
    for row in summarize(args.traces, args.extra):
        print(row)
