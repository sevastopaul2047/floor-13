"""Dev-only Qwen controller. No test set or executable model output needed."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .core import Cache, LETTERS, compile_edit

SEEDS = (13, 37, 73)
ATTEMPTS = 3
URL = "http://127.0.0.1:8080/v1/chat/completions"


def describe(dev, delta):
    m, pred, correct = dev.score(delta)
    lines = [
        f"{letter}: {p!r} margin={v:+.4f} {'ok' if ok else 'wrong'}"
        for letter, p, v, ok in zip(LETTERS, pred.tolist(), m, correct, strict=True)
    ]
    # Signed distance toward the right side of the decision boundary on each dev case.
    if any(c["goal"] != 14 and f" {c['goal']}" != s for c, s in zip(dev.cases, dev.text)):
        raise ValueError("a development goal is not reachable by editing 14")
    safety = np.where([c["goal"] == 14 for c in dev.cases], m, -m)
    norm = float(np.linalg.norm(delta.astype(float)))
    rank = [int(correct.sum()), int((safety >= 0.25).sum()), -round(norm, 8)]
    lines.append(f"{rank[0]}/6 correct; {rank[1]}/6 safe; change length={norm:.6f}")
    return "\n".join(lines), rank


def opening(dev):
    rows = [
        f"{letter}: {r['prompt']!r} needs {r['goal']}"
        for letter, r in zip(LETTERS, dev.cases, strict=True)
    ]
    before = describe(dev, np.zeros_like(dev.w))[0]
    return [
        {"role": "system", "content": Path("prompts/editor.txt").read_text()},
        {
            "role": "user",
            "content": "\n".join(rows)
            + "\nOriginal predictions:\n"
            + before
            + "\nReturn proposal 1 of 3.",
        },
    ]


def judge(dev, text):
    try:
        delta = compile_edit(dev.h, json.loads(text))
        feedback, rank = describe(dev, delta)
        return delta, feedback, rank
    except (ValueError, RecursionError) as exc:
        return None, "Invalid program: " + str(exc), [-1, -1, 0]


def request(messages, seed, index):
    return dict(
        model="editor",
        messages=list(messages),
        temperature=0.35,
        top_p=0.95,
        seed=seed + index,
        max_tokens=480,
        response_format={"type": "json_object"},
        cache_prompt=False,
    )


def complete(payload):
    req = Request(URL, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=360) as response:
        return json.load(response)


def run(dev, seed, infer=complete):
    messages = opening(dev)
    turns = []
    for i in range(ATTEMPTS):
        payload = request(messages, seed, i)
        response = infer(payload)
        text = response["choices"][0]["message"]["content"]
        _, feedback, rank = judge(dev, text)
        turns.append(dict(request=payload, response=response, feedback=feedback, rank=rank))
        messages.extend(
            [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": feedback + f"\nReturn proposal {i + 2} of 3 from the original.",
                },
            ]
        )
    best = max(range(len(turns)), key=lambda i: turns[i]["rank"])
    return dict(seed=seed, turns=turns, selected=best + 1 if turns[best]["rank"][0] >= 0 else None)


def replay(dev, trace):
    """Rebuild requests, feedback, selection and delta from recorded model replies."""
    responses = iter(t["response"] for t in trace["turns"])
    rebuilt = run(dev, trace["seed"], lambda _: next(responses))
    if rebuilt != trace:
        raise ValueError(
            "trace no longer reproduces; compare prompts, inputs, ranking and feedback"
        )
    if trace["selected"] is None:
        return np.zeros_like(dev.w)  # declared fallback if all three programs failed
    choice = trace["turns"][trace["selected"] - 1]["response"]["choices"][0]
    return judge(dev, choice["message"]["content"])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/new"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    dev = Cache.load("dev")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = args.out / f"qwen_{seed}.json"
        if path.exists():
            raise FileExistsError(f"{path} already exists; choose a fresh --out")
        trace = run(dev, seed)
        with path.open("x") as f:
            json.dump(trace, f, indent=2, allow_nan=False)
            f.write("\n")
        print(path, "selected", trace["selected"], [t["rank"] for t in trace["turns"]], flush=True)


if __name__ == "__main__":
    main()
