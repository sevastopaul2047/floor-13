"""Output-only interventions. All 512-element patches contain changes, not final weights."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LETTERS = "ABCDEF"


@dataclass
class Cache:
    cases: list
    h: np.ndarray
    w: np.ndarray
    other: np.ndarray
    text: np.ndarray

    @classmethod
    def load(cls, split, root=Path("data")):
        cases = json.loads((root / f"{split}.json").read_text())
        with np.load(root / f"{split}.npz", allow_pickle=False) as data:
            if data["prompt"].tolist() != [r["prompt"] for r in cases]:
                raise ValueError("cache prompts or order do not match")
            return cls(cases, data["h"].astype(float), data["w"], data["other"], data["other_text"])

    def margins(self, delta):
        if delta.dtype != np.float32 or delta.shape != (512,) or not np.isfinite(delta).all():
            raise ValueError("expected 512 finite float32 changes")
        # Store weights as float32, but accumulate cached dot products in double precision.
        return self.h @ (self.w + delta) - self.other

    def score(self, delta):
        margin = self.margins(delta)
        if not np.isfinite(margin).all() or (margin == 0).any():
            raise ValueError("invalid or tied margin; verify with full model")
        pred = np.where(margin > 0, " 14", self.text)
        correct = pred == [f" {row['goal']}" for row in self.cases]
        return margin, pred, correct


def solve(h, shifts):
    """Minimum length delta with one specified dot product per selected hidden state."""
    delta, _, rank, _ = np.linalg.lstsq(h, shifts, rcond=None)
    if rank != len(h):
        raise ValueError("constraints are not independent")
    return delta


def references(dev):
    blank = np.zeros_like(dev.w)
    lift = 0.5 - dev.margins(blank)
    positive = np.array([r["goal"] == 14 for r in dev.cases])
    return {
        "original": blank,
        "boost": solve(dev.h[:1], lift[:1]).astype("f"),
        "protect": solve(dev.h[:2], [lift[0], 0.0]).astype("f"),
        "fit6": solve(dev.h, np.where(positive, lift, 0.0)).astype("f"),
    }


def compile_edit(h, obj):
    """Interpret data only. Never run editor-generated Python or shell code."""
    if (
        not isinstance(obj, dict)
        or set(obj) != {"idea", "steps"}
        or not isinstance(obj["idea"], str)
    ):
        raise ValueError("expected an object with idea (string) and steps (array)")
    steps = obj["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 6:
        raise ValueError("need 1 to 6 steps")
    total = np.zeros(512)
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"at", "by", "hold"}:
            raise ValueError("each step needs at, by and hold")
        at, by, hold = step["at"], step["by"], step["hold"]
        if not isinstance(at, str) or len(at) != 1 or not isinstance(hold, str):
            raise ValueError("at: one letter; hold: string")
        names = at + hold
        if len(set(names)) != len(names) or set(names) - set(LETTERS):
            raise ValueError("at and hold must use distinct letters A-F")
        if type(by) not in (int, float) or not -10 <= by <= 10:
            raise ValueError("by must be a number from -10 to 10")
        ix = [LETTERS.index(c) for c in names]
        total += solve(h[ix], [by] + [0.0] * len(hold))
    return total.astype("f")
