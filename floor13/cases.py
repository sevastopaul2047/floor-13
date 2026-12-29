"""Generate the complete, deterministic prompt grid. No model or randomness."""

import json
from pathlib import Path


def case(label, floor, size, end):
    seq = ", ".join(map(str, range(end - size + 1, end + 1)))
    group = ("skip" if floor else "keep") if end == 12 else "earlier"
    return dict(
        id=f"{label.lower().replace(' ', '-')}-{size}-{end}",
        prompt=f"{label}: {seq},",
        goal=14 if group == "skip" else end + 1,
        group=group,
        floor=floor,
        size=size,
        end=end,
        label=label,
    )


def build():
    dev = [
        case(*args)
        for args in [
            ("Floors", True, 3, 12),
            ("Numbers", False, 3, 12),
            ("Hotel floors", True, 3, 12),
            ("Floors", True, 3, 11),
            ("Numbers", False, 3, 11),
            ("Floors", True, 4, 12),
        ]
    ]
    test = [
        case(label, floor, size, end)
        for floor, labels in [
            (True, ["Building floors", "Office floors", "Storeys"]),
            (False, ["Page numbers", "Tickets", "Seats"]),
        ]
        for label in labels
        for size in (3, 4, 6)
        for end in (8, 10, 11, 12)
    ]
    return {"dev": dev, "test": test}


if __name__ == "__main__":
    for split, rows in build().items():
        Path(f"data/{split}.json").write_text(json.dumps(rows, indent=2) + "\n")
