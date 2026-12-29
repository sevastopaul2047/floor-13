"""Independent offline check of the saved patches. Only the Python standard library.

Run from the project root: python verify.py. This recomputes winners, not the
editor's text or Pythia's hidden states. See docs/target.md for full inference.
"""

import ast
import csv
import json
import math
import struct
import zipfile
from pathlib import Path

METHODS = ("original", "boost", "protect", "fit6", "qwen_13", "qwen_37", "qwen_73")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_array(archive, name, shape):
    """Only the two storage types used below, not a general-purpose NPY reader."""
    raw = archive.read(name + ".npy")
    require(raw[:8] == b"\x93NUMPY\x01\x00", name + ": expected NPY 1.0")
    offset = 10 + int.from_bytes(raw[8:10], "little")
    meta = ast.literal_eval(raw[10:offset].decode("ascii"))
    require(not meta["fortran_order"] and meta["shape"] == shape, name + ": unexpected layout")
    data = raw[offset:]
    count = math.prod(shape)
    dtype = meta["descr"]
    if dtype == "<f4":
        return struct.unpack(f"<{count}f", data)
    require(dtype.startswith("<U"), name + ": expected Unicode or float32")
    width = 4 * int(dtype[2:])
    require(width > 0 and len(data) == count * width, name + ": bad size")
    return [data[i : i + width].decode("utf-32le").rstrip("\0") for i in range(0, len(data), width)]


def replay_split(split, patches):
    cases = json.loads(Path(f"data/{split}.json").read_text())
    n = len(cases)
    require(n == {"dev": 6, "test": 72}[split], f"{split}: unexpected case count")
    for c in cases:
        # Derive the score key from the task rule, independent of the case generator.
        label, size, end = c["label"], c["size"], c["end"]
        floor = label in {"Floors", "Hotel floors", "Building floors", "Office floors", "Storeys"}
        seq = ", ".join(str(i) for i in range(end - size + 1, end + 1))
        group = ("skip" if floor else "keep") if end == 12 else "earlier"
        require(
            c["prompt"] == f"{label}: {seq},"
            and c["floor"] is floor
            and c["group"] == group
            and c["goal"] == (14 if group == "skip" else end + 1),
            f"inconsistent case: {c['id']}",
        )
    with zipfile.ZipFile(f"data/{split}.npz") as saved:
        h = read_array(saved, "h", (n, 512))
        w = read_array(saved, "w", (512,))
        other = read_array(saved, "other", (n,))
        texts = read_array(saved, "other_text", (n,))
        require(
            read_array(saved, "prompt", (n,)) == [c["prompt"] for c in cases], "cache order changed"
        )
    for name in METHODS:
        delta = read_array(patches, name, (512,))
        # Round each updated parameter to float32 before the high-precision dot product.
        edited = struct.unpack("<512f", struct.pack("<512f", *(a + b for a, b in zip(w, delta))))
        for i, c in enumerate(cases):
            score = math.fsum(edited[j] * h[512 * i + j] for j in range(512))
            margin = score - other[i]
            require(math.isfinite(margin) and margin != 0, "tied or invalid score")
            got = " 14" if margin > 0 else texts[i]
            goal = f" {c['goal']}"
            yield (split, name, c["id"]), (got, goal, got == goal, margin, c)


def main():
    with zipfile.ZipFile("results/patches.npz") as archive:
        require(
            sorted(archive.namelist()) == sorted(m + ".npy" for m in METHODS),
            "expected exactly the seven reference patches",
        )
        unchanged = {m for m in METHODS if not any(read_array(archive, m, (512,)))}
        require("original" in unchanged, "original patch must be zero")
        expected = dict(replay_split("dev", archive))
        expected.update(replay_split("test", archive))
    require(len(expected) == 546, "expected 78 unique prompts x 7 methods")
    seen = set()
    with open("results/predictions.csv", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["split"], row["method"], row["id"])
            require(key not in seen, f"duplicate: {key}")
            seen.add(key)
            got, goal, ok, margin, c = expected[key]
            require(
                (got, goal, str(int(ok)), c["prompt"], c["group"])
                == (row["prediction"], row["goal"], row["correct"], row["prompt"], row["group"]),
                f"wrong result: {key}",
            )
            require(
                (row["label"], row["floor"], row["size"], row["end"])
                == (c["label"], str(int(c["floor"])), str(c["size"]), str(c["end"])),
                f"wrong case metadata: {key}",
            )
            require(abs(margin - float(row["margin"])) < 1e-6, f"wrong margin: {key}")
    require(seen == set(expected), "missing rows")
    scores = json.loads(Path("results/metrics.json").read_text())
    print("Method       Dev   Right skips   Kept 13s    New earlier errors")
    for name in METHODS:
        counts = {
            k: [0, 0] for k in ["dev_correct", "right_skips", "right_13s", "new_earlier_errors"]
        }
        labels = {}
        for (split, method, uid), (_, _, ok, _, case) in expected.items():
            if method != name:
                continue
            if split == "test":
                count = labels.setdefault(case["label"], [0, 0])
                count[0] += int(ok)
                count[1] += 1
            if split == "dev":
                metric = "dev_correct"
            elif case["end"] == 12:
                metric = "right_skips" if case["floor"] else "right_13s"
            else:
                if not expected[split, "original", uid][2]:
                    continue
                metric = "new_earlier_errors"
                ok = not ok
            counts[metric][0] += int(ok)
            counts[metric][1] += 1
        require(scores[name] == {**counts, "by_label_correct": labels}, name + ": summary changed")
        note = " (zero patch)" if name in unchanged and name != "original" else ""
        print(f"{name:<12}", "        ".join(f"{a}/{b}" for a, b in counts.values()) + note)
    print("PASS: 546 next-token predictions, margins, case metadata and summary counts.")


if __name__ == "__main__":
    main()
