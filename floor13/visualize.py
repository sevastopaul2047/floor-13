"""Build offline views of predictions.csv without loading a model."""

import argparse
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from .cases import build

METHODS = {
    "original": "Original",
    "boost": "Boost",
    "protect": "Protect",
    "fit6": "Fit six",
    "qwen_13": "Qwen 13",
    "qwen_37": "Qwen 37",
    "qwen_73": "Qwen 73",
}


def read_results(path):
    """Align each method by prompt ID, not CSV order. Refuse incomplete comparisons."""
    cases = {
        c["id"]: dict(c, split=split, goal=f" {c['goal']}", results={})
        for split, rows in build().items()
        for c in rows
    }
    with path.open(encoding="utf-8", newline="") as file:
        for r in csv.DictReader(file):
            c = cases[r["id"]]
            m = r["method"]
            correct = r["prediction"] == c["goal"]
            if (
                m not in METHODS
                or m in c["results"]
                or not math.isfinite(float(r["margin"]))
                or r["correct"] != str(int(correct))
                or any(
                    str(c[k]) != r[k]
                    for k in ("split", "prompt", "goal", "group", "label", "size", "end")
                )
                or str(int(c["floor"])) != r["floor"]
            ):
                raise ValueError(f"Inconsistent or duplicate result: {m}, {c['id']}")
            c["results"][m] = dict(prediction=r["prediction"], margin=r["margin"], correct=correct)
    if any(c["results"].keys() != METHODS.keys() for c in cases.values()):
        raise ValueError("Missing predictions")
    return list(cases.values())


def summarize(cases):
    """The last column counts regressions, not all errors or the net change."""
    test = [c for c in cases if c["split"] == "test"]
    scores = {m: [] for m in METHODS}
    for group in ("skip", "keep", "earlier"):
        rows = [c for c in test if c["group"] == group]
        if group == "earlier":
            rows = [c for c in rows if c["results"]["original"]["correct"]]
        for m in METHODS:
            hits = sum(c["results"][m]["correct"] for c in rows)
            scores[m].append((len(rows) - hits if group == "earlier" else hits, len(rows)))
    return scores


def figure(scores, methods, note):
    title = "Can Pythia skip 13 only for floors?"
    columns = ["Skip 13 ↑", "Keep 13 ↑", "New errors ↓"]
    notes = ["Floors after 12", "Other lists after 12", "Earlier endings"]
    description = " ".join(
        f"{name}: " + ", ".join(f"{n} of {total}" for n, total in scores[m]) + "."
        for m, name in methods.items()
    )
    parts = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="524"
 viewBox="0 0 760 524" role="img" aria-labelledby="title desc">
<title id="title">{title}</title><desc id="desc">Pythia-70M, 72 held-out prompts.
In order: correct floor skips, correct 13s on other lists, and new errors on earlier endings.
{description} {note}</desc>
<style>
svg{{color-scheme:light dark}}
text{{font:17px system-ui,sans-serif;fill:#162c39;fill:light-dark(#162c39,#eef6fa);font-variant-numeric:tabular-nums}}
.bold{{font-weight:650}} .title{{font:bold 28px Georgia,serif}}
.paper{{fill:#fff;fill:light-dark(#fff,#101f28)}} .line{{fill:#dfe7ea;fill:light-dark(#dfe7ea,#384853)}}
.good{{fill:#00786d;fill:light-dark(#00786d,#54cbb7)}} .bad{{fill:#b04414;fill:light-dark(#b04414,#ff9d75)}}
</style>
<rect class="paper" width="760" height="524"/>
<text class="title" x="24" y="38">{title}</text>
<text x="24" y="67">Pythia-70M · Top next token on 72 held-out prompts · One editable output row</text>
<text class="bold" x="24" y="120">Method</text>"""
    ]
    for i, label in enumerate(columns):
        x = 162 + i * 196
        parts.append(
            f'<text class="bold" x="{x}" y="100">{label}</text>'
            f'<text x="{x}" y="122">{notes[i]}</text>'
        )
    for j, (m, name) in enumerate(methods.items()):
        y = 163 + j * 40
        parts.append(
            f'<rect class="line" x="24" y="{y - 27}" width="712" height="1"/>'
            f'<text class="bold" x="24" y="{y}">{name}</text>'
        )
        for i, (n, total) in enumerate(scores[m]):
            x = 162 + i * 196
            width = 104 * n / total if total else 0
            style = "bad" if i == 2 else "good"
            parts.append(
                f'<rect class="line" x="{x}" y="{y - 12}" width="104" height="10"/>'
                f'<rect class="{style}" x="{x}" y="{y - 12}" width="{width:.2f}" height="10"/>'
                f'<text x="{x + 174}" y="{y}" text-anchor="end">{n}/{total}</text>'
            )
    parts.append(
        '<text x="24" y="445">New errors count only lists ending at 8, 10 or 11 '
        "that the original model got right.</text>"
        '<text x="24" y="473">Qwen2.5-Coder-7B-Instruct proposed edits. The run numbers are random seeds.</text>'
        f'<text x="24" y="501">{note}</text></svg>'
    )
    return "\n".join(parts) + "\n"


def margin_figure(cases):
    """Paired scores before/after the edit, for the 18 prompts ending at 12."""
    rows = [c for c in cases if c["split"] == "test" and c["end"] == 12]
    method = "qwen_13"
    values = [float(c["results"][m]["margin"]) for c in rows for m in ("original", method)]
    lo, hi = min(-1, math.floor(min(values))), max(1, math.ceil(max(values)))
    step = max(1, math.ceil((hi - lo) / 7))

    def x(value):
        return round(216 + 435 * (value - lo) / (hi - lo), 2)

    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="860" height="768" viewBox="0 0 860 768" role="img" aria-labelledby="heading description">
<title id="heading">Pythia-70M: the effect of Qwen editor seed 13 on the score for 14</title>
<desc id="description">For each of 18 held-out prompts ending in 12, an open circle shows the original margin, a filled circle shows the evaluated margin, and a label reports the resulting next token. Positive margins mean 14 wins.</desc>
<style>
text{font:17px system-ui,sans-serif;fill:#152f3a;font-variant-numeric:tabular-nums}
.head{font:bold 27px Georgia,serif}.strong{font-weight:650}.center{text-anchor:middle}
.grid{stroke:#d6e1e4}.zero{stroke:#243843;stroke-width:1.8}.move{stroke:#91a3ac;stroke-width:2.5}
.old{stroke:#455e69;stroke-width:2;fill:white}.ok{fill:#007566}.miss{fill:#aa4118}
</style>
<rect width="860" height="768" fill="#fff"/>
<text x="22" y="38" class="head">Did the edit favor floors over ordinary lists?</text>
<text x="22" y="69">Pythia-70M · Qwen2.5-Coder-7B-Instruct, seed 13 · 18 held-out lists ending at 12</text>
<circle cx="28" cy="105" r="5" class="old"/><text x="42" y="111">Original</text>
<circle cx="153" cy="105" r="6" class="ok"/><text x="167" y="111">Edited: correct</text>
<circle cx="332" cy="105" r="6" class="miss"/><text x="346" y="111">Edited: wrong</text>
<text x="530" y="111" class="strong">Right of zero: 14 wins</text>
<text x="22" y="151" class="strong">Label</text><text x="163" y="151" class="strong center">Length</text>
<text x="722" y="151" class="strong center">Wanted</text><text x="805" y="151" class="strong center">Edited</text>"""
    ]
    for tick in range(math.ceil(lo / step) * step, hi + 1, step):
        css = "grid" if tick else "zero"
        svg.append(
            f'<text x="{x(tick)}" y="151" class="center">{tick}</text><path d="M{x(tick)} 161V680" class="{css}"/>'
        )
    for i, c in enumerate(rows):
        y = 180 + 29 * i
        before = c["results"]["original"]
        after = c["results"][method]
        a, b = x(float(before["margin"])), x(float(after["margin"]))
        style = "ok" if after["correct"] else "miss"
        if i % 3 == 0:
            svg.append(
                f'<path d="M22 {y - 17}H838" class="grid"/><text x="22" y="{y + 35}">{escape(c["label"])}</text>'
            )
        svg.append(
            f'<text x="163" y="{y + 6}" class="center">{c["size"]}</text>'
            f'<path d="M{a} {y}H{b}" class="move"/><circle cx="{a}" cy="{y}" r="5" class="old"/>'
            f'<circle cx="{b}" cy="{y}" r="6" class="{style}"/>'
            f'<text x="722" y="{y + 6}" class="center">{escape(c["goal"])}</text>'
            f'<text x="805" y="{y + 6}" class="strong center {style}">{escape(after["prediction"])}</text>'
        )
    svg.append("""<path d="M22 689H838" class="grid"/>
<text x="22" y="718">Horizontal axis: score for 14 minus the highest competing score, in logit units.</text>
<text x="22" y="746">Length counts the numbers in the prompt. Each row is one next-token prediction.</text></svg>""")
    return "\n".join(svg) + "\n"


def render(path, out):
    cases = read_results(path)
    scores = summarize(cases)
    # Don't infer a failed edit from the winner counts: 37 and 73 look identical.
    methods = METHODS.copy()
    status_file = path.with_name("selection.json")
    note = "Only the output score for the token ‘ 14’ can change."
    if status_file.exists():
        decisions = json.loads(status_file.read_text())
        for method in methods:
            if method.startswith("qwen_") and decisions[method]["selected_attempt"] is None:
                if any(c["results"][method] != c["results"]["original"] for c in cases):
                    raise ValueError(f"Fallback predictions differ from original: {method}")
                methods[method] += "*"
                note = "* No valid proposal. This row reports the unmodified model."
    data = json.dumps(
        dict(methods=methods, scores=scores, cases=cases, note=note), separators=(",", ":")
    )
    template = Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    page = template.replace("/*DATA*/", data.replace("<", r"\u003c"))
    out.mkdir(exist_ok=True, parents=True)
    (out / "margins.svg").write_text(margin_figure(cases), encoding="utf-8")
    (out / "explorer.html").write_text(page, encoding="utf-8")
    (out / "results.svg").write_text(figure(scores, methods, note), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/predictions.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    render(args.input, args.out)
