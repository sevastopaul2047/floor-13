# A separate prompt sensitivity check

This is exploratory: after seeing run 13 reuse `1.25` in its first answer, we asked if the amount in the format example affected Qwen's proposed edits. This question was not part of the primary protocol. It uses only the development set and never feeds into selection or any reported test edit.

Keep all settings and first-turn seeds (13, 37, 73) fixed, including the six prompts, response format, and token limit. Change only the system illustration from `"by":1.25` to `"by":0.75` or `"by":3.50`. Reuse the three original first replies; collect six new first replies, without follow-up. Tabulate the proposed amounts in order and whether each reply includes its example number at least once. Count invalid programs too (a model can copy a number and violate a different constraint). If amounts cannot be read, count no match. Report program validity separately. Same seed need not mean identical sampling paths when inputs change. This is a diagnostic of these replies, not a population estimate or a second test-set search.

## Observation: the number of valid first replies differed across examples

| Number in example | First replies using it at least once | Valid first programs |
|---|---:|---:|
| 0.75 | 0/3 | 3/3 |
| 1.25 (original) | 1/3 | 0/3 |
| 3.50 | 2/3 | 3/3 |

The most conspicuous difference is validity, not copying. All three original first replies tried to move C while also holding C fixed. Changing the example number coincided with this mistake disappearing in six other first replies. Three seeds per condition and a question chosen after seeing the first reply cannot explain why. A valid proposal can still be a bad edit: we did **not** score these variants on the test set. Do not substitute them for the primary attempts.

Run `python -m floor13.anchor` in the NumPy environment for the full amounts in order and validity flags. Original observations are the first replies in `traces/qwen_*.json`; the additional six calls are in `traces/example/`. To repeat live after a fresh three-seed editor run and with the same server running:

```sh
uv run --locked python -m floor13.anchor --traces runs/live --extra runs/live-examples --generate
```

This sends only six additional requests. Omit `--generate` to replay. Use a fresh `--extra` folder for each live experiment.
