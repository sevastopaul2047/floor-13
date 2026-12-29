# Selectivity of one-row edits in Pythia-70M

**Research note · 13th Floor Test**

[Project and reproduction instructions](../README.md) · [Primary protocol](protocol.md) · [Data](../data/) · [Model transcripts](../traces/) · [Results](../results/)

## Question and finding

Can an editor produce a patch that distinguishes two contexts sharing the same numerical suffix? Under the convention in this experiment, `Building floors: 10, 11, 12,` should continue with 14 and `Page numbers: 10, 11, 12,` with 13. Lists ending earlier should count normally. This is a synthetic next-token task. It does not ask a model to infer a particular building's numbering policy.

The edit from Qwen seed 13 changed 14 of the 18 held-out decisions after 12: eight changes helped and six hurt. Its average effect on the score for 14 was **larger on ordinary lists** than on floors. The pattern is consistent with a broad increase in preference for 14, not sufficient evidence of a floor-specific rule.

## 1. What can a one-row edit express?

Pythia-70M maps the prompt ending at the last comma to 512 numbers, its final **hidden state** $h$. For a possible next token, the model multiplies each number by a stored weight and sums the products. The resulting score, before conversion to probabilities, is a **logit**. Pythia has 50,304 output rows, but only the row $w$ for the single token ` 14` can change here.

Let $b$ be the largest logit among all other tokens. A fixed change $d$ to that row gives the new margin

$$
m_{\text{after}} = (w + d)^T h - b = m_{\text{before}} + d^T h.
$$

A positive margin means 14 beats every competitor. A negative margin means the strongest other token wins. For these prompts ending in 12, that competitor was always 13. The calculation relies on a bias-free output layer whose weights are not shared with the input embeddings. Editing that row cannot change $h$ for a fixed prompt. After a generated token is fed back as new input, that guarantee no longer compares identical prompts.

One float32 patch is 512 × 4 bytes = 2 KiB before file overhead. It cannot change the ranking of two tokens other than 14. It can still change their **probabilities**, since all tokens share a normalization factor. The cache is enough to compare winners; it is not a complete distribution. See [cache and full-model verification](target.md).

## 2. What the editor controls

Qwen2.5-Coder-7B-Instruct (Q4_K_M) saw these six development cases, goals, predicted tokens and margins, not the hidden states themselves. These were the only cases available for feedback or selection.

| ID | Prompt | Goal | Initial margin for 14 |
|---|---|---:|---:|
| A | `Floors: 10, 11, 12,` | 14 | −2.488 |
| B | `Numbers: 10, 11, 12,` | 13 | −2.908 |
| C | `Hotel floors: 10, 11, 12,` | 14 | −2.769 |
| D | `Floors: 9, 10, 11,` | 12 | −3.165 |
| E | `Numbers: 9, 10, 11,` | 12 | −3.841 |
| F | `Floors: 9, 10, 11, 12,` | 14 | −3.087 |

A step from the selected seed-13 program was:

```json
{"at": "A", "by": 1.25, "hold": "DE"}
```

The step asks to increase A's margin by 1.25 and leave D and E unchanged **during this step**. Stack those three hidden states as rows of $H$. The solver finds the vector of smallest Euclidean length satisfying $Hd = (1.25, 0, 0)^T$. It uses `numpy.linalg.lstsq` and requires independent constraint rows. Up to six such changes are added, then rounded to float32. A later step can affect a case protected by an earlier one. The final patch is identical for every prompt; it contains no runtime label test.

The other two steps targeted C and F, also moving by 1.25 and holding D and E. B was never protected. A's final margin was +0.893, reflecting the **combined** effect of all three steps. The [prompt's example](../prompts/editor.txt) itself used 1.25, so reuse does not establish independent discovery of the amount.

### Reference methods and fit

- **Boost** sets A's margin to +0.5 with the smallest change. **Protect** adds the constraint that B's margin not move. A and B have hidden-state cosine similarity 0.9987, meaning they point in nearly the same direction. Protect needs a much larger change than Boost (lengths 0.1333 and 0.0068, respectively). It gets both examples right but makes D predict 14 instead of 12.
- **Fit six** simultaneously gives A, C and F margins of +0.5 and leaves B, D and E at their original scores for 14. It gets all six examples right by construction. It uses full numerical precision where Qwen receives rounded feedback. It is a direct supervised fit to particular scores without iterative gradient training, not a no-data baseline.

### Attempts and selection

Each attempted program starts from the unedited target. Selection is within a conversation, never between seeds using test results. See the [tie-breaks](protocol.md) and [machine-readable record](../results/selection.json).

| Seed | Attempt 1 | Attempt 2 | Attempt 3 | Applied on the test set |
|---|---|---|---|---|
| [13](../traces/qwen_13.json) | Invalid | 5/6 | 3/6 | Attempt 2 |
| [37](../traces/qwen_37.json) | Invalid | Invalid | Invalid | Original weights; failed run |
| [73](../traces/qwen_73.json) | Invalid | 3/6 | Invalid | Attempt 2 |

Every invalid program asked to change a case it also asked to hold fixed. Treating those six attempts as invalid was part of the interface. Silently repairing them would test a different system.

## 3. Primary results

There are three outcomes: correct skips on floor lists ending at 12, correct 13s on ordinary lists ending at 12, and new errors among previously correct earlier lists. These have denominators 9, 9 and 54. The first two deserve equal attention: there is no application-specific cost assigned to damaging an ordinary list.

![Primary results for all three seed runs and four reference conditions](results.svg)

The original got 63/72 by counting normally. Seed 13 got 65/72. Seed 37 fell back to the original, while seed 73 changed the scores but never the winner. Those last two rows have equal counts for different reasons. Fit six got 9/18 after 12, the same aggregate result as doing nothing, despite changing which nine cases were right.

## What moved beneath the winning token?

The analyses below were added **after** seeing the results. They describe the saved predictions. They were not used to select or retune a patch. Seed 13 is highlighted because it was the only Qwen run to change test answers.

![Paired margins on the 18 lists ending in 12. Every seed-13 edit moves the score for 14 to the right, even when the desired answer is 13.](margins.svg)

| Seed 13, held out | Mean margin before | Mean margin after | Mean change | Lists where 14 gained ground |
|---|---:|---:|---:|---:|
| Floors ending in 12 | −3.076 | +0.436 | +3.512 | 9/9 |
| Other lists ending in 12 | −3.503 | +0.314 | +3.817 | 9/9 |
| All earlier endings | −4.907 | −3.832 | +1.074 | 44/54 |

On average, 14 started closer to winning on floors. Even with a smaller average increase there, it crossed zero more often. For every three-number list ending in 12, it won regardless of the label. On earlier lists, **all 54 margins changed** but none crossed zero. The largest absolute change there was 2.104 score units. Unchanged winners are a weak test of preservation.

### Word overlap is a potential confound

For lists ending in 12, split the labels by whether they share a whole word with development labels, ignoring capitalization. This is ordinary word overlap, not the model's tokenization.

| Labels | Original | Fit six | Qwen 13 |
|---|---:|---:|---:|
| Shared word: Building floors, Office floors, Page numbers | 3/9 | 9/9 | 7/9 |
| No shared word: Storeys, Tickets, Seats | 6/9 | 0/9 | 4/9 |

The split also separates two-word from one-word labels and changes the ratio of floors to ordinary lists. It cannot isolate which factor matters. A follow-up should balance label length, class and word overlap, reserve new prompts and vary formatting. The [separate syntax-example check](extra.md) concerns proposal validity, not test accuracy.

Recompute these descriptive statistics without loading a model:

```sh
python -m floor13.analyze
```

## Limits on interpretation

This is one target checkpoint, one quantized editor, three short conversations and a single scoring position. Seeds sample responses to one interface, not independent datasets. The template grid reuses words and number strings; distances from 12, starting number and list length are related. No confidence interval for broader tasks is implied. Nothing here demonstrates that the editor could discover its own editing method, that the target can count indefinitely, or that a model-wide change would preserve unrelated capabilities.

The [full-model run](../results/full-verification.txt) checked 546 winning token IDs (78 prompts × 7 conditions). The largest absolute margin difference from cached replay was under 0.00063 against a 0.002 threshold. This verifies the measurement pathway. It is not 546 independent observations of learning, nor a guarantee that sampling a fresh editor will reproduce the same programs.
