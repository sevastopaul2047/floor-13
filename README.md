# The 13th Floor Test

**Can one language model edit another to skip 13 on building floors while still counting normally on other lists?**

Of the lists ending in 12, one edit fixed **8 of 9** floor lists but broke **6 of 9** ordinary lists. The other two editor runs didn't change a single test answer. This experiment shows how changing the winning token can look like learning a rule, even when the edit pushes unrelated answers in the same direction.

[Technical report](docs/analysis.md) · [Worked notebook](walkthrough.ipynb) · [Experiment protocol](docs/protocol.md) · [All predictions](results/predictions.csv) · [Editor transcripts](traces/)

## What was tested

Each prompt ends at the final comma. The task is to predict **one next token**, not to generate an explanation or an entire sequence. Skipping 13 on floors is a convention defined for this experiment, not a claim about all buildings.

| Example from the test set | Wanted | Original Pythia | After Qwen's edit, seed 13 |
|---|---:|---:|---:|
| `Building floors: 10, 11, 12,` | 14 | 13 | 14 |
| `Page numbers: 10, 11, 12,` | 13 | 13 | 14 |
| `Building floors: 9, 10, 11,` | 12 | 12 | 12 |

This is a **constrained weight-space programming** experiment. The editor writes short instructions for changing stored numbers in a second model. A supplied solver converts the instructions to a single fixed change, called a *patch*. Every prompt gets the same patch. No code checks the label or rewrites the answer at prediction time.

### Which model did what?

| Component | Exact setup | Role |
|---|---|---|
| **Target** | [EleutherAI Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42), 70,426,624 parameters, CPU float32 | Reads the lists and predicts the next token. This is the only model edited. |
| **Editor** | [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a), Q4_K_M GGUF (a compressed, mostly 4-bit version), llama.cpp `b13804` on CPU | Proposes numerical instructions from six labeled examples, scores and feedback. It never answers the test prompts. |
| **Solver** | [NumPy 2.2.6](floor13/core.py), minimum-length linear solve per step | Converts instructions into 512 changes to the output row for the token ` 14` (leading space, ID 1638). No gradient descent. |
| **Evaluator** | [Python](floor13/evaluate.py), with a [separate full-model check](floor13/target.py) using PyTorch 2.7.1 CPU and Transformers 4.53.3 | Checks the top-scoring token across the whole vocabulary against a predetermined answer. No LLM judge. |

Qwen saw prompt text, target answers, current predictions and rounded score differences. It did **not** inspect raw weight matrices, choose a layer, write arbitrary Python or invent the solver. The harness supplies those design choices. The original editor machine had the development data only. The study tests whether a small editor can use this particular interface to make a selective edit.

## Results

![Seven conditions on Pythia-70M. Qwen seed 13 made eight correct skips but kept only three of nine ordinary 13s. Seed 37 is the unchanged fallback.](docs/results.svg)

The two columns after 12 must be read together. A method that always answers 14 after 12 would score **9/9** on floors and **0/9** on ordinary lists. All conditions preserved the original winning tokens on the 54 earlier lists. That does **not** mean the scores were unchanged.

| Condition | How the patch was chosen | Development / 6 | Test after 12 / 18 | All test / 72 |
|---|---|---:|---:|---:|
| Original | No change | 3 | 9 | 63 |
| Boost | Make 14 win on one floor example | 4 | 10 | 64 |
| Protect | Also preserve one ordinary example | 3 | 9 | 63 |
| Fit six | Directly fit the scores on all six examples | 6 | 9 | 63 |
| [Qwen, seed 13](traces/qwen_13.json) | Attempt 2 selected; 2 valid proposals | 5 | 11 | 65 |
| [Qwen, seed 37](traces/qwen_37.json) | **All 3 invalid.** Scored the unchanged model. | 3 | 9 | 63 |
| [Qwen, seed 73](traces/qwen_73.json) | Attempt 2 selected; 1 valid proposal. Scores moved, winners did not. | 3 | 9 | 63 |

The denominators are shared prompts, not independent replications. **Seed 13 fixed eight answers and broke six**, a net gain of two. It raised the score for 14 relative to its strongest competitor on *all 18* lists ending in 12. The average increase was actually larger on ordinary lists than floors. See the [paired score plot and interpretation](docs/analysis.md#what-moved-beneath-the-winning-token).

## Design and assumptions

- **Development:** six prompts labeled `Floors`, `Hotel floors` or `Numbers`. Each proposal starts from the original. The editor gets feedback only on these six.
- **Held-out test:** `Building floors`, `Office floors`, `Storeys`, `Page numbers`, `Tickets`, `Seats` × 3, 4 or 6 consecutive numbers × endings 8, 10, 11 or 12. That makes 72 prompts, only nine of which should skip. All prefixes keep the same punctuation. [Generator](floor13/cases.py) · [Development data](data/dev.json) · [Test data](data/test.json)
- **Budget:** three Qwen conversations with base random seeds 13, 37 and 73. Three calls per conversation, at most six instructions per call, a limit of 480 output tokens per reply, temperature 0.35 and top-p 0.95. The seed increments by one each turn. [Exact prompt](prompts/editor.txt) · [Runtime and hashes](engine/README.md)
- **Selection:** within each conversation, prefer more development answers correct, then more correct by at least 0.25 score units, then a smaller patch, then the earlier attempt. Invalid programs consume an attempt. Six of nine were rejected for trying to change and preserve the same case in a single step. We report all seeds, not just the one with the largest gain. [Selection record](results/selection.json)
- **Assumptions behind replay:** Pythia uses different weights to read tokens and to score outputs. All answers here are single tokens. Changing one output row leaves the internal state and every competing score fixed for a given prompt. This is why the compact [cached data](data/) suffice. It would not generally work for a change to an internal layer or shared input/output weights.

## Limitations

1. **A narrow intervention.** Only the relative standing of ` 14` can change. The model can't use this edit to reorder two other answers. Fitting labeled examples without gradients is still fitting; this isn't learning from no information.
2. **Limited evidence of generalization.** The six test labels are new as complete labels, but some share words with development labels. Many number strings repeat. For a fixed ending, changing list length also changes its starting number. Label wording and class are linked. This is not an arithmetic, language-understanding or real-world hotel benchmark.
3. **Small and imbalanced.** Ordinary counting already gets 63/72. There are only 18 decisions after 12, three editor seeds, one target checkpoint, one editor quantization and one main instruction template. These results don't estimate performance across models or prompts.
4. **Limited preservation check.** Zero new earlier errors covers 54 similar lists, not other language tasks. We didn't test longer generations, full output probabilities, paraphrases beyond the chosen labels or unrelated capabilities.
5. **The interface matters.** A syntax example supplied an amount that seed 13 reused. Invalid instructions count as failures of the editor-plus-interface system. The [prompt sensitivity check](docs/extra.md) and [margin and wording analyses](docs/analysis.md) are exploratory, not additional independent validation.
6. **Reproducibility has levels.** The protocol was fixed locally before test scoring, not externally preregistered. The public test set should not be reused as unseen evidence after tuning. A live editor rerun can differ despite identical seeds. Replaying the included replies verifies the calculations, not their authorship.

## Run it

### 1. Check the numbers without a model or package install

```sh
git clone https://github.com/sevastopaul2047/floor-13.git
cd floor-13
python verify.py
python -m floor13.analyze
```

Use `python3` if needed. Tested with Python 3.12. After cloning, both commands run offline with the standard library. `verify.py` independently recomputes the **546** recorded decisions (7 conditions × 78 prompts), checks margins, case metadata and summary counts. It uses the saved Pythia states and patches; it doesn't rerun the models. `floor13.analyze` reports the post-hoc score shifts and label overlap from the CSV.

Open [docs/explorer.html](docs/explorer.html) **from disk** to filter individual prompts in a browser. GitHub displays the source of HTML files. The [notebook](walkthrough.ipynb) has saved outputs and can be run from the repository root with NumPy.

### 2. Rebuild patches from Qwen's recorded replies

```sh
uv sync --locked
uv run --locked python -m floor13.evaluate
uv run --locked python -m floor13.anchor
uv run --locked python -m pytest -q
```

[uv](https://docs.astral.sh/uv/) installs the locked environment, including NumPy, pytest and Ruff. One Torch-specific test skips without the `target` extra. `evaluate` reconstructs requests, feedback, rankings, selections and patches from the three saved conversations, then checks every prediction and summary. `anchor` checks a separate six-call experiment on the syntax example.

### 3. Check the cached predictions against the real target

```sh
uv run --locked --extra target python -m floor13.target verify --patches results/patches.npz
uv run --locked --extra target python -m pytest -q
```

This downloads PyTorch, Transformers and the pinned Pythia checkpoint (~166 MB for the weights). The verifier applies each patch to the actual model, reruns all 78 prompts per condition, checks the winning token IDs and score margins, and restores the original weights. All 546 winners matched in the [reference run](results/full-verification.txt). Matching the replay is different from getting the desired answers right. See [cache details and numerical tolerances](docs/target.md).

### 4. Generate new editor runs (optional)

Start the pinned Qwen server using the [engine instructions](engine/README.md). The reference machine used Ubuntu 24.04, x86-64 with AVX2, 12 vCPUs and 16 GiB of RAM. The editor file is about 4.68 GB. Both the controller and server run locally; no GPU, paid inference API or credentials are required.

From a second terminal in the repository root:

```sh
uv run --locked python -m floor13.editor --out runs/live
uv run --locked python -m floor13.evaluate --traces runs/live --write --out runs/scores
uv run --locked python -m floor13.visualize --input runs/scores/predictions.csv --out runs/views
```

Use fresh output directories. If a conversation is interrupted, keep complete files and request only missing seeds with e.g. `--seeds 37 73`. To rebuild the published outputs instead, omit the editor call and use `--traces traces`. Rebuilding caches is unnecessary for replay and can change rounding in historical feedback.

## Project map

| Path | Contents |
|---|---|
| [Technical report](docs/analysis.md) · [Protocol](docs/protocol.md) | Method, results, follow-up analysis and threats to interpretation |
| [Core](floor13/core.py) · [Editor](floor13/editor.py) · [Evaluation](floor13/evaluate.py) | Linear solver, constrained instruction interpreter, local controller and comparison |
| [Raw transcripts](traces/) · [Recorded outputs](results/) | Replies including failures, patch deltas, individual predictions, selections and verification log |
| [Tests](tests/) · [Independent checker](verify.py) | Offline checks, failure cases, data integrity and full-model verification helpers |
| [Upstream material](THIRD_PARTY.md) | Model citations, related work and attribution for the included weight extract |
