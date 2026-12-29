# Check the cache against Pythia-70M

The small `.npz` files suffice to score these prompts for **one next token** after changing **only** the output row for `" 14"` (ID 1638). They cannot give a softmax probability, generate the next sequence, evaluate a new prompt, or simulate a change to a hidden layer.

## Why one competing token suffices

A logit is a score before conversion to probabilities. Each of the 50,304 possible output IDs has a row of 512 weights. Pythia's output layer has no bias and does not share weights with its input embeddings. For the same input, editing one output row therefore leaves the hidden state and all other logits unchanged.

For a prompt with final hidden state `h`, original target row `w` and patch `delta`, compute

```python
margin = h.astype(float) @ (w + delta) - other
```

Here `other` is the largest original logit among all IDs **except** 1638, even if 1638 originally won. Positive means `" 14"` wins; negative means `other_id` wins. This preserves the top choice in exact arithmetic for a unique winner. The cache doesn't store the gap between the best and second-best competitors. Verification checks ties at the top of the full vocabulary, not just equality of target and competitor.

`data/{dev,test}.npz` follows the corresponding JSON order. `prompt` and `other_text` are Unicode vectors retaining all spaces; `other_id` is int64. `h` is `n × 512`, `w` is length 512, and `other` is length `n`, all float32. Load with `np.load(path, allow_pickle=False)`. A patch archive contains one finite float32 **change**, shape `(512,)`, per method name, not a replacement row.

## Reproduce or verify

From the project root, using `uv` and Python 3.12:

```sh
uv sync --locked --extra target
# Use the existing patches and caches. Add --split dev to avoid touching test.
.venv/bin/python -m floor13.target verify --patches results/patches.npz
```

The optional target commands need the public [Pythia-70M snapshot](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42). Transformers fetches it on first use unless already cached. With dependencies installed and that snapshot in the Hugging Face cache, set `HF_HUB_OFFLINE=1` to prevent network requests. Set `HF_HOME` if using a non-default cache.

To **regenerate** the bundled caches instead of checking them, run these commands. They overwrite the files, so work in a copy if comparing versions.

```sh
.venv/bin/python -m floor13.target capture --split dev --output data/dev.npz
.venv/bin/python -m floor13.target capture --split test --output data/test.npz
```

Capture uses CPU float32 inference in evaluation mode, two Torch threads, batches of up to 16, no added special tokens, and right padding with the EOS token masked out. It selects the last non-padding position after the final layer normalization, then scores just those positions. The target and each space-prefixed answer must round-trip as one token. Reference environment: Linux, Python 3.12.3, Torch 2.7.1+cpu, Transformers 4.53.3, NumPy 2.2.6.

Verification first recaptures the original data in memory and checks shapes, dtypes, prompt order, IDs, decoded text and original row exactly. It allows absolute errors of `0.0001` in hidden states and `0.002` in competitor logits. For each method it then physically adds the patch to the live output row, runs the full causal language model from tokenized inputs, and restores the row in `finally`. No model file is modified. It requires identical winning IDs and absolute margin error at most `0.002` for every prompt, with no relative tolerance. Ties, non-finite scores and mismatches fail the command. Matching the cache is a check of the scoring implementation, **not** a claim that predictions meet the desired goals.

Why tolerate any error? The edited row is added in float32, then the cached dot product accumulates in float64. Full inference uses float32 and scores all positions, which can change the order of rounding. Around the dev logits of 1,070, adjacent float32 values differ by about `0.000122`; even scoring the same unedited competitors in two batch shapes differed by up to `0.000488` on dev. The margin limit is about 16 such increments. Near zero, trust the full-model check rather than assuming rounding cannot change a decision.

## Reference SHA-256 digests

Model and tokenizer files under `hub/models--EleutherAI--pythia-70m/snapshots/a39f36b100fe8a5377810d56c3f4789b9c53ac42/` in the Hugging Face cache:

```text
002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43  config.json
6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad  special_tokens_map.json
c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624  tokenizer.json
70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f  tokenizer_config.json
ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15  model.safetensors

```

Bundled captures (different CPU kernels can change these bytes):

```text
75c81641879417aa9336f0aab89ce4f5ec7fea9e01eab89a597362ca0214c203  data/dev.npz
4989cc446c57f234c90741a621487aa89e450ab7ebabbc357f4ee94fcd76f91a  data/test.npz
```
