"""Capture a Pythia readout or check fixed edits against full forward passes."""

import argparse
import json
from pathlib import Path

import numpy as np

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
TARGET = 1638  # ' 14', including the space
SPLITS = ("dev", "test")
BATCH = 16
ATOL = 0.002  # logit units; see docs/target.md


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if tok.encode(" 14", add_special_tokens=False) != [TARGET] or tok.decode([TARGET]) != " 14":
        raise ValueError("unexpected target token")
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, use_safetensors=True, torch_dtype=torch.float32
        )
        .cpu()
        .eval()
    )
    head = model.get_output_embeddings()
    if head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        raise ValueError("editing a tied embedding would change hidden states")
    if head.bias is not None or head.weight.shape != (50304, 512):
        raise ValueError("expected Pythia-70M's bias-free output layer")
    return model, tok


def prompts_for(tok, split):
    cases = json.loads(Path(f"data/{split}.json").read_text(encoding="utf-8"))
    for case in cases:
        answer = f" {case['goal']}"
        ids = tok.encode(answer, add_special_tokens=False)
        if len(ids) != 1 or tok.decode(ids) != answer:
            raise ValueError(f"not a single-token answer: {answer!r}")
    return [case["prompt"] for case in cases]


def batches(tok, prompts):
    import torch

    for i in range(0, len(prompts), BATCH):
        x = tok(prompts[i : i + BATCH], padding=True, return_tensors="pt", add_special_tokens=False)
        last = x.attention_mask.sum(dim=1) - 1
        if (last < 0).any():
            raise ValueError("empty prompt")
        yield x, (torch.arange(len(last)), last)


def capture(model, tok, prompts):
    import torch

    head = model.get_output_embeddings()
    with torch.no_grad():
        h = torch.cat(
            [
                model.gpt_neox(**x, use_cache=False).last_hidden_state[idx]
                for x, idx in batches(tok, prompts)
            ]
        )
        logits = head(h)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite logits")
        logits[:, TARGET] = -torch.inf
        other, ids = logits.max(dim=1)
        return dict(
            h=h.numpy(),
            w=head.weight[TARGET].detach().numpy().copy(),
            other=other.numpy(),
            other_id=ids.numpy(),
            other_text=np.array([tok.decode([i]) for i in ids.tolist()]),
            prompt=np.array(prompts),
        )


def check_cache(cache, fresh):
    for key, expected in fresh.items():
        actual = cache[key]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"unexpected cache shape or dtype: {key}")
        if key in ("h", "other"):
            atol = ATOL if key == "other" else 1e-4
            ok = np.isfinite(actual).all() and np.allclose(actual, expected, rtol=0, atol=atol)
        else:
            ok = np.array_equal(actual, expected)
        if not ok:
            raise ValueError(f"stale or inconsistent cache: {key}")


def check_scores(cache, delta, logits):
    """Compare token IDs, not stripped text. A tied winner isn't verified."""
    if not np.isfinite(logits).all():
        raise ValueError("non-finite full-model score")
    winner = logits.argmax(axis=1)
    if (np.count_nonzero(logits == logits.max(axis=1, keepdims=True), axis=1) > 1).any():
        raise ValueError("tied full-model winner")
    expected = cache["h"].astype(float) @ (cache["w"] + delta) - cache["other"]
    if (expected == 0).any():
        raise ValueError("tied cached winner")
    predicted = np.where(expected > 0, TARGET, cache["other_id"])
    if not np.array_equal(winner, predicted):
        raise ValueError(f"winner mismatch at rows {np.flatnonzero(winner != predicted)}")
    competitor = np.maximum(logits[:, :TARGET].max(axis=1), logits[:, TARGET + 1 :].max(axis=1))
    actual = logits[:, TARGET] - competitor
    error = np.abs(actual - expected).max()
    if not np.isfinite(error) or error > ATOL:
        raise ValueError(f"margin mismatch: max absolute error {error:g} (limit {ATOL:g})")
    return error


def full_logits(model, tok, prompts, delta):
    """Run the entire causal LM with one physical weight edit. Never save the model."""
    import torch

    if delta.shape != (512,) or delta.dtype != np.float32 or not np.isfinite(delta).all():
        raise ValueError("patch must be a finite float32 vector of length 512")
    with torch.no_grad():
        row = model.get_output_embeddings().weight[TARGET]
        original = row.clone()
        try:
            row.add_(torch.from_numpy(delta))
            return torch.cat(
                [model(**x, use_cache=False).logits[idx] for x, idx in batches(tok, prompts)]
            ).numpy()
        finally:
            row.copy_(original)


def verify(model, tok, split, patches):
    prompts = prompts_for(tok, split)
    with np.load(f"data/{split}.npz", allow_pickle=False) as data:
        cache = dict(data)
    check_cache(cache, capture(model, tok, prompts))
    for name, delta in patches.items():
        try:
            logits = full_logits(model, tok, prompts, delta)
            error = check_scores(cache, delta, logits)
        except ValueError as exc:
            raise ValueError(f"{split}/{name}: {exc}") from exc
        print(f"{split}/{name}: {len(prompts)} winners matched; max |margin error| = {error:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture")
    cap.add_argument("--split", choices=SPLITS, required=True)
    cap.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--split", choices=SPLITS)
    check.add_argument("--patches", type=Path, required=True)
    args = parser.parse_args()
    model, tok = load_model()
    if args.command == "capture":
        arrays = capture(model, tok, prompts_for(tok, args.split))
        np.savez(args.output, **arrays)
    else:
        with np.load(args.patches, allow_pickle=False) as patches:
            if not patches.files:
                raise ValueError("no patches supplied")
            for split in (args.split,) if args.split else SPLITS:
                verify(model, tok, split, patches)


if __name__ == "__main__":
    main()
