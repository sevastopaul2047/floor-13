"""Cache checks run without Torch or a model download."""

import numpy as np
import pytest

from floor13 import target


@pytest.fixture
def readout():
    # One competitor on either side of the edited token in vocabulary order.
    t = target.TARGET
    h = np.eye(2, 512, dtype=np.float32)
    cache = dict(h=h, w=h[0], other=np.ones(2, np.float32), other_id=np.array([0, t + 1]))
    logits = np.zeros((2, t + 2), np.float32)
    logits[[0, 1], cache["other_id"]] = 1
    logits[:, t] = [2, 0]
    return cache, h[0], logits


def test_both_winners(readout):
    assert target.check_scores(*readout) == 0


def test_reject_tie_and_wrong_ids(readout):
    cache, delta, logits = readout
    with pytest.raises(ValueError, match="tied cached"):
        target.check_scores(cache, delta * 0, logits)
    logits[1, 1] = 1
    with pytest.raises(ValueError, match="tied full"):
        target.check_scores(*readout)
    logits[1, -1] = 0
    with pytest.raises(ValueError, match="winner mismatch"):
        target.check_scores(*readout)


def test_same_winners_wrong_margin(readout):
    logits = readout[-1]
    logits[0, target.TARGET] += target.ATOL / 2
    assert target.check_scores(*readout) < target.ATOL
    logits[0, target.TARGET] += target.ATOL
    with pytest.raises(ValueError, match="margin mismatch"):
        target.check_scores(*readout)


def test_stale_cache(readout):
    cache = readout[0]
    cache["prompt"] = np.array(["a", "b"])
    target.check_cache(cache, cache)
    for key, bad in [
        ("h", cache["h"] + 1),
        ("w", cache["w"].astype(float)),
        ("prompt", cache["prompt"][::-1]),
    ]:
        with pytest.raises(ValueError, match=key):
            target.check_cache({**cache, key: bad}, cache)


def test_restore_on_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    head = torch.nn.Linear(512, target.TARGET + 1, bias=False)
    original = head.weight.detach().clone()

    class Model:
        def get_output_embeddings(self):
            return head

        def __call__(self, **kwargs):
            assert torch.equal(head.weight[target.TARGET], original[target.TARGET] + 1)
            raise RuntimeError("forward failed")

    monkeypatch.setattr(target, "batches", lambda *_: [({}, None)])
    with pytest.raises(RuntimeError, match="forward failed"):
        target.full_logits(Model(), None, [], np.ones(512, np.float32))
    assert torch.equal(head.weight, original)
