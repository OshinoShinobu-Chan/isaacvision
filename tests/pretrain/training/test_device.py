"""Check masked loss against the independent CPU calculation."""

from importlib.util import find_spec

import numpy as np
import pytest

__test__ = find_spec("torch") is not None


def test_unauthorized_label_is_distinct_from_a_nonfinite_device_result():
    import torch

    from isaacvision.pretrain.training.device import loss_sum, verify_outputs

    logits = torch.tensor([[[1.0, 2.0]]])
    labels = torch.tensor([[1]])
    allowed = torch.tensor([[True, False]])
    loss = loss_sum(logits, labels, allowed).item()
    assert loss == float("inf")
    with pytest.raises(ValueError, match="target not in the public action set"):
        verify_outputs(logits.numpy(), labels.float().numpy(), allowed.float().numpy(), loss)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        verify_outputs(logits.numpy(), np.zeros((1, 1), np.float32), allowed.float().numpy(), loss)
