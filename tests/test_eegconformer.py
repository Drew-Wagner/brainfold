"""PackedEEGConformer == K separate EEGConformers (float64), and close in float32.

EEGConformer itself was checked against SpeechBrain-MOABB's models/EEGConformer.py
(same weights, eval and train without dropout: within 1e-13 in float64); that check
needs speechbrain, which this project doesn't depend on.
"""

import pytest
import torch

from brainfold import PackedEEGConformer
from brainfold.eegconformer import EEGConformer

K, C, N_OUT = 3, 22, 4
NO_DROPOUT = dict(cnn_dropout=0.0, attn_dropout=0.0)

# (n_times, EEGConformer arguments)
CONFIGS = [
    pytest.param(275, dict(), id="default"),
    pytest.param(275, dict(cnn_temporal_kernels=12, cnn_spatial_kernels=16, cnn_temporal_kernelsize=46,
                           cnn_poolsize=20, cnn_poolstride=24, attn_depth=3, attn_heads=4), id="searched-like"),
    pytest.param(125, dict(cnn_temporal_kernels=8, cnn_spatial_kernels=8, cnn_temporal_kernelsize=62,
                           cnn_poolsize=40, cnn_poolstride=40, attn_depth=1, attn_heads=1), id="one-token"),
]


def members(n_times, dtype=torch.float64, **kwargs):
    """K EEGConformers without dropout and with non-trivial normalization parameters."""
    models = []
    for seed in range(K):
        torch.manual_seed(seed)
        model = EEGConformer(C, N_OUT, n_times, **NO_DROPOUT, **kwargs).to(dtype)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
                    module.weight.uniform_(0.5, 1.5)
                    module.bias.normal_(0, 0.1)
            model.bn.running_mean.normal_(0, 0.1)
            model.bn.running_var.uniform_(0.5, 1.5)
        models.append(model)
    return models


@pytest.mark.parametrize("n_times, kwargs", CONFIGS)
@pytest.mark.parametrize("training", [False, True])
def test_forward_and_backward_equal_members(n_times, kwargs, training):
    models = members(n_times, **kwargs)
    packed = PackedEEGConformer.from_braindecode(models).train(training)
    for model in models:
        model.train(training)
    x = torch.randn(5, K, C, n_times, dtype=torch.float64)
    expected = torch.stack([model(x[:, k]) for k, model in enumerate(models)], 1)
    out = packed(x)
    torch.testing.assert_close(out, expected)

    expected.square().sum().backward()
    out.square().sum().backward()
    for k, model in enumerate(models):
        packed_grads = _member_grads(packed, k)
        for name, param in model.named_parameters():
            torch.testing.assert_close(packed_grads[name], param.grad.reshape(packed_grads[name].shape), msg=name)
    if training:  # running statistics updated alike
        for k, model in enumerate(models):
            for key, value in model.state_dict().items():
                torch.testing.assert_close(packed.member_state_dict(k)[key], value, msg=key)


def _member_grads(packed, k):
    """Member k's gradients in EEGConformer's keys, read through the layout on the parameters' grads."""
    out = {}
    for key, tensor, shape in packed._layout():
        base = tensor if tensor._base is None else tensor._base
        param = next((p for p in packed.parameters() if p is base), None)
        if param is None:
            continue  # BatchNorm buffers
        # Same view of the gradient as the layout's view of the parameter
        grad = param.grad.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset() - param.storage_offset())
        out[key] = grad.chunk(packed.n_models)[k].reshape(shape)
    return out


def test_round_trip_and_from_seeds():
    models = members(275)
    packed = PackedEEGConformer.from_braindecode(models)
    for model, back in zip(models, packed.to_braindecode()):
        assert type(back) is EEGConformer
        for key, value in model.state_dict().items():
            assert torch.equal(back.state_dict()[key], value), key
    kwargs = dict(n_chans=C, n_outputs=N_OUT, n_times=275)
    pack = PackedEEGConformer.from_seeds([5, 6], **kwargs)
    alone = PackedEEGConformer.from_seeds([6], **kwargs)
    for key, value in alone.member_state_dict(0).items():
        assert torch.equal(pack.member_state_dict(1)[key], value), key


def test_float32_close():
    models = members(275, dtype=torch.float32)
    packed = PackedEEGConformer.from_braindecode(models).eval()
    x = torch.randn(5, K, C, 275)
    expected = torch.stack([model.eval()(x[:, k]) for k, model in enumerate(models)], 1)
    torch.testing.assert_close(packed(x), expected, rtol=1e-4, atol=1e-4)


def test_bad_shapes():
    with pytest.raises(ValueError, match="divisible"):
        EEGConformer(C, N_OUT, 275, cnn_spatial_kernels=10, attn_heads=4)
    with pytest.raises(ValueError, match="fewer than the pool"):
        EEGConformer(C, N_OUT, 100, cnn_temporal_kernelsize=62, cnn_poolsize=40)
