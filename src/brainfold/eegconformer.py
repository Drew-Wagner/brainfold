"""K independent EEG Conformers trained as one network.

The member is SpeechBrain-MOABB's EEGConformer (Borra's port of Song et al., 2022,
benchmarks/MOABB/models/EEGConformer.py), not braindecode's: SpeechBrain-MOABB's
search space and tuned hyperparameters are for theirs, and the two differ in more than
names. Theirs scales attention by 1/sqrt(emb_size) (the official code's), not
1/sqrt(head_dim), reads out with one linear layer instead of braindecode's
256 -> 32 MLP, and lets the spatial conv have its own number of filters.
``EEGConformer`` below is theirs in plain PyTorch (SpeechBrain's Linear, Conv2d,
BatchNorm2d and Pooling2d are PyTorch's, with input axes swapped), with their
fixed choices: ELU, average pooling, BatchNorm momentum 0.01.

Architecture per member, input (batch, n_chans, n_times):
    temporal conv (1 -> Ft filters, length Lt, valid, bias) -> spatial conv (Ft -> Fs,
    all electrodes, bias) -> BatchNorm -> ELU -> average pool (P, stride S) -> dropout
    -> 1x1 conv (Fs -> Fs): tokens of size E = Fs, one per pooled step. Then attn_depth
    pre-norm encoder blocks, each x + dropout(MHA(LayerNorm(x))) then
    x + dropout(FF(LayerNorm(x))) with FF = Linear(E, 4E) -> GELU -> dropout ->
    Linear(4E, E). Then flatten (tokens, E) and one linear layer to the logits.
    (SpeechBrain-MOABB ends with LogSoftmax; the logits here give the same loss
    through cross-entropy.)

Packing tricks, exact up to floating point:

1. Packing. The K members sit side by side on the channel axis; convs are grouped
   by member, and the transformer's linear layers are batched matmuls over members.
2. One conv for two. The temporal and spatial convs are both linear, so their
   composition is one conv from the electrodes to the Fs spatial filters with kernel
   W[g, c, l] = sum_f spatial[g, f, c] * temporal[f, l] and bias
   spatial_bias[g] + sum_{f, c} spatial[g, f, c] * temporal_bias[f]. It costs
   Fs * C * Lt per output step instead of Ft * C * Lt + Fs * Ft * C, and never
   holds the (Ft, C, T) temporal feature maps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._packing import PackedModel

# Model arguments of EEGConformer, SpeechBrain-MOABB's names (pools in samples, not their multiples of 4).
EEGCONFORMER_ARGS = (
    "cnn_temporal_kernels", "cnn_spatial_kernels", "cnn_temporal_kernelsize", "cnn_poolsize", "cnn_poolstride",
    "cnn_dropout", "attn_depth", "attn_heads", "attn_dropout", "bn_momentum",
)


class EEGConformer(nn.Module):
    """SpeechBrain-MOABB's EEGConformer in plain PyTorch: (batch, n_chans, n_times) -> logits (batch, n_outputs).

    Defaults are theirs (models/EEGConformer.py). ``bn_momentum`` is fixed at 0.01 in theirs.
    """

    def __init__(self, n_chans: int, n_outputs: int, n_times: int, cnn_temporal_kernels: int = 40,
                 cnn_spatial_kernels: int = 40, cnn_temporal_kernelsize: int = 13, cnn_poolsize: int = 38,
                 cnn_poolstride: int = 17, cnn_dropout: float = 0.5, attn_depth: int = 2, attn_heads: int = 2,
                 attn_dropout: float = 0.5, bn_momentum: float = 0.01):
        super().__init__()
        self.n_chans, self.n_outputs, self.n_times = n_chans, n_outputs, n_times
        self.config = {name: value for name, value in locals().items() if name in EEGCONFORMER_ARGS}
        E = cnn_spatial_kernels
        if E % attn_heads:
            raise ValueError(f"cnn_spatial_kernels ({E}) must be divisible by attn_heads ({attn_heads})")
        self.n_tokens = n_tokens(n_times, cnn_temporal_kernelsize, cnn_poolsize, cnn_poolstride)
        self.temporal_conv = nn.Conv2d(1, cnn_temporal_kernels, (1, cnn_temporal_kernelsize))
        self.spatial_conv = nn.Conv2d(cnn_temporal_kernels, E, (n_chans, 1))
        self.bn = nn.BatchNorm2d(E, momentum=bn_momentum)
        self.pool = nn.AvgPool2d((1, cnn_poolsize), (1, cnn_poolstride))
        self.cnn_drop = nn.Dropout(cnn_dropout)
        self.projection = nn.Conv2d(E, E, 1)
        self.blocks = nn.ModuleList(EncoderBlock(E, attn_heads, attn_dropout) for _ in range(attn_depth))
        self.classifier = nn.Linear(self.n_tokens * E, n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        h = self.spatial_conv(self.temporal_conv(x[:, None]))  # (batch, E, 1, T1)
        h = self.projection(self.cnn_drop(self.pool(F.elu(self.bn(h)))))
        h = h.flatten(2).transpose(1, 2)  # tokens (batch, n_tokens, E)
        for block in self.blocks:
            h = block(h)
        return self.classifier(h.flatten(1))


class EncoderBlock(nn.Module):
    """SpeechBrain-MOABB's TransformerEncoderBlock: pre-norm attention and feed-forward, each with a residual."""

    def __init__(self, emb_size: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm1 = nn.LayerNorm(emb_size)
        self.queries, self.keys, self.values = (nn.Linear(emb_size, emb_size) for _ in range(3))
        self.out = nn.Linear(emb_size, emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.ff1 = nn.Linear(emb_size, 4 * emb_size)
        self.ff2 = nn.Linear(4 * emb_size, emb_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, T, E = x.shape
        h = self.norm1(x)
        q, k, v = (layer(h).view(B, T, self.heads, -1).transpose(1, 2) for layer in (self.queries, self.keys, self.values))
        h = attention(q, k, v, self.p if self.training else 0.0, E)
        x = x + self.drop(self.out(h.transpose(1, 2).reshape(B, T, E)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class PackedEEGConformer(PackedModel):
    """``n_models`` EEGConformers. Input (batch, n_models, n_chans, n_times) -> (batch, n_models, n_outputs).

    Member k sees ``x[:, k]``. The arguments after ``n_models`` are ``EEGConformer``'s.
    ``to_braindecode`` and ``from_braindecode`` convert to and from ``EEGConformer``
    (this module's, not braindecode's: see the module docstring).
    """

    braindecode_name = "EEGConformer"
    uses_input_moments = False  # the first BatchNorm follows the spatial conv

    @classmethod
    def member_class(cls):
        return EEGConformer

    def __init__(self, n_models: int, n_chans: int, n_outputs: int, n_times: int, **kwargs):
        super().__init__()
        # Members built one by one, so a pack's init is its members' (from_seeds relies on it).
        members = [EEGConformer(n_chans, n_outputs, n_times, **kwargs) for _ in range(n_models)]
        first = members[0]
        self.config = first.config
        self.n_models, self.n_chans, self.n_outputs, self.n_times = n_models, n_chans, n_outputs, n_times
        c = self.config
        K, C, Ft, E, Lt = n_models, n_chans, c["cnn_temporal_kernels"], c["cnn_spatial_kernels"], c["cnn_temporal_kernelsize"]
        self.Ft, self.E, self.Lt, self.heads = Ft, E, Lt, c["attn_heads"]
        self.P, self.S, self.n_tokens = c["cnn_poolsize"], c["cnn_poolstride"], first.n_tokens

        def param(*shape):
            return nn.Parameter(torch.empty(*shape))

        self.temporal_weight, self.temporal_bias = param(K * Ft, Lt), param(K * Ft)
        self.spatial_weight, self.spatial_bias = param(K * E, Ft, C), param(K * E)
        self.bn = nn.BatchNorm1d(K * E, momentum=c["bn_momentum"])
        self.cnn_drop = nn.Dropout(c["cnn_dropout"])
        self.projection_weight, self.projection_bias = param(K * E, E), param(K * E)
        self.blocks = nn.ModuleList(_PackedEncoderBlock(K, E, self.heads, c["attn_dropout"])
                                    for _ in range(c["attn_depth"]))
        self.classifier_weight = param(K, n_outputs, self.n_tokens * E)
        self.classifier_bias = param(K, n_outputs)
        self.load_state_dicts([member.state_dict() for member in members])

    def forward(self, x: Tensor, moments=None) -> Tensor:
        """x (batch, K, n_chans, n_times) -> (batch, K, n_outputs). ``moments`` is ignored (``uses_input_moments`` is False)."""
        B, K, C, T = x.shape
        E, Ft = self.E, self.Ft
        # Temporal then spatial conv as one conv from the electrodes (trick 2)
        s = self.spatial_weight.view(K, E, Ft, C)
        w = torch.einsum("kgfc,kfl->kgcl", s, self.temporal_weight.view(K, Ft, self.Lt)).reshape(K * E, C, self.Lt)
        b = self.spatial_bias + torch.einsum("kgfc,kf->kg", s, self.temporal_bias.view(K, Ft)).reshape(-1)
        h = F.conv1d(x.reshape(B, K * C, T), w, b, groups=K)  # (batch, K * E, T1)
        h = self.cnn_drop(F.avg_pool1d(F.elu(self.bn(h)), self.P, self.S))
        h = F.conv1d(h, self.projection_weight[..., None], self.projection_bias, groups=K)
        h = h.view(B, K, E, self.n_tokens).transpose(2, 3)  # tokens (batch, K, n_tokens, E)
        for block in self.blocks:
            h = block(h)
        return torch.einsum("bkn,kon->bko", h.reshape(B, K, -1), self.classifier_weight) + self.classifier_bias

    # ---- conversion to and from K separate EEGConformers ---------------------------------------------

    def braindecode_kwargs(self) -> dict:
        """Keyword arguments for one ``EEGConformer`` equal to a member."""
        return dict(n_chans=self.n_chans, n_outputs=self.n_outputs, n_times=self.n_times, **self.config)

    @classmethod
    def _kwargs_from_braindecode(cls, model) -> dict:
        return dict(n_chans=model.n_chans, n_outputs=model.n_outputs, n_times=model.n_times, **model.config)

    def _layout(self):
        K, C, Ft, E, Lt = self.n_models, self.n_chans, self.Ft, self.E, self.Lt
        items = [
            ("temporal_conv.weight", self.temporal_weight, (Ft, 1, 1, Lt)),
            ("temporal_conv.bias", self.temporal_bias, (Ft,)),
            ("spatial_conv.weight", self.spatial_weight, (E, Ft, C, 1)),
            ("spatial_conv.bias", self.spatial_bias, (E,)),
        ]
        items += [(f"bn.{name}", getattr(self.bn, name), (E,)) for name in ("weight", "bias", "running_mean", "running_var")]
        items += [("projection.weight", self.projection_weight, (E, E, 1, 1)), ("projection.bias", self.projection_bias, (E,))]
        for i, block in enumerate(self.blocks):
            items += block.layout(f"blocks.{i}")
        items += [("classifier.weight", self.classifier_weight, (self.n_outputs, self.n_tokens * E)),
                  ("classifier.bias", self.classifier_bias, (self.n_outputs,))]
        return items

    def _counters(self):
        return [("bn.num_batches_tracked", self.bn.num_batches_tracked)]


class _PackedEncoderBlock(nn.Module):
    """K EncoderBlocks on tokens (batch, K, n_tokens, E); every weight has the members first."""

    def __init__(self, K: int, E: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        shapes = dict(norm1_weight=(K, E), norm1_bias=(K, E), qkv_weight=(K, 3 * E, E), qkv_bias=(K, 3 * E),
                      out_weight=(K, E, E), out_bias=(K, E), norm2_weight=(K, E), norm2_bias=(K, E),
                      ff1_weight=(K, 4 * E, E), ff1_bias=(K, 4 * E), ff2_weight=(K, E, 4 * E), ff2_bias=(K, E))
        for name, shape in shapes.items():
            setattr(self, name, nn.Parameter(torch.empty(shape)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, K, T, E = x.shape
        h = _layer_norm(x, self.norm1_weight, self.norm1_bias)
        qkv = _linear(h, self.qkv_weight, self.qkv_bias).view(B, K, T, 3, self.heads, -1)
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5)  # each (batch, K, heads, T, head_dim)
        h = attention(q, k, v, self.p if self.training else 0.0, E).transpose(2, 3).reshape(B, K, T, E)
        x = x + self.drop(_linear(h, self.out_weight, self.out_bias))
        h = _layer_norm(x, self.norm2_weight, self.norm2_bias)
        h = self.drop(F.gelu(_linear(h, self.ff1_weight, self.ff1_bias)))
        return x + self.drop(_linear(h, self.ff2_weight, self.ff2_bias))

    def layout(self, prefix: str):
        K, E = self.out_weight.shape[:2]
        items = [(f"{prefix}.norm1.weight", self.norm1_weight, (E,)), (f"{prefix}.norm1.bias", self.norm1_bias, (E,))]
        for j, name in enumerate(("queries", "keys", "values")):
            items += [(f"{prefix}.{name}.weight", self.qkv_weight.view(K, 3, E * E)[:, j], (E, E)),
                      (f"{prefix}.{name}.bias", self.qkv_bias.view(K, 3, E)[:, j], (E,))]
        for name, shape in (("out", (E, E)), ("norm2", (E,)), ("ff1", (4 * E, E)), ("ff2", (E, 4 * E))):
            items += [(f"{prefix}.{name}.weight", getattr(self, f"{name}_weight"), shape),
                      (f"{prefix}.{name}.bias", getattr(self, f"{name}_bias"), shape[:1])]
        return items


def n_tokens(n_times: int, kernel_size: int, pool: int, stride: int) -> int:
    """Tokens after the valid temporal conv and the pool; at least one, or ValueError."""
    T1 = n_times - kernel_size + 1
    if T1 < pool:
        raise ValueError(f"n_times={n_times} leaves {T1} steps after the temporal conv, fewer than the pool ({pool})")
    return (T1 - pool) // stride + 1


def attention(q: Tensor, k: Tensor, v: Tensor, dropout_p: float, emb_size: int) -> Tensor:
    """Their attention: softmax(q k^T / sqrt(emb_size)), dropout on the weights, times v."""
    return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, scale=1 / math.sqrt(emb_size))


def _linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Per-member linear layer: x (batch, K, T, n_in), weight (K, n_out, n_in), bias (K, n_out)."""
    return torch.einsum("bkti,koi->bkto", x, weight) + bias[:, None]


def _layer_norm(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return F.layer_norm(x, x.shape[-1:]) * weight[:, None] + bias[:, None]
