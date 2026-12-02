"""Train many EEGNets, ATCNets or EEG Conformers at once as one packed network."""

from .atcnet import PackedATCNet
from .eegconformer import PackedEEGConformer
from .eegnet import PackedEEGNet

__all__ = ["PackedATCNet", "PackedEEGConformer", "PackedEEGNet"]
