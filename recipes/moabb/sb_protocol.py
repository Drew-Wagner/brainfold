"""SpeechBrain-MOABB's decoding protocol (Borra, Magosso and Ravanelli, 2024), with packed training.

Reimplements what one hyperparameter trial of SpeechBrain-MOABB
(github.com/speechbrain/benchmarks, benchmarks/MOABB) does, but trains every
fold of a trial as one PackedEEGNet. sb_search.py runs the search around it.

- Data: MOABB's paradigm preprocessing (IIR band-pass at the raw rate, epochs
  over the dataset's interval, resampling), run from raw recordings kept in
  memory, so a new band-pass costs seconds; then their crop to [tmin, tmax]
  and their channel selection, the electrodes within ``n_steps`` adjacency
  steps of Cz.
- Splits: leave-one-session-out; from each training session, 20% of each
  class's trials, equally spaced in time, are the validation set.
- Training: braindecode's EEGNet with SpeechBrain-MOABB's Xavier init, Adam
  with their triangular cyclic learning rate (base 1e-8, half cycle 5 epochs),
  their class-weighted NLL, each trial z-scored over time per channel, their
  four augmentations (step 2), and the average of the last ``avg_models``
  epochs' weights and BatchNorm statistics as the final model.
- Or schedule-free AdamW at a constant learning rate (``optimizer:
  schedule-free``): no cyclic schedule and no checkpoint averaging; BatchNorm
  statistics are recomputed on the (unaugmented) training set before every
  evaluation, so ``bn_momentum`` has no effect.

``architecture: ATCNet`` trains braindecode's ATCNet (PackedATCNet) the same way, with
SpeechBrain's init; SpeechBrain-MOABB has no ATCNet to compare with. ``architecture:
EEGConformer`` trains SpeechBrain-MOABB's own EEGConformer (brainfold's port of it,
PackedEEGConformer), not braindecode's, whose attention scale and readout differ.

Differences from SpeechBrain-MOABB, besides packing: braindecode's EEGNet
instead of theirs (same layers; max-norm through a parametrization instead of
renormalizing the weights in place, and even kernels padded to T + 1), the
validation set is evaluated only when needed (it never changed training), and
per-member random draws for the augmentations.
"""

from __future__ import annotations

import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import mne
import numpy as np
import schedulefree
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from brainfold import PackedATCNet, PackedEEGConformer, PackedEEGNet
from train import predict, recalibrate_batch_norms

warnings.filterwarnings("ignore", message=".*standard_1005.*")
warnings.filterwarnings("ignore", message=".*standard_1020.*")
warnings.filterwarnings("ignore", message=".*final_layer_with_constraint.*")
mne.set_log_level("ERROR")


# ---- data -------------------------------------------------------------------------------------------

def load_dataset(name, kwargs=None):
    """A MOABB dataset by class name (``BNCI2014_001``), or ours as ``module:Class`` (``bciciv1:BCICIV1``)."""
    import importlib

    import moabb.datasets

    module, _, cls = name.rpartition(":")
    return getattr(importlib.import_module(module) if module else moabb.datasets, cls)(**(kwargs or {}))


class Recordings:
    """A MOABB dataset's raw recordings, kept in memory, preprocessed as MOABB's paradigm would.

    ``trials(fmin, fmax)`` equals ``MotorImagery(n_classes, fmin=fmin, fmax=fmax,
    resample=sample_rate).get_data(dataset)`` (SpeechBrain-MOABB's prepare.py) without
    reloading the files; its last few results are cached.
    """

    def __init__(self, dataset, n_classes, sample_rate, subjects=None, threads=8, dataset_kwargs=None):
        self.dataset = load_dataset(dataset, dataset_kwargs)
        self.subjects = subjects or self.dataset.subject_list
        self.n_classes, self.sample_rate, self.threads = n_classes, sample_rate, threads
        self.raws = self.dataset.get_data(self.subjects)
        first = next(iter(next(iter(self.raws.values())).values())).values()
        self.info = next(iter(first)).copy().pick("eeg").info
        self._cache = {}

    def trials(self, fmin, fmax):
        """Trials (n, n_chans, n_times) float32, labels from 0, subjects and sessions."""
        key = (fmin, fmax)
        if key not in self._cache:
            from moabb.paradigms import MotorImagery

            paradigm = MotorImagery(n_classes=self.n_classes, fmin=fmin, fmax=fmax, channels=None,
                                    resample=self.sample_rate)
            pipeline = paradigm.make_process_pipelines(self.dataset)[0]
            to_labels = paradigm.make_labels_pipeline(self.dataset)
            runs = [(subject, session, raw) for subject, sessions in self.raws.items()
                    for session, by_run in sessions.items() for raw in by_run.values()]
            with ThreadPoolExecutor(self.threads) as pool:  # MNE's filtering releases the GIL
                outputs = list(pool.map(lambda run: pipeline.transform(run[2].copy()), runs))
            X, labels, subjects, sessions = [], [], [], []
            for (subject, session, _), out in zip(runs, outputs):
                if out is None:  # no selected event in this run
                    continue
                X.append(out["X"].astype(np.float32))
                labels.append(to_labels.transform(out["events"]))
                subjects += [subject] * len(out["X"])
                sessions += [session] * len(out["X"])
            # SpeechBrain-MOABB's labels: the event codes, from 0
            codes = np.array([self.dataset.event_id[label] for label in np.concatenate(labels)])
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (np.concatenate(X), codes - codes.min(), np.array(subjects), np.array(sessions))
        return self._cache[key]

    def channels(self, n_steps, seed_nodes=("Cz",)):
        """Indices of the electrodes SpeechBrain-MOABB keeps with ``n_steps_channel_selection``."""
        adjacency, names = mne.channels.find_ch_adjacency(self.info, ch_type="eeg")
        adjacency = adjacency.toarray()
        names = list(names)
        selected, nodes = [], list(seed_nodes)
        for _ in range(n_steps):  # their get_neighbour_channels
            linked = []
            for node in nodes:
                linked += [names[i] for i in np.flatnonzero(adjacency[names.index(node)] > 0)]
            nodes = linked
            selected += linked
        selected = set(selected)
        return np.array([i for i, name in enumerate(self.info.ch_names) if name in selected])

    def interval(self):
        """The dataset's trial interval, from 0 (SpeechBrain-MOABB's ``interval``)."""
        return list(np.array(self.dataset.interval) - np.min(self.dataset.interval))


def crop(X, sample_rate, interval_in, tmin, tmax):
    """SpeechBrain-MOABB's crop_signals: nearest samples to tmin (included) and tmax (excluded)."""
    if [tmin, tmax] == list(interval_in):
        return X
    time = np.arange(interval_in[0], interval_in[1], 1 / sample_rate)
    return X[..., np.argmin(np.abs(time - tmin)):np.argmin(np.abs(time - tmax))]


def leave_one_session_out(y, subjects, sessions, valid_ratio):
    """(name, train, valid, test) indices per subject and held-out session, as LeaveOneSessionOut."""
    folds = []
    for subject in sorted(set(subjects.tolist())):
        names = np.unique(sessions[subjects == subject])
        for test_session in names:
            train, valid = [], []
            for session in names[names != test_session]:
                idx = np.flatnonzero((subjects == subject) & (sessions == session))
                for c in range(y[idx].max() + 1):  # per class, equally spaced through the session
                    of_class = idx[y[idx] == c]
                    picks = np.floor(np.linspace(0, len(of_class) - 1, round(valid_ratio * len(of_class)))).astype(int)
                    valid.extend(of_class[picks])
                train.extend(idx)
            valid = np.array(valid)
            train = np.setdiff1d(np.array(train), valid)
            test = np.flatnonzero((subjects == subject) & (sessions == test_session))
            folds.append((f"sub{subject:02d}_test-{test_session}", train, valid, test))
    return folds


def nested_folds(subjects, sessions, held_out, n_inner):
    """Per subject, the outer fold testing on its ``held_out``-th session, with inner folds over the others.

    Returns (name, train, test, inner) per subject, inner being (train, valid) pairs:
    each training session is cut into ``n_inner`` contiguous blocks in time (whole
    runs when they divide evenly, as BNCI2014001's 6 runs into 3), and inner fold j
    validates on block j of every training session. The outer test session is in
    none of them.
    """
    folds = []
    for subject in sorted(set(subjects.tolist())):
        names = np.unique(sessions[subjects == subject])
        test_session = names[held_out]
        blocks = [np.array_split(np.flatnonzero((subjects == subject) & (sessions == session)), n_inner)
                  for session in names[names != test_session]]
        train = np.sort(np.concatenate([b for session in blocks for b in session]))
        inner = []
        for j in range(n_inner):
            valid = np.concatenate([session[j] for session in blocks])
            inner.append((np.setdiff1d(train, valid), valid))
        test = np.flatnonzero((subjects == subject) & (sessions == test_session))
        folds.append((f"sub{subject:02d}_test-{test_session}", train, test, inner))
    return folds


def standardize(x, eps=1e-6):
    """SpeechBrain's mean_std_norm over time (the last dim), per trial and channel."""
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + eps)


# ---- augmentation -----------------------------------------------------------------------------------

def augment(x, max_num_segments, amp_delta, min_shift, max_shift, snr_low, snr_high):
    """SpeechBrain-MOABB's four augmentations of a packed batch x (batch, K, C, T), unnormalized.

    As their Augmenter (parallel, fixed batch size, 4 of 4 augmentations, shuffled):
    the batch is cut into 4 contiguous chunks, and each member applies its own random
    order of CutCat, RandAmp, RandomShift and white-noise AddNoise to them, one per
    chunk. Draws that SpeechBrain makes once per call (CutCat's segment count,
    RandomShift's shift) are made once per member.
    """
    B, K, C, T = x.shape
    device = x.device
    bounds = torch.linspace(0, B, 5).to(torch.int).tolist()
    chunk = torch.repeat_interleave(torch.arange(4), torch.tensor(bounds).diff()).to(device)  # (B,)
    order = torch.stack([torch.randperm(4) for _ in range(K)]).to(device)  # (K, 4): member k, chunk j -> aug
    which = order[:, chunk].T  # (B, K)

    # CutCat: every other segment from the previous example of the same chunk (torch.roll within it)
    position = torch.arange(B)
    start = torch.tensor(bounds[:-1])[chunk.cpu()]
    length = torch.tensor(bounds).diff()[chunk.cpu()]
    previous = (start + (position - start - 1) % length).to(device)
    n_segments = torch.randint(2, max_num_segments + 1, (K,), device=device)
    t = torch.arange(T, device=device)
    # torch.linspace(0, T, n + 1, dtype=int)'s cuts; segment i covers [cut_i, cut_{i+1})
    segment = torch.stack([torch.bucketize(t, torch.linspace(0, T, n + 1).to(torch.int).to(device), right=True) - 1
                           for n in range(max_num_segments + 1)])  # (n + 1, T), row n for n segments
    odd = (segment[n_segments] % 2 == 1)  # (K, T)
    single = (length == 1).to(device)  # SpeechBrain skips CutCat for one example
    cutcat = torch.where(odd[None, :, None, :] & ~single[:, None, None, None], x[previous], x)

    # RandAmp: divide by the peak over time, scale by U(1 - delta, 1 + delta) per example
    amp = torch.empty(B, K, 1, 1, device=device).uniform_(1 - amp_delta, 1 + amp_delta)
    randamp = x / x.abs().amax(-1, keepdim=True) * amp

    # RandomShift: roll in time by one integer shift per member
    shift = torch.randint(min_shift, max_shift + 1, (K,), device=device)
    shifted = x.gather(-1, ((t - shift[:, None]) % T)[None, :, None].expand(B, K, C, T))

    # AddNoise (white): mix to an SNR of U(snr_low, snr_high) dB per example, by RMS per channel
    rms = x.pow(2).mean(-1, keepdim=True).sqrt()
    snr = torch.empty(B, K, 1, 1, device=device).uniform_(snr_low, snr_high)
    factor = 1 / (10 ** (snr / 20) + 1)
    noise = torch.randn_like(x)
    noise = noise * (factor * rms / (noise.pow(2).mean(-1, keepdim=True).sqrt() + 1e-14))
    noisy = x * (1 - factor) + noise

    out = cutcat
    for a, result in ((1, randamp), (2, shifted), (3, noisy)):
        out = torch.where((which == a)[:, :, None, None], result, out)
    return out


# ---- EEG augmentation: braindecode.augmentation's transforms on packed batches -----------------------

_MASK32 = 0xFFFFFFFF


def _hash32(x):
    """Chris Wellons' lowbias32 hash, on int64 tensors of 32-bit values (the products wrap modulo 2^64)."""
    x = x & _MASK32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _MASK32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _MASK32
    return x ^ (x >> 16)


def member_uniform(seeds, step, stream, shape, device):
    """U[0, 1) draws (shape[0], K, *shape[1:]), float64, for the K members of a pack.

    Member k's draws are a hash of (seeds[k], step, stream) and their position in
    ``shape``, so a member gets the same numbers in any pack, or alone; and one
    kernel draws for every member, where K generators would take K launches.
    """
    seeds = torch.as_tensor(seeds, device=device, dtype=torch.int64)
    key = _hash32(_hash32(_hash32(seeds) + step) + stream)
    n = torch.arange(math.prod(shape), device=device).reshape(shape[0], 1, *shape[1:])
    bits = _hash32(key.reshape(1, -1, *[1] * (len(shape) - 1)) ^ _hash32(n))
    return bits.double() / 2**32


def _member_normal(seeds, step, stream, shape, device):
    u1, u2 = (member_uniform(seeds, step, stream + i, shape, device) for i in (0, 1))
    return torch.sqrt(-2 * torch.log1p(-u1)) * torch.cos(2 * math.pi * u2)


def _member_gamma(seeds, step, stream, shape, a, device, rounds=8):
    """Gamma(a, 1) draws by Marsaglia and Tsang's method, with ``rounds`` tries (each accepted with p > 0.95)."""
    boost = a < 1  # Gamma(a) = Gamma(a + 1) U^(1 / a)
    d = a + boost - 1 / 3
    c = 1 / math.sqrt(9 * d)
    out = accepted = None
    for r in range(rounds):
        x = _member_normal(seeds, step, stream + 3 * r, shape, device)
        u = member_uniform(seeds, step, stream + 3 * r + 2, shape, device)
        v = (1 + c * x) ** 3
        ok = (v > 0) & (torch.log1p(-u) < 0.5 * x**2 + d - d * v + d * torch.log(v.clamp_min(1e-300)))
        g = d * v
        if out is None:
            out, accepted = g, ok
        else:
            out = torch.where(~accepted & ok, g, out)
            accepted = accepted | ok
    if boost:
        out = out * (1 - member_uniform(seeds, step, stream + 3 * rounds, shape, device)) ** (1 / a)
    return out


# the draws of each transform (any distinct integers)
_APPLY, _FT, _SHIFT, _BANDSTOP, _MASK, _DROPOUT, _MIX_PERM, _MIX_LAM = (1000 * i for i in range(1, 9))


def eeg_augment(x, seeds, step, sample_rate, time_reverse_p=0.0, sign_flip_p=0.0, ft_surrogate_p=0.0,
                ft_surrogate_phase=1.0, frequency_shift_p=0.0, frequency_shift_hz=2.0, bandstop_p=0.0,
                bandstop_hz=1.0, time_mask_p=0.0, time_mask_s=1.0, channels_dropout_p=0.0, channels_dropout_drop=0.2):
    """braindecode.augmentation's transforms on a packed batch x (batch, K, C, T), in this order.

    Each ``*_p`` is a transform's probability of applying to an example (braindecode's
    ``probability``), drawn per example and member; the other arguments are their
    magnitudes. Every draw is member k's own (``member_uniform`` with ``seeds[k]`` and
    the optimizer step), so a member is augmented exactly as it would be alone.

    - TimeReverse.
    - FTSurrogate(phase_noise_magnitude=ft_surrogate_phase, channel_indep=False) and
      BandstopFilter(bandwidth=bandstop_hz), one multiplication of the spectrum: the
      band's centre is U(1 + bw/2, fs/2 - 1 - bw/2) Hz as braindecode's, but its FFT bins
      are zeroed instead of MNE's FIR notch filter (which runs on the CPU, one example
      at a time).
    - FrequencyShift(max_delta_freq=frequency_shift_hz): one shift per example, of
      U(-max, max) Hz, via the analytic signal, as braindecode.
    - SignFlip, SmoothTimeMask(mask_len_samples=round(time_mask_s * sample_rate)) and
      ChannelsDropout(p_drop=channels_dropout_drop), one multiplication by their masks.

    The transforms are linear, so this order only matters through the draws.
    """
    B, K, C, T = x.shape
    device = x.device
    stream = iter(range(_APPLY, _APPLY + 100))

    def applied(p):  # (B, K, 1, 1): whether each example and member gets a transform
        return member_uniform(seeds, step, next(stream), (B, 1, 1), device) < p

    if time_reverse_p > 0:
        x = torch.where(applied(time_reverse_p), x.flip(-1), x)
    spectrum = None  # FTSurrogate's and BandstopFilter's factors, (B, K, 1, T // 2 + 1)
    if ft_surrogate_p > 0:
        n_random = (T - 1) // 2  # positive frequencies but the Nyquist one; it and the mean keep their phase
        phase = member_uniform(seeds, step, _FT, (B, 1, n_random), device)
        rotation = torch.where(applied(ft_surrogate_p), torch.exp(2j * math.pi * ft_surrogate_phase * phase), 1)
        ones = torch.ones(B, K, 1, 1, dtype=rotation.dtype, device=device)
        spectrum = torch.cat([ones, rotation, ones.expand(B, K, 1, T // 2 + 1 - n_random - 1)], -1)
    if bandstop_p > 0 and bandstop_hz > 0:
        u = member_uniform(seeds, step, _BANDSTOP, (B, 1, 1), device)
        centre = 1 + bandstop_hz / 2 + u * (sample_rate / 2 - 2 - bandstop_hz)
        freqs = torch.fft.rfftfreq(T, 1 / sample_rate, device=device, dtype=torch.float64)
        keep = torch.where(applied(bandstop_p), ((freqs - centre).abs() > bandstop_hz / 2).double(), 1.0)
        spectrum = keep if spectrum is None else spectrum * keep
    if spectrum is not None:
        f = torch.fft.rfft(x, dim=-1)
        x = torch.fft.irfft(f * spectrum.to(f.dtype), n=T, dim=-1)
    if frequency_shift_p > 0:
        delta = (2 * member_uniform(seeds, step, _SHIFT, (B,), device) - 1) * frequency_shift_hz
        x = torch.where(applied(frequency_shift_p), _frequency_shift(x, sample_rate, delta.to(x.dtype)), x)
    mask = None  # SignFlip's, SmoothTimeMask's and ChannelsDropout's, multiplied
    if sign_flip_p > 0:
        mask = torch.where(applied(sign_flip_p), -1.0, 1.0)
    if time_mask_p > 0:
        length = round(time_mask_s * sample_rate)
        start = member_uniform(seeds, step, _MASK, (B, 1, 1), device) * (T - length)
        t = torch.arange(T, device=device, dtype=torch.float64)
        s = 1000 / T
        smooth = torch.sigmoid(s * -(t - start)) + torch.sigmoid(s * (t - start - length))
        smooth = torch.where(applied(time_mask_p), smooth, 1.0)
        mask = smooth if mask is None else mask * smooth
    if channels_dropout_p > 0:
        u = member_uniform(seeds, step, _DROPOUT, (B, C), device)
        dropped = torch.sigmoid(1000 * (u - channels_dropout_drop))[..., None]  # braindecode's soft 0/1 mask
        dropped = torch.where(applied(channels_dropout_p), dropped, 1.0)
        mask = dropped if mask is None else mask * dropped
    if mask is not None:
        x = x * mask.to(x.dtype)
    return x


def _frequency_shift(x, sample_rate, delta):
    """braindecode's _frequency_shift with one shift per example and member: x (B, K, C, T), delta (B, K)."""
    T = x.shape[-1]
    n = 2 ** int(np.ceil(np.log2(T)))
    f = torch.fft.fft(F.pad(x, (0, n - T)), dim=-1)
    h = torch.zeros(n, device=x.device, dtype=x.dtype)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1 : n // 2] = 2
    else:
        h[1 : (n + 1) // 2] = 2
    analytic = torch.fft.ifft(f * h, dim=-1)
    t = torch.arange(n, device=x.device, dtype=x.dtype) / sample_rate
    return (analytic * torch.exp(2j * math.pi * delta[..., None, None] * t))[..., :T].real


def mixup_draws(seeds, step, B, K, p, alpha, device):
    """Mixup (Zhang et al., 2018), per member: each example is mixed, with probability p, with
    the example at a random permutation of the batch, by lam ~ Beta(alpha, alpha) (braindecode's
    Mixup with beta_per_sample=True); the others keep lam = 1. Returns (perm, lam), both (B, K)."""
    perm = member_uniform(seeds, step, _MIX_PERM, (B,), device).argsort(0)
    g1 = _member_gamma(seeds, step, _MIX_LAM, (B,), alpha, device)
    g2 = _member_gamma(seeds, step, _MIX_LAM + 100, (B,), alpha, device)
    mixed = member_uniform(seeds, step, _MIX_LAM + 200, (B,), device) < p
    return perm, torch.where(mixed, g1 / (g1 + g2), torch.ones_like(g1))


# ---- class-preserving recombination of motor-imagery trials --------------------------------------
# Both make new trials of a class from pieces of other trials of the same class, from the
# member's own training set: segments in time (Lotte, 2015, "segmentation and recombination",
# as EEG Conformer's S&R, Song et al., 2023), or hemispheres (Pei et al., 2021, BAR).

_SEGMENTS, _HEMISPHERES = 9000, 9500


class SameClassDonors:
    """Draws, for each example of a packed batch, a random training trial of its member with the same label.

    ``train_idx`` (K, n_train) are the members' training trials, ``y`` all labels. A
    member's donors come only from its own training set, so no validation or test
    trial is ever mixed in, and the draws are member_uniform's (the same in any pack).
    """

    def __init__(self, train_idx, y):
        labels = y[train_idx]  # (K, n)
        order = labels.argsort(dim=1, stable=True)
        self.sorted = train_idx.gather(1, order)  # each member's trials, grouped by class
        n_classes = int(y.max()) + 1
        self.count = F.one_hot(labels, n_classes).sum(1)  # (K, n_classes)
        self.start = self.count.cumsum(1) - self.count
        self.y = y

    def __call__(self, idx, seeds, step, stream):
        """Donor trial indices (B, K) for the trials ``idx`` (B, K)."""
        B, K = idx.shape
        c = self.y[idx]  # (B, K)
        members = torch.arange(K, device=idx.device).expand(B, K)
        count, start = self.count[members, c], self.start[members, c]
        u = member_uniform(seeds, step, stream, (B,), idx.device)
        pos = start + (u * count).long().clamp_max(count - 1)
        return self.sorted[members, pos]


def segment_recombine(x, Xn, idx, donors, seeds, step, p, n_segments):
    """With probability p per example, each of ``n_segments`` equal segments in time from its own random
    same-class donor (Lotte's S&R). x (B, K, C, T) the batch, Xn every trial, idx (B, K) the batch's trials."""
    B, K, C, T = x.shape
    applied = member_uniform(seeds, step, _SEGMENTS, (B, 1, 1), x.device) < p
    cuts = torch.linspace(0, T, n_segments + 1).round().long().tolist()
    pieces = []
    for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        donor = donors(idx, seeds, step, _SEGMENTS + 1 + j)
        pieces.append(torch.where(applied, Xn[:, :, a:b][donor].to(x.dtype), x[..., a:b]))
    return torch.cat(pieces, -1)


def hemisphere_recombine(x, Xn, idx, donors, seeds, step, p, right):
    """With probability p per example, the right hemisphere's channels from a random same-class donor
    (Pei et al.'s BAR); the left hemisphere and the midline stay the trial's own. ``right`` (C,) bool."""
    B = x.shape[0]
    applied = member_uniform(seeds, step, _HEMISPHERES, (B, 1, 1), x.device) < p
    donor = Xn[donors(idx, seeds, step, _HEMISPHERES + 1)].to(x.dtype)
    return torch.where(applied & right[:, None], donor, x)


def hemispheres(ch_names):
    """(C,) bool: the 10-20 electrodes on the right (even numbers); odd numbers are left, 'z' the midline."""
    side = []
    for name in ch_names:
        digits = "".join(ch for ch in name if ch.isdigit())
        side.append(bool(digits) and int(digits) % 2 == 0)
    return torch.tensor(side)


# ---- model ------------------------------------------------------------------------------------------

def eegnet_kwargs(hp, n_chans, n_outputs, n_times):
    """braindecode EEGNet arguments for SpeechBrain-MOABB's EEGNet hyperparameters."""
    F1, D = hp["cnn_temporal_kernels"], hp["cnn_spatial_depth_multiplier"]
    ratio = hp["cnn_septemporal_point_kernels_ratio_"] / 4
    pool1 = hp.get("cnn_spatial_pool", 4)
    return dict(
        n_chans=n_chans, n_outputs=n_outputs, n_times=n_times,
        F1=F1, D=D, F2=math.ceil(ratio * F1 * D + 1), kernel_length=hp["cnn_temporal_kernelsize"],
        depthwise_kernel_length=round(hp["cnn_septemporal_kernelsize_"] * hp.get("max_cnn_spatial_pool", 4) / pool1),
        pool1_kernel_size=pool1, pool2_kernel_size=hp["cnn_septemporal_pool"],
        conv_spatial_max_norm=hp.get("cnn_spatial_max_norm", 1.0), final_layer_with_constraint=True,
        norm_rate=hp.get("dense_max_norm", 0.25), drop_prob=hp["dropout"],
        batch_norm_momentum=hp.get("bn_momentum", 0.01), batch_norm_eps=1e-5,  # SpeechBrain's BatchNorm eps
    )


def atcnet_kwargs(hp, n_chans, n_outputs, n_times, sfreq):
    """braindecode ATCNet arguments: hp's ATCNet arguments by name, and ``dropout`` for the conv block and TCN.

    Kernel lengths and pools are in samples at ``sfreq``. Like braindecode's ATCNet,
    the model shrinks its kernels, pools and windows for inputs too short for them.
    """
    from brainfold.atcnet import ATCNET_ARGS

    kwargs = {name: hp[name] for name in ATCNET_ARGS if name in hp}
    kwargs.update(conv_block_dropout=hp["dropout"], tcn_drop_prob=hp["dropout"])
    return dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **kwargs)


def eegconformer_kwargs(hp, n_chans, n_outputs, n_times):
    """EEGConformer arguments for SpeechBrain-MOABB's EEGConformer hyperparameters (their EEGConformer.yaml).

    Both convs have attn_heads * cnn_temporal_kernels_multiplier filters (the embedding size),
    pools are multiples of 4 samples, and one dropout serves the conv module and the transformer.
    """
    E = hp["attn_heads"] * hp["cnn_temporal_kernels_multiplier"]
    return dict(
        n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, cnn_temporal_kernels=E, cnn_spatial_kernels=E,
        cnn_temporal_kernelsize=hp["cnn_temporal_kernelsize"], cnn_poolsize=4 * hp["cnn_poolsize_"],
        cnn_poolstride=4 * hp["cnn_poolstride_"], cnn_dropout=hp["dropout"], attn_depth=hp["attn_depth"],
        attn_heads=hp["attn_heads"], attn_dropout=hp["dropout"], bn_momentum=hp.get("bn_momentum", 0.01),
    )


PACKED = {"EEGNet": PackedEEGNet, "ATCNet": PackedATCNet, "EEGConformer": PackedEEGConformer}


def model_kwargs(architecture, hp, n_chans, n_outputs, n_times, sfreq):
    """``build``'s model arguments for ``architecture`` (a key of PACKED) and hyperparameters ``hp``."""
    if architecture == "EEGNet":
        return eegnet_kwargs(hp, n_chans, n_outputs, n_times)
    if architecture == "ATCNet":
        return atcnet_kwargs(hp, n_chans, n_outputs, n_times, sfreq)
    if architecture == "EEGConformer":
        return eegconformer_kwargs(hp, n_chans, n_outputs, n_times)
    raise ValueError(f"unknown architecture {architecture!r}")


NORMS = (torch.nn.modules.batchnorm._NormBase, torch.nn.LayerNorm, torch.nn.GroupNorm)


def init_like_speechbrain(model):
    """MOABBBrain.init_model: Xavier-uniform weights except normalizations' (1), zero biases.

    Normalizations are told by type: braindecode's ATCNet classifier (ParametrizedMaxNormLinear)
    has "Norm" in its name but is a linear layer.
    """
    for module in model.modules():
        if torch.nn.utils.parametrize.is_parametrized(module, "weight"):  # braindecode's max-norm layers
            weight = module.parametrizations.weight.original
        else:
            weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        with torch.no_grad():
            if isinstance(weight, torch.Tensor):
                if isinstance(module, NORMS):
                    weight.fill_(1)
                else:
                    torch.nn.init.xavier_uniform_(weight)
            if isinstance(bias, torch.Tensor):
                bias.zero_()
    return model


def build(kwargs, seeds, device, architecture="EEGNet"):
    """A packed model whose member k is ``architecture`` (braindecode's, or brainfold's EEGConformer)
    initialized by SpeechBrain from seeds[k]."""
    packed = PACKED[architecture]
    members = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            members.append(init_like_speechbrain(packed.member_class()(**kwargs)))
    return packed.from_braindecode(members).to(device)


# ---- training ---------------------------------------------------------------------------------------

def cyclic_lr(base_lr, max_lr, step_size):
    """SpeechBrain's triangular CyclicLRScheduler, as MOABBBrain drives it.

    Returns lr(steps_done, first_of_epoch): the first step runs at the optimizer's
    lr (max_lr); after that, each step at clr(steps done), except an epoch's first,
    which the validation stage moved one iteration ahead.
    """
    def clr(iterations):
        cycle = math.floor(1 + iterations / (2 * step_size))
        x = abs(iterations / step_size - 2 * cycle + 1)
        return base_lr + (max_lr - base_lr) * max(0, 1 - x)

    def lr(steps_done, first_of_epoch):
        if steps_done == 0:
            return max_lr
        return clr(steps_done + 1) if first_of_epoch else clr(steps_done)

    return lr


def fit(model, X, Xn, y, train_idx, seeds, hp, optimizer="adam", aug=None, eval_epochs=(), on_eval=None,
        compile=False, eeg_aug=None, sample_rate=None):
    """Train every member of ``model`` as SpeechBrain-MOABB trains one fold.

    X (n, C, T) are the trials, Xn the same standardized; member k trains on
    ``train_idx[k]``, shuffled by ``seeds[k]``. ``hp`` holds number_of_epochs, lr,
    batch_size and avg_models; ``aug`` the augmentation's arguments (``augment``) or
    None. ``eeg_aug`` instead: ``eeg_augment``'s arguments, ``mixup_p`` and ``mixup_alpha``,
    ``segments_p`` and ``segments_n`` (segment_recombine), ``hemispheres_p`` and ``right``
    (hemisphere_recombine); these replace the standardized trials rather than adding
    augmented copies (as braindecode's AugmentedDataLoader), recombined first, then
    transformed, then mixed up, with every draw member k's own, from ``seeds[k]``.
    ``on_eval(epoch, model)`` is called after each epoch in ``eval_epochs``,
    with the model ready to evaluate; training then continues unchanged.
    Returns the final model and the members' mean training loss per epoch, (epochs, K).
    """
    epochs, lr, batch_size = hp["number_of_epochs"], hp["lr"], hp["batch_size"]
    K, n_train = train_idx.shape
    device = train_idx.device
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    counts = F.one_hot(y[train_idx], int(y.max()) + 1).sum(1).float()  # (K, n_classes)
    class_weights = counts.max(1, keepdim=True).values / counts  # their n_max / n_c
    members = torch.arange(K, device=device)

    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        schedule = cyclic_lr(1e-8, lr, round(5 * n_train / batch_size))
        avg_models = hp["avg_models"]
    elif optimizer == "schedule-free":
        opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, weight_decay=0)
        opt.train()
        schedule, avg_models = None, 1
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")

    # Without augmentation, every input is a standardized trial: precompute the first BatchNorm's moments
    dtype = next(model.parameters()).dtype
    trials, train_pos = train_idx.unique(return_inverse=True)
    moments = None
    if eeg_aug is not None:
        eeg_aug = dict(eeg_aug)
        mixup_p, mixup_alpha = eeg_aug.pop("mixup_p", 0.0), eeg_aug.pop("mixup_alpha", 0.2)
        segments_p, segments_n = eeg_aug.pop("segments_p", 0.0), eeg_aug.pop("segments_n", 8)
        hemispheres_p, right = eeg_aug.pop("hemispheres_p", 0.0), eeg_aug.pop("right", None)
        donors = SameClassDonors(train_idx, y) if segments_p > 0 or hemispheres_p > 0 else None
        if hemispheres_p > 0:
            right = torch.as_tensor(right, device=device)
    if aug is None and eeg_aug is None and model.uses_input_moments:
        chunks = [model.input_moments(Xn[trials[i : i + 256]].to(dtype)) for i in range(0, len(trials), 256)]
        moments = tuple(torch.cat(parts) for parts in zip(*chunks))
    forward = torch.compile(model, dynamic=False) if compile else model

    def batch_logits(rows, forward=forward, augmented=True, step=0):
        """Logits, the trials' indices (batch, K) and, with mixup, the mixed-in trials' indices and lam."""
        idx = train_idx.gather(1, rows).T  # (batch, K)
        if eeg_aug is not None and augmented:
            x = Xn[idx].to(dtype)
            if segments_p > 0:
                x = segment_recombine(x, Xn, idx, donors, seeds, step, segments_p, segments_n)
            if hemispheres_p > 0:
                x = hemisphere_recombine(x, Xn, idx, donors, seeds, step, hemispheres_p, right)
            x = eeg_augment(x, seeds, step, sample_rate, **eeg_aug)
            if mixup_p == 0:
                return forward(x), idx, None
            perm, lam = mixup_draws(seeds, step, *idx.shape, mixup_p, mixup_alpha, device)
            lam = lam.to(dtype)
            x = lam[..., None, None] * x + (1 - lam[..., None, None]) * x.gather(0, perm[..., None, None].expand_as(x))
            return forward(x), idx, (idx.gather(0, perm), lam)
        if aug is None or not augmented:
            if moments is None:
                return forward(Xn[idx].to(dtype)), idx, None
            pos = train_pos.gather(1, rows).T
            return forward(Xn[idx].to(dtype), tuple(m[pos] for m in moments)), idx, None
        x = X[idx].to(dtype)
        x = torch.cat([standardize(x), standardize(augment(x, **aug))])  # originals, then the augmented copies
        return forward(x), torch.cat([idx, idx]), None

    def recalibrate():
        positions = torch.arange(n_train, device=device).expand(K, -1)
        recalibrate_batch_norms(model, lambda: (batch_logits(positions[:, i : i + batch_size], model, False)
                                                for i in range(0, n_train, batch_size)))

    def evaluate(epoch):
        buffers = None
        if optimizer == "schedule-free":
            opt.eval()
            buffers = [b.clone() for b in model.buffers()]
            recalibrate()
        model.eval()
        on_eval(epoch, model)
        if buffers is not None:
            for b, saved in zip(model.buffers(), buffers):
                b.copy_(saved)
            opt.train()

    average = None  # running sum of the last avg_models epochs' state
    epoch_losses = torch.zeros(epochs, K, device=device)
    step = 0
    for epoch in range(epochs):
        model.train()
        order = torch.stack([torch.randperm(n_train, device=device, generator=g) for g in generators])
        for i in range(0, n_train, batch_size):
            if schedule is not None:
                for group in opt.param_groups:
                    group["lr"] = schedule(step, i == 0)
            out, idx, mix = batch_logits(order[:, i : i + batch_size], step=step)
            # their nll_loss with class weights: mean over the batch of w_y * NLL (not normalized by the weights)
            nll = F.cross_entropy(out.float().permute(0, 2, 1), y[idx], reduction="none")  # (batch, K)
            weighted = class_weights[members, y[idx]] * nll
            if mix is not None:  # mixup: lam of the loss for the trial's label, 1 - lam for the mixed-in one's
                other, lam = mix
                nll_other = F.cross_entropy(out.float().permute(0, 2, 1), y[other], reduction="none")
                weighted = lam.float() * weighted + (1 - lam.float()) * class_weights[members, y[other]] * nll_other
            losses = weighted.mean(0)
            opt.zero_grad(set_to_none=True)
            losses.sum().backward()  # each member gets exactly its own gradient
            opt.step()
            step += 1
            epoch_losses[epoch] += losses.detach() * (idx.shape[0] / (2 if aug else 1)) / n_train
        if epoch >= epochs - avg_models:
            state = [t.detach().clone().float() for t in model.state_dict().values()]
            average = state if average is None else [a + s for a, s in zip(average, state)]
        if on_eval and epoch + 1 in eval_epochs and epoch + 1 < epochs:
            evaluate(epoch + 1)

    if avg_models > 1:  # their checkpoint average, of weights and BatchNorm statistics
        with torch.no_grad():
            for t, a in zip(model.state_dict().values(), average):
                t.copy_((a / avg_models).to(t.dtype))
    if optimizer == "schedule-free":
        opt.eval()
        recalibrate()
    model.eval()
    if on_eval and epochs in eval_epochs:
        on_eval(epochs, model)
    return model, epoch_losses.cpu()


METRICS = {
    "acc": lambda labels, pred: balanced_accuracy_score(labels, pred),  # SpeechBrain-MOABB's "acc"
    "f1": lambda labels, pred: f1_score(labels, pred, average="macro"),
    "accuracy": lambda labels, pred: (labels == pred).mean(),
    "kappa": lambda labels, pred: cohen_kappa_score(labels, pred),
}


def scores(model, Xn, y, idx):
    """{metric: value} for every member, on the trials ``idx`` (K, n)."""
    pred = predict(model, Xn, idx, batch_size=256).argmax(-1).cpu().numpy()  # (n, K)
    labels = y[idx.T].cpu().numpy()
    return [{m: float(f(labels[:, k], pred[:, k])) for m, f in METRICS.items()} for k in range(idx.shape[0])]
