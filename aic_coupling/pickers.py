"""
The building blocks of the coupling tests: an STA/LTA trigger, the AIC onset picker and its
multi-scale likelihood extension, and RECOVAR scores of 30 s windows, with a coarse onset from RECOVAR's latent changepoint.

All functions take sample indexes into one padded trace of shape (samples, 3), channels
ordered E, N, Z as in STEAD.
"""
import os
from pathlib import Path

import numpy as np
from obspy.signal.trigger import aic_simple, recursive_sta_lta, trigger_onset
from scipy.signal import butter, sosfilt, sosfiltfilt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

Z = 2                      # vertical component index (E, N, Z)
MODEL_WINDOW = 3000        # samples RECOVAR sees
REPO = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO / "models" / "representation_cross_covariances.h5"


# --------------------------------------------------------------------------------------
# Classical picking: STA/LTA trigger and AIC
# --------------------------------------------------------------------------------------

def picker_filter(x, sr, fmin=1.0, fmax=20.0, corners=4, zerophase=False):
    """
    Causal Butterworth bandpass as a real-time picker would use, after demeaning and a 1 s
    taper. zerophase=True runs it forwards and backwards instead: no delay, but energy
    from after the onset leaks to before it.
    """
    x = x - np.mean(x, axis=0, keepdims=True)
    n_taper = int(sr)
    taper = np.ones(len(x))
    taper[:n_taper] = 0.5 * (1 - np.cos(np.pi * np.arange(n_taper) / n_taper))
    x = x * (taper[:, None] if x.ndim == 2 else taper)
    sos = butter(corners, [fmin, fmax], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0) if zerophase else sosfilt(sos, x, axis=0)


def sta_lta(z, sr, sta_s=0.5, lta_s=10.0):
    """Recursive STA/LTA of a filtered vertical trace. The first lta_s seconds are zero."""
    return recursive_sta_lta(np.ascontiguousarray(z, dtype=np.float64), int(sta_s * sr), int(lta_s * sr))


def triggers(cf, thr_on, thr_off, i_min, i_max):
    """Trigger onsets in [i_min, i_max), each with the peak STA/LTA of its trigger."""
    out = []
    for on, off in trigger_onset(cf, thr_on, thr_off):
        if i_min <= on < i_max:
            out.append((int(on), float(cf[on:max(off, on + 1)].max())))
    return out


def aic_pick(z, i0, i1, edge=10):
    """
    Maeda's AIC onset in z[i0:i1]: the first sample of the second of the two segments
    whose variances best explain the window. `edge` samples at both ends are not considered.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(z))
    if i1 - i0 <= 2 * edge + 2:
        return None
    aic = aic_simple(z[i0:i1])
    k = edge + int(np.argmin(aic[edge:len(aic) - edge - 1]))
    return i0 + k + 1


def aic_refine(z, i0, i1, pick, half_width, edge=10):
    """
    AIC onset in z[i0:i1], searched only within half_width samples of `pick`: the AIC curve
    is that of the whole window, so both segments keep their full length.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(z))
    aic = aic_simple(z[i0:i1])
    lo = max(edge, int(pick) - i0 - 1 - half_width)
    hi = min(len(aic) - edge - 1, int(pick) - i0 - 1 + half_width + 1)
    if hi <= lo:
        return pick
    return i0 + lo + int(np.argmin(aic[lo:hi])) + 1


# --------------------------------------------------------------------------------------
# Multi-scale likelihood picker: AIC on blocks of consecutive samples
# --------------------------------------------------------------------------------------

SCALES = (1, 2, 4, 8)      # samples per block: a 1-channel trace becomes 1, 2, 4, 8 channels


def blocks(x, f):
    """(n, c) -> (n // f, f * c): every f consecutive samples of all channels as one vector."""
    n = (len(x) // f) * f
    return x[:n].reshape(n // f, f * x.shape[1])


def gaussian_split_curves(seq, min_segment, shrinkage=1e-2, min_rise=1.0):
    """
    For every split k in [min_segment, T - min_segment], Gaussians are fitted to seq[:k]
    (left) and seq[k:] (right). Returns the splits; the log-likelihood of this two-Gaussian
    model, -(n_l log|S_l| + n_r log|S_r|) / 2 up to a constant (-2x it is the multichannel
    AIC; with one channel, Maeda's AIC); the divergences KL(left || right) and
    KL(right || left), kept for the comparison in compare_pickers; and whether the energy
    rises at the split: mean energy in the min_segment blocks after it at least min_rise
    times that in the min_segment blocks before it. Local, because a segment holding an earlier event's coda
    can carry more energy on average than a later, smaller onset.

    Each covariance is shrunk towards a multiple of the identity, S + shrinkage * tr(S)/d * I,
    which keeps short segments invertible and the result scale invariant.
    """
    T, d = seq.shape
    ks = np.arange(min_segment, T - min_segment + 1)
    cs = np.concatenate([np.zeros((1, d)), np.cumsum(seq, axis=0)])
    co = np.concatenate([np.zeros((1, d, d)), np.cumsum(seq[:, :, None] * seq[:, None, :], axis=0)])

    n_l, n_r = ks[:, None], (T - ks)[:, None]
    mu_l, mu_r = cs[ks] / n_l, (cs[T] - cs[ks]) / n_r
    s_l = co[ks] / n_l[:, :, None] - mu_l[:, :, None] * mu_l[:, None, :]
    s_r = (co[T] - co[ks]) / n_r[:, :, None] - mu_r[:, :, None] * mu_r[:, None, :]
    energy = np.concatenate([[0.0], np.cumsum(np.sum(seq ** 2, axis=1))])
    rising = (energy[ks + min_segment] - energy[ks]) > min_rise * (energy[ks] - energy[ks - min_segment])
    eye = np.eye(d)[None]
    s_l = s_l + shrinkage * (np.trace(s_l, axis1=1, axis2=2) / d)[:, None, None] * eye
    s_r = s_r + shrinkage * (np.trace(s_r, axis1=1, axis2=2) / d)[:, None, None] * eye

    logdet_l = np.linalg.slogdet(s_l)[1]
    logdet_r = np.linalg.slogdet(s_r)[1]
    loglik = -0.5 * (ks * logdet_l + (T - ks) * logdet_r)

    inv_l, inv_r = np.linalg.inv(s_l), np.linalg.inv(s_r)
    diff = mu_r - mu_l

    def kl(s_p, inv_q, logdet_p, logdet_q):
        trace = np.einsum("kij,kji->k", inv_q, s_p)
        mahalanobis = np.einsum("ki,kij,kj->k", diff, inv_q, diff)
        return 0.5 * (trace + mahalanobis - d + logdet_q - logdet_p)

    return ks, loglik, kl(s_l, inv_r, logdet_l, logdet_r), kl(s_r, inv_l, logdet_r, logdet_l), rising


def multiscale_pick_probability(x, sr, scales=SCALES, combine="mean", min_segment_s=0.5,
                                shrinkage=1e-2, criterion="loglik", direction="rl", all_offsets=False,
                                onset_only=False, min_rise=2.0):
    """
    Pick probability over the samples of x (n, c). At each scale f, x is reshaped into
    blocks of f consecutive samples, and every block boundary is scored by the likelihood of
    one Gaussian before it and another after it; the scores become probabilities over the
    boundaries (Akaike weights, exp(loglik - max)), mapped onto the sample grid. The scales
    are combined by their mean, or by their product ("product": all scales must agree).

    criterion "kl" scores boundaries by the KL divergence between the two Gaussians instead
    (direction "lr": KL(left || right), "rl": KL(right || left), "sym": their sum), normalized
    to sum to 1; "kl_weighted" multiplies that KL by n_l n_r / (n_l + n_r). These are kept
    to reproduce compare_pickers; the likelihood picks better.

    Block boundaries fall every f samples, so at scale f the onset is placed on that grid.
    all_offsets=True evaluates every alignment of the grid (blocks starting at samples
    0..f-1) and averages their probabilities, so the onset can fall on any sample.

    onset_only=True considers only splits where the energy rises, by at least min_rise from the
    0.5 s before to the 0.5 s after (one-sided AIC): the likelihood alone also rewards a coda
    dying away, which is a change but not an onset. Returns None when no split rises.
    Returns (n,) probabilities; entry j is the probability that the onset is sample j.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x / (np.std(x) + 1e-30)
    n = len(x)
    grid = np.arange(n)
    probabilities = []
    for f in scales:
        curves = []
        for offset in (range(f) if all_offsets else (0,)):
            seq = blocks(x[offset:], f)
            T, d = seq.shape
            m = max(int(np.ceil(min_segment_s * sr / f)), d + 2)
            if 2 * m >= T:
                continue
            ks, loglik, lr, rl, rising = gaussian_split_curves(seq, m, shrinkage,
                                                               min_rise if onset_only else 1.0)
            if onset_only:
                if not rising.any():
                    continue
                loglik = np.where(rising, loglik, -np.inf)
                lr, rl = np.where(rising, lr, 0.0), np.where(rising, rl, 0.0)
            if criterion == "loglik":
                score = np.exp(loglik - loglik.max())
            else:
                score = np.maximum({"lr": lr, "rl": rl, "sym": lr + rl}[direction], 0.0)
                if criterion == "kl_weighted":
                    score = score * ks * (T - ks) / T
            if all_offsets:
                # Each alignment's probability stays on its own boundaries.
                curve = np.zeros(n)
                curve[ks * f + offset] = score
            else:
                curve = np.interp(grid, ks * f, score, left=0.0, right=0.0)
            if curve.sum() > 0:
                curves.append(curve / curve.sum())
        if curves:
            probabilities.append(np.mean(curves, axis=0))
    if not probabilities:
        return None
    probabilities = np.stack(probabilities)
    if combine == "mean":
        out = probabilities.mean(axis=0)
    else:
        out = np.exp(np.mean(np.log(probabilities + 1e-300), axis=0))
    return out / out.sum()


def multiscale_pick(x, i0, i1, sr, refine_s=2.0, **kwargs):
    """
    Onset in x[i0:i1] (x: (n, c)) with the highest multi-scale pick probability.

    With onset_only=True the onset found in the whole window is then refined in a window of
    +-refine_s around it: the two-segment model assumes each side is stationary, which a
    segment holding an earlier event's decaying coda is not.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(x))
    prob = multiscale_pick_probability(x[i0:i1], sr, **kwargs)
    if prob is None:
        return None
    pick = i0 + int(np.argmax(prob))
    if kwargs.get("onset_only") and refine_s:
        r0, r1 = max(pick - int(refine_s * sr), i0), min(pick + int(refine_s * sr), i1)
        prob = multiscale_pick_probability(x[r0:r1], sr, **kwargs)
        if prob is not None:
            pick = r0 + int(np.argmax(prob))
    return pick


# --------------------------------------------------------------------------------------
# RECOVAR
# --------------------------------------------------------------------------------------

def recovar_preprocess(x, starts, sr, fmin=1.0, fmax=20.0, window=MODEL_WINDOW):
    """
    Model windows of `window` samples starting at `starts`, preprocessed as in training: the
    whole trace is bandpassed by zeroing its Fourier coefficients outside [fmin, fmax], then
    each window is cropped, demeaned and normalized per channel. Returns (len(starts), window, 3).
    """
    freqs = np.fft.fftfreq(len(x), 1.0 / sr)
    xw = np.fft.fft(x - x.mean(axis=0), axis=0)
    xw[(np.abs(freqs) < fmin) | (np.abs(freqs) > fmax), :] = 0
    xf = np.real(np.fft.ifft(xw, axis=0))
    w = np.stack([xf[s:s + window] for s in starts]).astype(np.float32)
    w = w - w.mean(axis=1, keepdims=True)
    return w / (1e-37 + np.sqrt(np.sum(np.square(w), axis=1, keepdims=True)))


class Recovar:
    """The pretrained RECOVAR ensemble: window scores and coarse onsets."""

    def __init__(self, weights=DEFAULT_WEIGHTS, batch_size=256):
        from recovar import RepresentationLearningMultipleAutoencoder
        self.model = RepresentationLearningMultipleAutoencoder(name="rep_learning_autoencoder_ensemble")
        self.model.compile()
        self.model(np.zeros((1, MODEL_WINDOW, 3), dtype=np.float32))
        self.model.load_weights(str(weights))
        self.batch_size = batch_size

    def __call__(self, windows):
        """
        Earthquake scores (n,) of preprocessed windows, and coarse onsets (n,): the latent
        changepoint of each window, in samples from its start.
        """
        from recovar import earthquake_score
        scores, onsets = [], []
        for i in range(0, len(windows), self.batch_size):
            reps = self.model.aligned_representations(windows[i:i + self.batch_size])
            scores.append(earthquake_score(reps))
            onsets.append(latent_changepoint(reps.numpy()))
        return np.concatenate(scores), np.concatenate(onsets)


def latent_changepoint(reps, min_segment=3):
    """
    The time at which the ensemble's latent sequence changes most: the boundary k that
    best splits the ensemble-mean representation into two segments with different means,
    i.e. maximizes k (T - k) / T * |mean(f[:k]) - mean(f[k:])|^2. The representations
    preserve the time axis, so this is a coarse onset (one timestep is ~0.32 s at 100 Hz).

    reps: (batch, members, timesteps, channels). Returns (batch,) sample offsets of the
    boundary from the window start.
    """
    f = reps.mean(axis=1)                                   # (batch, T, C)
    n_timesteps = f.shape[1]
    cs = np.cumsum(f, axis=1)
    total = cs[:, -1:, :]
    ks = np.arange(min_segment, n_timesteps - min_segment + 1)
    before = cs[:, ks - 1, :] / ks[None, :, None]
    after = (total - cs[:, ks - 1, :]) / (n_timesteps - ks)[None, :, None]
    gain = ks * (n_timesteps - ks) / n_timesteps * np.sum((before - after) ** 2, axis=-1)
    k = ks[np.argmax(gain, axis=1)]
    return k * MODEL_WINDOW / n_timesteps


def local_onset_pick(x, i0, i1, sr, block=8, half_window_s=1.5, min_rise=2.0, shrinkage=1e-2,
                     first=True, min_fraction=0.2):
    """
    One-sided, local AIC on blocks of `block` consecutive samples. At every split, the
    half_window_s before and after it are modelled as two Gaussians instead of one; the
    likelihood gain, n/2 (2 log|S_both| - log|S_before| - log|S_after|) for n blocks per side, is
    the onset score (the generalized likelihood ratio behind AIC, in a sliding window). Only
    splits where the energy rises by at least min_rise are onsets. With first=True the pick is
    the earliest onset whose gain is a local maximum (within half_window_s) of at least
    min_fraction of the largest: P arrives first, and an S wave is often the strongest onset.
    With first=False it is the onset with the largest gain. None when nothing rises. Every
    alignment of the block grid is evaluated, so the pick can fall on any sample.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(x))
    seg = np.asarray(x[i0:i1], dtype=np.float64)
    seg = seg / (np.std(seg) + 1e-30)
    n = int(round(half_window_s * sr / block))
    best_gain, best = -np.inf, None
    gain_at = np.full(len(seg), -np.inf)            # onset gain on the sample grid, all alignments
    for offset in range(block):
        seq = blocks(seg[offset:], block)
        T, d = seq.shape
        if T < 2 * n + 1:
            continue
        cs = np.concatenate([np.zeros((1, d)), np.cumsum(seq, axis=0)])
        co = np.concatenate([np.zeros((1, d, d)), np.cumsum(seq[:, :, None] * seq[:, None, :], axis=0)])

        def cov(a, b):
            m = (b - a)[:, None]
            mu = (cs[b] - cs[a]) / m
            s = (co[b] - co[a]) / m[:, :, None] - mu[:, :, None] * mu[:, None, :]
            return s + shrinkage * (np.trace(s, axis1=1, axis2=2) / d)[:, None, None] * np.eye(d)[None]

        ks = np.arange(n, T - n + 1)
        s_b, s_a, s_ab = cov(ks - n, ks), cov(ks, ks + n), cov(ks - n, ks + n)
        rising = np.trace(s_a, axis1=1, axis2=2) >= min_rise * np.trace(s_b, axis1=1, axis2=2)
        if not rising.any():
            continue
        gain = 0.5 * n * (2 * np.linalg.slogdet(s_ab)[1] - np.linalg.slogdet(s_b)[1] - np.linalg.slogdet(s_a)[1])
        gain = np.where(rising, gain, -np.inf)
        gain_at[offset + ks * block] = gain
        j = int(np.argmax(gain))
        if gain[j] > best_gain:
            best_gain, best = gain[j], i0 + offset + ks[j] * block
    if best is None or not first:
        return best
    # Earliest significant local maximum.
    radius = int(half_window_s * sr)
    level = min_fraction * best_gain
    for k in np.where(gain_at >= level)[0]:
        lo, hi = max(k - radius, 0), min(k + radius + 1, len(gain_at))
        if gain_at[k] >= gain_at[lo:hi].max():
            return i0 + int(k)
    return best
