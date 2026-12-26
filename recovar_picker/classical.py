"""
Classical onset pickers: an STA/LTA trigger, the AIC picker, its multi-scale likelihood extension and the KL picker.

All functions take sample indexes into one padded trace of shape (samples, 3), channels
ordered E, N, Z as in STEAD.
"""
import numpy as np
from obspy.signal.trigger import aic_simple, recursive_sta_lta, trigger_onset
from scipy.signal import butter, sosfilt, sosfiltfilt

Z = 2                      # vertical component index (E, N, Z)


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


def lagged(x, lags):
    """(n, c) -> (n - lags + 1, lags * c): row j holds samples j + lags - 1, j + lags - 2, ..., j of every channel,
    the newest first. The shifted copies are cut, not rolled (no wrap-around), so the first lags - 1 samples
    have no row of their own."""
    n = len(x)
    return np.concatenate([x[lags - 1 - k:n - k] for k in range(lags)], axis=1)


def lagged_likelihood_pick(x, i0, i1, sr, lags=4, min_segment_s=0.5, shrinkage=1e-2, onset_only=False,
                           min_rise=2.0, criterion="loglik", search=None):
    """
    Onset in x[i0:i1] (x: (n, c)) from one Gaussian split of the lagged vectors: every sample with the lags - 1
    before it, on all channels (lags * c dimensions, e.g. 12 for 3 components and 4 lags), so each Gaussian
    holds the short-lag auto- and cross-covariances (the spectrum up to lags samples and the polarization) at
    the full sample rate. The split with the highest two-Gaussian log-likelihood (gaussian_split_curves) wins;
    a row is placed at its newest sample, so the onset is the newest sample of the first row after the split.
    onset_only: only splits where the energy rises by min_rise (as in multiscale_pick_probability).
    criterion "kl_lr" / "kl_rl" picks the split with the largest KL(left || right) / KL(right || left) instead;
    "kl_lr_weighted" / "kl_rl_weighted" multiply it by n_l n_r / (n_l + n_r), which discounts splits near the
    window's ends. search=(lo, hi): the curve is that of the whole window, but only onsets lo <= onset < hi
    (indices into x) compete, e.g. a neighbourhood of another picker's onset; None if none lies in the window.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(x))
    seg = np.asarray(x[i0:i1], dtype=np.float64)
    seg = seg / (np.std(seg) + 1e-30)
    seq = lagged(seg, lags)
    T, d = seq.shape
    m = max(int(np.ceil(min_segment_s * sr)), d + 2)
    if 2 * m >= T:
        return None
    ks, loglik, lr, rl, rising = gaussian_split_curves(seq, m, shrinkage, min_rise if onset_only else 1.0)
    if criterion == "loglik":
        score = loglik
    else:
        score = {"lr": lr, "rl": rl}[criterion.split("_")[1]]
        if criterion.endswith("_weighted"):
            score = score * ks * (T - ks) / T
    if onset_only:
        if not rising.any():
            return None
        score = np.where(rising, score, -np.inf)
    if search is not None:
        onsets = i0 + ks + lags - 1
        allowed = (onsets >= search[0]) & (onsets < search[1])
        if not allowed.any():
            return None
        score = np.where(allowed, score, -np.inf)
    return i0 + int(ks[np.argmax(score)]) + lags - 1


def dilated_lags(x, s, lags=4):
    """(n, c) -> (n - (lags - 1) s, lags * c): row j holds samples j + (lags - 1) s, ..., j + s, j of every channel,
    the newest first (lagged() with the lags s samples apart). Cut, not rolled."""
    n, span = len(x), (lags - 1) * s
    return np.concatenate([x[span - k * s:n - k * s] for k in range(lags)], axis=1)


def multiscale_kl_pick(x, i0, i1, sr, dilations=(1, 2, 4, 8, 16), lags=4, combine="mean", min_segment_s=0.5,
                       shrinkage=1e-2):
    """
    Multi-scale lagged KL picker. At dilation s every sample of x[i0:i1] (x: (n, c)) is paired with the samples
    s, 2s, ... (lags - 1) s before it, and every onset is scored by KL(right || left) of a two-Gaussian split of
    these rows, times n_l n_r / (n_l + n_r) (lagged_likelihood_pick's "kl_rl_weighted"; dilation 1 is that picker).
    Each dilation's curve is normalized to sum to 1 over the onsets all dilations share and the curves are combined
    by their mean or geometric mean ("product"). Larger dilations see the covariance at lower frequencies at the
    full sample rate. On INGV (Z, 7 s windows) dilations 1 ... 16 beat dilation 1 alone: 66.8% vs 62% within 0.1 s
    on 2023, chosen on 2022.
    """
    i0, i1 = max(int(i0), 0), min(int(i1), len(x))
    seg = np.asarray(x[i0:i1], dtype=np.float64)
    seg = seg / (np.std(seg) + 1e-30)
    curves = []
    for s in dilations:
        seq = dilated_lags(seg, s, lags)
        T, d = seq.shape
        m = max(int(np.ceil(min_segment_s * sr)), d + 2)
        if 2 * m >= T:
            return None
        ks, _, _, rl, _ = gaussian_split_curves(seq, m, shrinkage, 1.0)
        curves.append((ks + (lags - 1) * s, np.maximum(rl * ks * (T - ks) / T, 0.0)))
    lo, hi = max(o[0] for o, _ in curves), min(o[-1] for o, _ in curves)
    if lo > hi:
        return None
    onsets = np.arange(lo, hi + 1)
    P = np.stack([np.interp(onsets, o, c) for o, c in curves])
    P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    comb = P.mean(axis=0) if combine == "mean" else np.exp(np.mean(np.log(P + 1e-300), axis=0))
    return i0 + int(onsets[np.argmax(comb)])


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
