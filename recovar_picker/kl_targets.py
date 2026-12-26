"""
Targets for the KL-forecast student (--head klf_gauss; user's idea, 2026-12-11): the P arrival is
not always the strongest change of the signal statistics, but it announces one. The student, causal, is trained
to predict at every time t how strong the change will be within the next AHEAD samples:

    target(t) = log(1 + max of M over (t, t + AHEAD]),

with M the joint multi-scale KL picker's statistic (pickers.multiscale_kl_pick) on a sliding split:

  M(tau)  at dilation s every sample is paired with the samples s, 2s, 3s before it (4 lags); two Gaussians are
          fitted to these rows, LEFT samples before tau and RIGHT samples from tau on, covariances shrunk as in
          gaussian_split_curves; M = KL(right || left), averaged over dilations 1, 2, 4, 8, 16. Input: Z filtered
          with picker_filter (causal 1-20 Hz Butterworth), as the picker sees it at test.
  Sides   LEFT = 3.5 s (half the picker's 7 s window), RIGHT = 0.5 s (the picker's minimum segment). With 3.5 s on
          the right too, M already rises when P enters the right side, and on INGV 2022 the 1 s target reaches
          half its rise 2.3 s before P (median); with 0.5 s it does so 1.0 s before P, i.e. at P - AHEAD, and M
          peaks after P in 64% of the earthquakes (median +0.24 s; at P it is below half its later maximum in 38%).

Built for the training set by train_test_environment.picker.targets.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d

from .classical import picker_filter

DILATIONS, LAGS, SHRINK = (1, 2, 4, 8, 16), 4, 1e-2
LEFT, RIGHT, AHEAD = 350, 50, 100
Z = 2


def sliding_kl(z, dilations=DILATIONS, lags=LAGS, left=LEFT, right=RIGHT, shrink=SHRINK):
    """z (n,) -> M (n,): mean over dilations of KL(right || left) with the split at every sample; NaN where a
    side is incomplete. Scale free (the KL of two Gaussians does not change when both are rescaled)."""
    z = np.asarray(z, np.float64)
    z = z / (np.median(np.abs(z)) + 1e-30)
    n, out, cnt = len(z), np.zeros(len(z)), np.zeros(len(z))
    for s in dilations:
        span = (lags - 1) * s
        if n - span < left + right + 1:
            return np.full(n, np.nan)
        seq = np.stack([z[span - k * s:n - k * s] for k in range(lags)], 1)       # row j = sample j + span
        T, d = seq.shape
        cs = np.concatenate([np.zeros((1, d)), np.cumsum(seq, 0)])
        co = np.concatenate([np.zeros((1, d, d)), np.cumsum(seq[:, :, None] * seq[:, None, :], 0)])
        k = np.arange(left, T - right + 1)                                         # split rows
        mu_l, mu_r = (cs[k] - cs[k - left]) / left, (cs[k + right] - cs[k]) / right
        s_l = (co[k] - co[k - left]) / left - mu_l[:, :, None] * mu_l[:, None, :]
        s_r = (co[k + right] - co[k]) / right - mu_r[:, :, None] * mu_r[:, None, :]
        eye = np.eye(d)[None]
        s_l = s_l + shrink * (np.trace(s_l, axis1=1, axis2=2) / d)[:, None, None] * eye
        s_r = s_r + shrink * (np.trace(s_r, axis1=1, axis2=2) / d)[:, None, None] * eye
        inv_l = np.linalg.inv(s_l)
        diff = mu_r - mu_l
        kl = 0.5 * (np.einsum("kij,kji->k", inv_l, s_r) + np.einsum("ki,kij,kj->k", diff, inv_l, diff) - d
                    + np.linalg.slogdet(s_l)[1] - np.linalg.slogdet(s_r)[1])
        idx = np.minimum(k + span, n - 1)                                          # onset sample of split row k
        out[idx] += np.maximum(kl, 0.0)
        cnt[idx] += 1
    M = np.full(n, np.nan)
    ok = cnt == len(dilations)
    M[ok] = out[ok] / cnt[ok]
    return M


def future_max(M, ahead=AHEAD):
    """Y(t) = max of M over (t, t + ahead]; NaN where any of that range is undefined."""
    m = np.where(np.isnan(M), -np.inf, M)
    f = maximum_filter1d(m, size=ahead, origin=-(ahead // 2), mode="constant", cval=-np.inf)   # max over [t, t+ahead-1]
    bad = maximum_filter1d(np.isnan(M).astype(np.int8), size=ahead, origin=-(ahead // 2), mode="constant", cval=1)
    Y = np.full(len(M), np.nan)
    Y[:-1] = np.where(bad[1:] > 0, np.nan, f[1:])
    return Y


def forecast_target(z, sr=100):
    """Filtered-input pipeline for one gap-free stretch of 3-component samples (n, 3): log(1 + future max of M)."""
    return np.log1p(future_max(sliding_kl(picker_filter(np.asarray(z, np.float64), sr)[:, Z])))
