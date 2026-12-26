"""
Targets for the covariance-spectrum student (--head spectrum_gauss; user's idea, 2026-12-12:
"predict spectrum of covariance matrix, for the future timesteps, at each timestep"): at every time t, the
eigenvalues of the covariance matrix of the next HORIZON_S seconds, at each dilation d of the multi-scale lagged KL
picker (pickers.multiscale_kl_pick):

    rows    v(u) = [x(u), x(u - d), x(u - 2d), x(u - 3d)]    (3 components, LAGS = 4: 12 numbers), every sample
            of the row inside [t, t + HORIZON), so nothing from before t enters
    C_d(t)  = mean of v(u) v(u)^T over those rows + EPS I    (no mean removed: the stream is high-passed)
    target  = log10 of the 12 eigenvalues of C_d(t), largest first, for d = 1, 2, 4, 8, 16: 60 numbers

x is the student's own input stream undone (sinh of the noise-floor input: the 1 Hz causal high-pass divided by the
causal noise floor), low-passed at 20 Hz (zero phase), so the eigenvalues are in squared
noise-floor units. EPS (1e-2) keeps the log finite where the 20 Hz low-pass leaves directions without energy. NaN
where the horizon leaves its stretch or touches samples without data. Stored standardized per number (mean and std
over a sample of the training part, in stats.json), float16, per station in the layout of the student's streams.

Built for the training set by train_test_environment.picker.targets.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .classical import dilated_lags

SR = 100
HORIZON_S = 10.0
H = int(HORIZON_S * SR)
DILATIONS = (1, 2, 4, 8, 16)
LAGS, NCH = 4, 3
EPS = 1e-2
K = LAGS * NCH                                   # 12 eigenvalues per dilation
DIM = len(DILATIONS) * K                         # 60


def stretch_signal(x):
    """One stretch of the student's stream (n, 3) -> (n, 3): noise-floor units, low-passed at 20 Hz, 0 without data."""
    z = np.sinh(np.asarray(x, np.float64))
    if not np.any(z != 0):
        return z
    sos = butter(4, 20.0, btype="low", fs=SR, output="sos")
    return np.where(z == 0, 0.0, sosfiltfilt(sos, z, axis=0))


def lagged_covariances(x, H=H):
    """One stretch (n, 3) -> per dilation (j, C (m, K, K), ok (m,)): the covariance over [t, t + H) for t = 0 ... m - 1,
    m = n - H + 1; ok is False where the horizon touches samples without data. Nothing if n < H."""
    x = np.asarray(x)
    n = len(x)
    if n < H:
        return
    z = stretch_signal(x)
    m = n - H + 1                                                   # windows [t, t + H), t = 0 ... n - H
    cb = np.concatenate([[0], np.cumsum((x == 0).any(axis=1))])
    ok = cb[H:] - cb[:m] == 0
    iu = np.triu_indices(K)
    for j, d in enumerate(DILATIONS):
        V = dilated_lags(z, d, LAGS)                                # row r holds samples r + 3d, ..., r (newest first)
        cs = np.concatenate([np.zeros((1, len(iu[0]))), np.cumsum(V[:, iu[0]] * V[:, iu[1]], axis=0)])
        cnt = H - (LAGS - 1) * d                                    # rows r = t ... t + cnt - 1 lie inside [t, t + H)
        S = (cs[cnt:cnt + m] - cs[:m]) / cnt
        C = np.empty((m, K, K))
        C[:, iu[0], iu[1]] = S
        C[:, iu[1], iu[0]] = S
        C[:, np.arange(K), np.arange(K)] += EPS
        yield j, C, ok


def stretch_targets(x, H=H):
    """One stretch of the student's stream (n, 3) -> (n, DIM) raw targets (log10 eigenvalues of the covariance over the
    next H samples; NaN where undefined)."""
    out = np.full((len(x), DIM), np.nan, np.float32)
    for j, C, ok in lagged_covariances(x, H):
        w = np.linalg.eigvalsh(C)[:, ::-1]
        out[:len(ok), j * K:(j + 1) * K] = np.where(ok[:, None], np.log10(np.maximum(w, EPS)), np.nan)
    return out
