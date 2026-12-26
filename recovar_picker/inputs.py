"""
The student's input, causal: a Butterworth high-pass (and, for bandpass1_20_floor, a low-pass), divided by a noise
floor that does not follow events: the median RMS of the completed FLOOR_BLOCK_S blocks among the past FLOOR_BLOCKS
(60 s), then asinh. Events stay in units of the noise throughout, and asinh compresses the range (about log(2x) for
large x).

  highpass_floor      1 Hz high-pass (land, INGV)
  highpass5_floor     5 Hz high-pass (OBS: below 5 Hz the ocean noise dominates)
  bandpass1_20_floor  1 Hz high-pass and 20 Hz low-pass (OBS)
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

SR = 100
HIGHPASS_HZ = {"highpass_floor": 1.0, "highpass5_floor": 5.0, "bandpass1_20_floor": 1.0}   # input mode -> corner
LOWPASS_HZ = {"bandpass1_20_floor": 20.0}   # input mode -> causal low-pass corner, after the high-pass
INPUTS = tuple(HIGHPASS_HZ)
HP_ORDER = 4
FLOOR_BLOCK_S, FLOOR_BLOCKS = 1.0, 60


def noise_floor(y, sr=SR):
    """(n, 3) -> (n,) causal noise level: the median RMS (over the 3 components) of the completed
    FLOOR_BLOCK_S blocks among the past FLOOR_BLOCKS; in the first block, the running RMS up to the sample.
    A median over 60 s stays at the noise level until an event fills half of it."""
    from numpy.lib.stride_tricks import sliding_window_view
    b = int(FLOOR_BLOCK_S * sr)
    e = (np.asarray(y, dtype=np.float64) ** 2).sum(axis=1) / 3
    n0 = min(b, len(e))
    floor = np.empty(len(e))
    floor[:n0] = np.sqrt(np.cumsum(e[:n0]) / np.arange(1, n0 + 1))
    nb = len(e) // b
    if nb:
        brms = np.sqrt(e[:nb * b].reshape(nb, b).mean(axis=1))
        win = sliding_window_view(np.concatenate([np.full(FLOOR_BLOCKS - 1, np.nan), brms]), FLOOR_BLOCKS)
        med = np.nanmedian(win, axis=1)                                  # med[j]: blocks j-59 .. j
        floor[b:] = np.repeat(med, b)[:len(e) - b]                        # block j+1 uses blocks up to j
    return floor


def causal_preprocess(x, mode, sr=SR):
    """(n, 3) raw counts without gaps -> (n, 3) float32, each sample from the past only."""
    if mode not in INPUTS:
        raise ValueError(f"unknown input mode {mode!r}")
    x = np.asarray(x, dtype=np.float64)
    sos = butter(HP_ORDER, HIGHPASS_HZ[mode], btype="highpass", fs=sr, output="sos")
    zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]              # start in steady state
    y, _ = sosfilt(sos, x, axis=0, zi=zi)
    if mode in LOWPASS_HZ:
        sos = butter(HP_ORDER, LOWPASS_HZ[mode], btype="lowpass", fs=sr, output="sos")
        y = sosfilt(sos, y, axis=0)                                      # starts at rest: y starts near 0
    return np.arcsinh(y / np.maximum(noise_floor(y, sr), 1e-12)[:, None]).astype(np.float32)
