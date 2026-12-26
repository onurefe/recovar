"""
RECOVAR agreement curves over the continuous Rutford test days, as onset functions for
QuakeMigrate (rutford_qm.py).

Agreement: per latent step, the zero-lag covariance of the ensemble members' aligned latent
features, demeaned over the 3 s window and averaged over member pairs and channels. RECOVAR's window score sums this over the window (with a
narrow Gaussian over lags); the curve keeps where the agreement happened.

Geometry of the 3 s model at 1000 Hz: 94 latent steps of 32 samples, step k centred at sample
-4 + 32 k of its window. Windows start every 1504 samples (47 steps) and each keeps its middle
47 steps (k = 24..70), so the stitched curve lies on one regular 32 ms grid: value n is centred
at sample 32 (n + 24) - 4 of the day's record (`grid_times`). Each window is preprocessed as
in training: the block around it is band-passed in the Fourier domain, then the window is
demeaned and normalized per channel.

Output per station and day: data/rutford_curves/<day>/<station>.npz with
  q      agreement on the 32 ms grid (float32, NaN where a window touched a gap)
  score  RECOVAR's window score, one per window (float32)
  t0     the day start (ISO string); grid times are t0 + times_s

    python -m experiment_scripts.rutford.scan_rutford --weights <ep.h5> [--days ...] [--stations ...]

The pretrained 30 s model (models/representation_cross_covariances.h5: 3000 samples at 100 Hz,
trained on 1-20 Hz) sees a 1000 Hz window as 3 s of ice played ten times slower; its band then
corresponds to 10-200 Hz, the icequakes' P band:

    python -m experiment_scripts.rutford.scan_rutford --weights models/representation_cross_covariances.h5 \
        --fmin 10 --fmax 200 --out data/rutford_curves_pretrained
"""
import argparse
import time
from pathlib import Path

import numpy as np

from data_preparation.rutford.build_rutford_continuous import OUT as CONTINUOUS, TEST_DAYS
from data_preparation.rutford.build_rutford_training import SR, station_arrays

WINDOW = 3000
STEP = 32                    # samples per latent step
OFFSET = -4                  # centre of latent step k: OFFSET + k * STEP
KEEP = (24, 71)              # latent steps kept from every window (47 steps)
STRIDE = (KEEP[1] - KEEP[0]) * STEP    # 1504 samples between window starts
BLOCK_WINDOWS = 256          # windows per band-passed block (and per model batch)
PAD = 3000                   # samples of context on each side of a block for the band-pass
FMIN, FMAX = 1.0, 500.0
CURVES = CONTINUOUS.parent / "rutford_curves"
N_MEMBERS = 5


def load_model(weights):
    from recovar_detector import RecovarDetector
    model = RecovarDetector()
    model.load_weights(str(weights))
    return model


def agreement(a):
    """a (batch, members, steps, channels) -> zero-lag agreement per step (batch, steps)."""
    x = a - a.mean(axis=2, keepdims=True)
    s, e = x.sum(axis=1), (x ** 2).sum(axis=1)
    n_pairs = N_MEMBERS * (N_MEMBERS - 1) / 2
    return ((s ** 2) - e).sum(-1) / 2 / n_pairs / a.shape[-1]


def grid_times(n):
    """Seconds after the day start of the n stitched curve values."""
    return (OFFSET + STEP * (KEEP[0] + np.arange(n))) / SR


def bandpass(x, fmin=FMIN, fmax=FMAX):
    xw = np.fft.rfft(x - x.mean(axis=0), axis=0)
    f = np.abs(np.fft.rfftfreq(len(x), 1.0 / SR))
    xw[(f < fmin) | (f > fmax), :] = 0
    return np.fft.irfft(xw, n=len(x), axis=0)


def scan_station(model, raw, gap, fmin=FMIN, fmax=FMAX):
    """Curve (on the 32 ms grid) and window scores for one station-day."""
    from recovar_detector import agreement_score
    starts = np.arange(0, len(raw) - WINDOW + 1, STRIDE)
    bad = np.concatenate([[0], np.cumsum(gap)])
    q = np.full(len(starts) * (KEEP[1] - KEEP[0]), np.nan, dtype=np.float32)
    scores = np.full(len(starts), np.nan, dtype=np.float32)
    for b in range(0, len(starts), BLOCK_WINDOWS):
        s = starts[b:b + BLOCK_WINDOWS]
        lo, hi = max(0, s[0] - PAD), min(len(raw), s[-1] + WINDOW + PAD)
        xf = bandpass(raw[lo:hi].astype(np.float64), fmin, fmax)
        w = np.stack([xf[i - lo:i - lo + WINDOW] for i in s]).astype(np.float32)
        w -= w.mean(axis=1, keepdims=True)
        w /= 1e-37 + np.sqrt(np.sum(np.square(w), axis=1, keepdims=True))
        reps = model.aligned_representations(w)
        a = reps.numpy()
        ok = (bad[s + WINDOW] - bad[s]) == 0
        qa = agreement(a)[:, KEEP[0]:KEEP[1]]
        qa[~ok] = np.nan
        sc = np.asarray(agreement_score(reps), dtype=np.float32)
        sc[~ok] = np.nan
        q[b * (KEEP[1] - KEEP[0]):(b + len(s)) * (KEEP[1] - KEEP[0])] = qa.reshape(-1)
        scores[b:b + len(s)] = sc
    return q, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--days", nargs="*", default=TEST_DAYS)
    parser.add_argument("--stations", nargs="*")
    parser.add_argument("--out", default=str(CURVES))
    parser.add_argument("--fmin", type=float, default=FMIN)
    parser.add_argument("--fmax", type=float, default=FMAX)
    args = parser.parse_args()

    model = load_model(args.weights)
    for day in args.days:
        for path in sorted((CONTINUOUS / day).glob("*.mseed")):
            sta = path.stem
            if args.stations and sta not in args.stations:
                continue
            target = Path(args.out) / day / f"{sta}.npz"
            if target.exists():
                continue
            t = time.time()
            got = station_arrays(path)
            if got is None:
                print(f"{day} {sta}: skipped", flush=True)
                continue
            t0, x = got
            gap = np.ma.getmaskarray(x).any(axis=1)
            raw = np.ma.getdata(x).astype(np.float32)
            raw[gap] = 0
            q, scores = scan_station(model, raw, gap, args.fmin, args.fmax)
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target.with_suffix(".tmp.npz"), q=q, score=scores, t0=str(t0))
            target.with_suffix(".tmp.npz").rename(target)
            print(f"{day} {sta}: {len(q)} curve values, {len(scores)} windows, {time.time() - t:.0f} s",
                  flush=True)


if __name__ == "__main__":
    main()
