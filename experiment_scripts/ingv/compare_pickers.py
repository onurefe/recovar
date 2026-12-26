"""
Onset pickers compared on the same windows: AIC on the vertical component, and the
multi-scale likelihood picker (and the KL variants that were tried first). Each earthquake trace gets one window of WINDOW_S
seconds whose analyst P pick lies at a random position between JITTER_S seconds from its
start, so no picker gains from the pick being at a fixed place. Picks are scored against
the analyst P pick.

    python -m experiment_scripts.ingv.compare_pickers data/ingv2023_150ev
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from recovar_picker.classical import Z, aic_pick, lagged_likelihood_pick, multiscale_pick, picker_filter

WINDOW_S = 7.0
JITTER_S = (2.0, 5.0)      # P lies this many seconds after the window start


def load(prefix):
    prefix = str(prefix)
    meta = pd.read_csv(prefix + ".csv")
    with h5py.File(prefix + ".hdf5", "r") as f:
        x = f["waveforms"][()]
        attrs = dict(f.attrs)
    return x, meta, float(attrs["sampling_rate"]), int(attrs["pad_samples"]), int(attrs["trace_samples"])


def variants(sr, which):
    """name -> picker taking (filtered 3C trace, i0, i1)."""
    def ms(channels, **kw):
        return lambda xf, i0, i1: multiscale_pick(xf[:, channels], i0, i1, sr, **kw)
    z, c3 = slice(Z, Z + 1), slice(0, 3)
    v = {"aic_z": lambda xf, i0, i1: aic_pick(xf[:, Z], i0, i1)}
    if which == "likelihood":
        # The multi-scale likelihood, and each of its scales alone (scale 1 is AIC).
        v["loglik_z"] = ms(z)
        v["loglik_z_product"] = ms(z, combine="product")
        for f in (1, 2, 4, 8):
            v[f"loglik_z_scale{f}"] = ms(z, scales=(f,))
    elif which == "lagged":
        # One Gaussian split of lagged vectors (each sample with the 3 before it: 12 dimensions on 3 components),
        # with the multi-scale likelihood for reference; and what the lags and the components each add.
        def lag(channels, lags, **kw):
            return lambda xf, i0, i1: lagged_likelihood_pick(xf[:, channels], i0, i1, sr, lags=lags, **kw)
        v["loglik_z"] = ms(z)
        v["lagged4_3c"] = lag(c3, 4)
        v["lagged4_3c_rising"] = lag(c3, 4, onset_only=True)
        v["lagged4_z"] = lag(z, 4)
        v["lagged1_3c"] = lag(c3, 1)
        v["lagged8_3c"] = lag(c3, 8)
    elif which == "spec":
        # The KL picker as first proposed: both directions (and their sum), scales averaged or multiplied.
        for d in ("lr", "rl", "sym"):
            v[f"kl_{d}_z"] = ms(z, criterion="kl", direction=d)
            v[f"kl_{d}_z_product"] = ms(z, criterion="kl", direction=d, combine="product")
            v[f"kl_{d}_3c"] = ms(c3, criterion="kl", direction=d)
        for d in ("lr", "rl"):
            for f in (1, 2, 4, 8):
                v[f"kl_{d}_z_scale{f}"] = ms(z, criterion="kl", direction=d, scales=(f,))
    else:
        # Remedies for KL splits that rest on few samples, and the likelihood.
        for name, ch in (("z", z), ("3c", c3)):
            for d in ("lr", "rl"):
                v[f"kl_{d}_{name}"] = ms(ch, criterion="kl", direction=d)
                v[f"kl_{d}_{name}_minseg1.5s"] = ms(ch, criterion="kl", direction=d, min_segment_s=1.5)
                v[f"kl_{d}_{name}_weighted"] = ms(ch, criterion="kl_weighted", direction=d)
            v[f"loglik_{name}"] = ms(ch)
            v[f"loglik_{name}_product"] = ms(ch, combine="product")
        v["loglik_z_scale1"] = ms(z, scales=(1,))
    return v


def stats(r):
    r = r[~np.isnan(r)]
    inside = np.abs(r) <= 0.5
    return {"n": len(r),
            "within_0.1s": np.mean(np.abs(r) <= 0.1), "within_0.2s": np.mean(np.abs(r) <= 0.2),
            "within_0.5s": np.mean(inside), "within_1.0s": np.mean(np.abs(r) <= 1.0),
            "early_gt_0.5s": np.mean(r < -0.5), "late_gt_0.5s": np.mean(r > 0.5),
            "median_within_0.5s": np.median(r[inside]) if inside.any() else np.nan,
            "mae_within_0.5s": np.mean(np.abs(r[inside])) if inside.any() else np.nan}


def run(prefix, out_dir, which, window_s, jitter_s, seed=0):
    x, meta, sr, pad, n = load(prefix)
    eq = np.where((meta["label"] == "eq").to_numpy())[0]
    p = meta["p_arrival_sample"].to_numpy()[eq] + pad
    precise = (meta["p_uncertainty_s"].to_numpy()[eq] <= 0.1)
    rng = np.random.default_rng(seed)
    i0 = np.round(p - rng.uniform(*jitter_s, len(eq)) * sr).astype(int)
    i1 = i0 + int(window_s * sr)
    xf = [picker_filter(x[i], sr) for i in eq]

    picks = {}
    for name, picker in variants(sr, which).items():
        t = time.time()
        picks[name] = np.array([picker(xf[j], i0[j], i1[j]) for j in range(len(eq))], dtype=float)
        print(f"  {name}: {time.time() - t:.1f} s", flush=True)

    rows = []
    for name, pk in picks.items():
        r = (pk - p) / sr
        rows.append({"picker": name, **{f"all_{k}": v for k, v in stats(r).items()},
                     **{f"precise_{k}": v for k, v in stats(r[precise]).items()}})
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{which}_{window_s:g}s"
    table.to_csv(out_dir / f"picker_comparison_{tag}.csv", index=False)
    per_trace = meta.iloc[eq][["trace_name", "event_id", "station", "magnitude", "distance_deg",
                               "p_uncertainty_s"]].copy()
    per_trace["window_start_s"] = (i0 - pad) / sr
    for name, pk in picks.items():
        per_trace[f"residual_{name}_s"] = (pk - p) / sr
    per_trace.to_csv(out_dir / f"picker_comparison_{tag}_per_trace.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["picker", "all_within_0.1s", "all_within_0.2s", "all_within_0.5s", "all_early_gt_0.5s",
            "all_late_gt_0.5s", "all_median_within_0.5s", "precise_within_0.1s", "precise_within_0.2s",
            "precise_within_0.5s", "precise_early_gt_0.5s", "precise_late_gt_0.5s"]
    print(f"{len(eq)} earthquake traces ({precise.sum()} with ±0.1 s analyst picks); "
          f"{window_s:g} s windows, P at {jitter_s[0]:g}-{jitter_s[1]:g} s")
    print(table[cols].round(3).to_string(index=False))
    print(f"Wrote {out_dir / f'picker_comparison_{tag}.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--variants", choices=["likelihood", "lagged", "spec", "remedies"], default="likelihood",
                        help="likelihood: the multi-scale likelihood and its scales; lagged: a Gaussian split of lagged "
                             "vectors; spec: the KL picker as "
                             "first proposed; remedies: fixes for KL's short segments")
    parser.add_argument("--window", type=float, default=WINDOW_S, help="window length (s)")
    parser.add_argument("--jitter", type=float, nargs=2, default=JITTER_S,
                        help="P lies between these many seconds after the window start")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[2] / "results" / Path(args.dataset).name
    run(args.dataset, out, args.variants, args.window, tuple(args.jitter))
