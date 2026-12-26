"""
Shows the aligned latent representations of RECOVAR's five ensemble members in single 3 s model
windows at one Rutford station: a large and a typical catalogued icequake (clear: within 3 km,
no other catalogued P within 8 s) and a noise window (no catalogued arrival within 3 s and no
STA/LTA QuakeMigrate detection that could reach it).

Rows: the model's input (vertical channel, after its preprocessing); each member's aligned
representation as an image, 64 channels by 94 latent steps (32 ms each; channel c means the same
aligned feature in every member, the order of the channels is arbitrary); and the per-step
agreement (lag-0 product of the members' representations, each channel demeaned over the window,
averaged over channels and member pairs), with the 4 best-agreeing steps marked (the top-4 score).

    python -m experiment_scripts.rutford.plot_rutford_latent --weights <model.h5> --station R1040 --day 2019-01-20
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preparation.rutford.build_rutford_continuous import OUT as CONTINUOUS
from data_preparation.rutford.build_rutford_training import SR, station_arrays
from .rutford_curve_check import RESULTS
from data_preparation.rutford.rutford_catalogue import load_catalogue, travel_times
from .rutford_label_check import STALTA_THRESHOLD_100, qm_detections
from .scan_rutford import OFFSET, STEP, WINDOW, bandpass, load_model

BEFORE = 1.0                         # predicted P this far into the window
PAD = 1000
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
BLUE, ORANGE = "#0072B2", "#D55E00"  # Okabe-Ito


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--label", default=None, help="model name for the title and file name")
    parser.add_argument("--station", default="R1040")
    parser.add_argument("--day", default="2019-01-20")
    args = parser.parse_args()
    label = args.label or Path(args.weights).stem

    cat, stations = load_catalogue()
    st = stations[stations.name == args.station].iloc[0]
    day0 = pd.Timestamp(args.day, tz="UTC")
    tp, ts, dist = travel_times(cat, st)
    o = (cat.time - day0).dt.total_seconds().values
    p, s = o + tp.values, o + ts.values
    arrivals = np.sort(np.r_[p, s])

    order = np.argsort(p)
    gaps = np.full(len(p), np.inf)
    d = np.diff(p[order])
    gaps[order] = np.minimum(np.r_[np.inf, d], np.r_[d, np.inf])
    ok = np.where((p > 60) & (p < 86340) & (dist.values < 3.0) & (gaps > 8.0))[0]
    ok = ok[np.argsort(-cat.ML.values[ok])]
    large, typical = ok[0], ok[len(ok) // 2]

    t0w, x = station_arrays(CONTINUOUS / args.day / f"{args.station}.mseed")
    wt0 = (pd.Timestamp(str(t0w)) - day0).total_seconds()
    gap = np.ma.getmaskarray(x).any(axis=1)
    raw = np.ma.getdata(x).astype(np.float64)

    det = qm_detections(args.day, STALTA_THRESHOLD_100)
    rng = np.random.default_rng(1)
    for w0 in rng.uniform(60, 86300, 10000):
        j = np.searchsorted(arrivals, w0 - 3)
        k = np.searchsorted(det, w0 - 5)
        i0 = int(round((w0 - wt0) * SR))
        if (j >= len(arrivals) or arrivals[j] > w0 + 6) and (k >= len(det) or det[k] > w0 + 2) \
                and not gap[i0 - PAD:i0 + WINDOW + PAD].any():
            noise_w0 = w0
            break

    windows = [(p[large] - BEFORE, f"large icequake: ML {cat.ML.iloc[large]:.2f}, {dist.iloc[large]:.1f} km", large),
               (p[typical] - BEFORE, f"typical icequake: ML {cat.ML.iloc[typical]:.2f}, {dist.iloc[typical]:.1f} km", typical),
               (noise_w0, "noise (no catalogued or STA/LTA event)", None)]
    w = []
    for w0, _, _ in windows:
        i0 = int(round((w0 - wt0) * SR))
        w.append(bandpass(raw[i0 - PAD:i0 + WINDOW + PAD])[PAD:PAD + WINDOW])
    w = np.stack(w).astype(np.float32)
    w -= w.mean(axis=1, keepdims=True)
    w /= 1e-37 + np.sqrt(np.sum(np.square(w), axis=1, keepdims=True))

    model = load_model(args.weights)
    r = model.aligned_representations(w).numpy()                    # (3, 5, 94, 64)
    rc = r - r.mean(axis=2, keepdims=True)
    q = np.mean([(rc[:, i] * rc[:, j]).mean(-1) for i in range(5) for j in range(i + 1, 5)], axis=0)
    n_steps = r.shape[2]
    t_step = (OFFSET + STEP * np.arange(n_steps)) / SR
    half = STEP / SR / 2
    vmax = np.percentile(np.abs(r), 99)
    t_in = np.arange(WINDOW) / SR

    fig = plt.figure(figsize=(13, 13.5))
    gs = fig.add_gridspec(7, 4, width_ratios=[1, 1, 1, 0.04], height_ratios=[0.8] + [1] * 5 + [0.9],
                          hspace=0.35, wspace=0.12)
    for col, (w0, title, k) in enumerate(windows):
        marks = []
        if k is not None:
            for jj in np.where(((p > w0) & (p < w0 + 3)) | ((s > w0) & (s < w0 + 3)))[0]:
                marks += [(p[jj] - w0, "-"), (s[jj] - w0, "--")]
        ax = fig.add_subplot(gs[0, col])
        ax.plot(t_in, w[col, :, 2] / np.abs(w[col, :, 2]).max(), color=BLUE, lw=0.6)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_ylim(-1.05, 1.05)
        axes = [ax]
        for m in range(5):
            ax = fig.add_subplot(gs[1 + m, col])
            im = ax.imshow(r[col, m].T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower",
                           extent=(t_step[0] - half, t_step[-1] + half, -0.5, r.shape[3] - 0.5), interpolation="nearest")
            if col == 0:
                ax.set_ylabel(f"member {m + 1}\nchannel", color=INK, fontsize=9)
            axes.append(ax)
        ax = fig.add_subplot(gs[6, col])
        ax.plot(t_step, q[col], color=ORANGE, lw=1.4)
        top = np.argsort(-q[col])[:4]
        ax.plot(t_step[top], q[col][top], "o", ms=5, color=INK, mec="white", mew=1)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("time in the 3 s window (s)", color=INK, fontsize=9)
        ax.text(0.99, 0.95, f"top-4 score {q[col][top].mean():.2f}\nwindow mean {q[col].mean():.2f}",
                transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=8)
        axes.append(ax)
        for ax in axes:
            ax.set_xlim(0, WINDOW / SR)
            for t, ls in marks:
                ax.axvline(t, color=INK, lw=0.9, ls=ls, alpha=0.8)
            ax.tick_params(colors=INK, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            if ax is not axes[-1]:
                ax.set_xticklabels([])
        axes[0].grid(color=GRID, lw=0.5)
        axes[-1].grid(color=GRID, lw=0.5)
        if col == 0:
            axes[0].set_ylabel("model input\n(vertical)", color=INK, fontsize=9)
            axes[-1].set_ylabel("per-step\nagreement", color=INK, fontsize=9)
    cax = fig.add_subplot(gs[1:6, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("aligned representation (batch-normalised units)", color=INK, fontsize=9)
    cb.ax.tick_params(colors=INK, labelsize=8)
    fig.suptitle(f"Aligned latent representations, {label}, station {args.station}, {args.day}. "
                 f"Predicted P solid, S dashed; dots: the 4 best-agreeing steps",
                 color=INK, fontsize=11, x=0.01, ha="left", y=0.995)
    out = RESULTS / f"latent_{label}_{args.station}_{args.day}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
