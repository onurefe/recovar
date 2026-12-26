"""
Plots RECOVAR's agreement curve at one Rutford station on a log scale, with its time derivative
and the vertical waveform, in 3 s (one model window) around clear catalogued icequakes: the
largest within 3 km of the station and others spread over the magnitudes.
Predicted P (solid) and S (dashed) arrivals of every catalogued event in view are marked
(straight rays in homogeneous ice, as in rutford_curve_check).

log agreement: log10 of the agreement q, clipped below at Q_FLOOR (q < 0 in ~4% of steps).
derivative:    d log10(q) / dt on the 32 ms grid, per second.

    python -m experiment_scripts.rutford.plot_rutford_agreement --station R1040 --day 2019-01-20
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from data_preparation.rutford.build_rutford_continuous import OUT as CONTINUOUS
from data_preparation.rutford.build_rutford_training import SR, station_arrays
from .rutford_curve_check import RESULTS
from data_preparation.rutford.rutford_catalogue import load_catalogue, travel_times
from .scan_rutford import CURVES, grid_times

Q_FLOOR = 1e-2
BEFORE, AFTER = 1.0, 2.0            # seconds around the predicted P: 3 s, one model window
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"     # Okabe-Ito, colour-blind safe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", default="R1040")
    parser.add_argument("--day", default="2019-01-20")
    parser.add_argument("--n-events", type=int, default=4)
    args = parser.parse_args()

    cat, stations = load_catalogue()
    st = stations[stations.name == args.station].iloc[0]
    day0 = pd.Timestamp(args.day, tz="UTC")
    tp, ts, dist = travel_times(cat, st)
    p = (cat.time - day0).dt.total_seconds().values + tp.values
    s = (cat.time - day0).dt.total_seconds().values + ts.values

    # Clear events: within 3 km, no other catalogued P within 8 s of their P. The largest one,
    # then N_EVENTS - 1 more spread over the magnitudes of the rest.
    order = np.argsort(p)
    gaps = np.full(len(p), np.inf)
    d = np.diff(p[order])
    gaps[order] = np.minimum(np.r_[np.inf, d], np.r_[d, np.inf])
    ok = np.where((p > 60) & (p < 86340) & (dist.values < 3.0) & (gaps > 8.0))[0]
    ok = ok[np.argsort(-cat.ML.values[ok])]
    picks = [ok[0]] + [ok[int(f * (len(ok) - 1))] for f in np.linspace(0.1, 0.7, args.n_events - 1)]

    z = np.load(CURVES / args.day / f"{args.station}.npz")
    q = z["q"].astype(np.float64)
    qt = grid_times(len(q)) + (pd.Timestamp(str(z["t0"])) - day0).total_seconds()
    logq = np.log10(np.maximum(np.nan_to_num(q, nan=Q_FLOOR), Q_FLOOR))
    dlogq = np.gradient(logq, qt)

    t0w, x = station_arrays(CONTINUOUS / args.day / f"{args.station}.mseed")
    wt0 = (pd.Timestamp(str(t0w)) - day0).total_seconds()
    zc = np.ma.getdata(x)[:, 2].astype(np.float64)
    sos = butter(4, [10, 200], btype="band", fs=SR, output="sos")

    fig, axes = plt.subplots(3, len(picks), figsize=(3.6 * len(picks), 7.5), sharex=True, sharey="row")
    for col, k in enumerate(picks):
        a, b = p[k] - BEFORE, p[k] + AFTER
        print(f"event {cat.ids.iloc[k]} ML {cat.ML.iloc[k]:.2f}, {dist.iloc[k]:.2f} km, P at {p[k]:.2f} s of the day")
        i0, i1 = int((a - wt0 - 1) * SR), int((b - wt0 + 1) * SR)
        seg = sosfiltfilt(sos, zc[i0:i1] - zc[i0:i1].mean())
        tw = wt0 + (i0 + np.arange(len(seg))) / SR - p[k]
        seg = seg / np.abs(seg[(tw >= -BEFORE) & (tw <= AFTER)]).max()
        m = (qt >= a) & (qt <= b)
        tq = qt[m] - p[k]
        panels = [(tw, seg, BLUE, "vertical (10-200 Hz), normalized"),
                  (tq, logq[m], ORANGE, "log10 agreement"),
                  (tq, dlogq[m], GREEN, "d log10 agreement / dt  (1/s)")]
        for row, (tt, yy, colour, ylabel) in enumerate(panels):
            ax = axes[row, col]
            ax.plot(tt, yy, color=colour, lw=0.9 if row == 0 else 1.6)
            if row == 2:
                ax.axhline(0, color=MUTED, lw=0.8)
            for j in np.where(((p > a) & (p < b)) | ((s > a) & (s < b)))[0]:
                c = INK if j == k else MUTED
                ax.axvline(p[j] - p[k], color=c, lw=0.9, ls="-", alpha=0.9 if j == k else 0.6)
                ax.axvline(s[j] - p[k], color=c, lw=0.9, ls="--", alpha=0.9 if j == k else 0.6)
            ax.set_xlim(-BEFORE, AFTER)
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(colors=INK, labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=9)
        axes[0, col].set_title(f"ML {cat.ML.iloc[k]:.2f}, {dist.iloc[k]:.1f} km", color=INK, fontsize=10, loc="left")
        axes[2, col].set_xlabel("time after predicted P (s)", color=INK, fontsize=9)
    fig.suptitle(f"RECOVAR agreement at {args.station}, {args.day}, 3 s around catalogued icequakes "
                 f"(one model window). Predicted P solid, S dashed; grey = other catalogued events",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = RESULTS / f"agreement_log_derivative_3s_{args.station}_{args.day}.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
