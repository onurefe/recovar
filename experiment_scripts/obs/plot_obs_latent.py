"""
Shows the aligned latent representations of RECOVAR's five ensemble members in single 30 s
windows of the Alaska OBS label check (build_obs_alaska, dev split): a clear, a typical and a weak
event (by the P signal-to-noise ratio of the label check: its 90th percentile, its median, and
about 1.0) and the noise window of the clear event's own trace (it ends 4-5 s before that P).

Rows: the model's input (vertical channel, after the run's band-pass and normalization); each
member's aligned representation as an image, 64 channels by 94 latent steps (0.32 s each; channel
c means the same aligned feature in every member, their order is arbitrary); and the per-step
agreement (lag-0 product of the members' representations, each channel demeaned over the window,
averaged over channels and member pairs). The window score (the run's chosen form) is given with
the share of dev noise windows that score lower.

    python -m experiment_scripts.obs.plot_obs_latent --weights <model.h5> [--score weighted]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preparation.obs.build_obs_alaska import CHUNKS
from .obs_label_check import RESULTS, WINDOWS, recovar_inputs, run_band
from experiment_scripts.label_checks import load_run_model
from experiment_scripts.rutford.scan_rutford import OFFSET, STEP

SR = 100.0
DATASET = Path.home() / ".seisbench" / "datasets" / "obs"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
BLUE, ORANGE = "#0072B2", "#D55E00"  # Okabe-Ito


def s_in_window(meta, rows):
    """S pick (s into the window) of each label-check row, or NaN; checked against the trace's own P."""
    alaska = pd.concat([pd.read_csv(DATASET / f"metadata{c}.csv", low_memory=False) for c in CHUNKS], ignore_index=True)
    out = []
    for _, r in meta.loc[rows].iterrows():
        t = alaska.iloc[int(r.trace)]
        assert t.station_code == r.station and t.source_id == r.source_id
        assert abs(t.trace_p_arrival_sample / SR - (r.w0_s + r.p_in_window_s)) < 0.02
        out.append(t.trace_s_arrival_sample / SR - r.w0_s if pd.notna(t.trace_s_arrival_sample) else np.nan)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--score", default="weighted", help="the run's chosen score form (chosen on dev)")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    label = args.label or Path(args.weights).stem
    band = run_band(args.weights)

    meta = pd.read_csv(WINDOWS / "label_windows_dev.csv")
    scores = pd.read_csv(RESULTS / "scores_dev.csv")
    snr = scores.p_snr.values
    ev = np.where(meta.label.values == "event")[0]
    order = ev[np.argsort(snr[ev])]
    clear = order[int(0.9 * len(order))]
    typical = order[len(order) // 2]
    weak = order[np.argmin(np.abs(snr[order] - 1.0))]
    noise = np.where((meta.label.values == "noise") & (meta.trace.values == meta.trace[clear]))[0][0]
    rows = [clear, typical, weak, noise]
    titles = []
    for name, j in zip(("clear event", "typical event", "weak event"), rows[:3]):
        titles.append(f"{name}: {meta.station[j]}, ML {meta.ML[j]:.1f}, {meta.epicentral_km[j]:.0f} km, P SNR {snr[j]:.1f}")
    titles.append(f"noise: {meta.station[noise]}, same trace as the clear event")
    s_pick = s_in_window(meta, rows[:3]) + [np.nan]

    with h5py.File(WINDOWS / "label_windows_dev.hdf5", "r") as f:
        x = np.stack([f["x"][j] for j in rows])
        history, window = float(f.attrs["history_s"]), int(f.attrs["window_s"] * SR)
    w = recovar_inputs(x, SR, history, window, band)

    model = load_run_model(args.weights)
    r = model.aligned_representations(w).numpy()                    # (4, 5, 94, 64)
    rc = r - r.mean(axis=2, keepdims=True)
    q = np.mean([(rc[:, i] * rc[:, j]).mean(-1) for i in range(5) for j in range(i + 1, 5)], axis=0)
    col = f"{label}:{args.score}"
    noise_scores = scores.loc[scores.label == "noise", col].values
    t_step = (OFFSET + STEP * np.arange(r.shape[2])) / SR
    half = STEP / SR / 2
    vmax = np.percentile(np.abs(r), 99)
    t_in = np.arange(window) / SR

    agree_axes = []
    fig = plt.figure(figsize=(17, 13.5))
    gs = fig.add_gridspec(7, 5, width_ratios=[1, 1, 1, 1, 0.04], height_ratios=[0.8] + [1] * 5 + [0.9],
                          hspace=0.35, wspace=0.12, top=0.95)
    for c, j in enumerate(rows):
        marks = [] if c == 3 else [(meta.p_in_window_s[j], "-")] + ([(s_pick[c], "--")] if s_pick[c] < window / SR else [])
        ax = fig.add_subplot(gs[0, c])
        ax.plot(t_in, w[c, :, 0] / np.abs(w[c, :, 0]).max(), color=BLUE, lw=0.5)
        ax.set_title(titles[c], color=INK, fontsize=9.5, loc="left")
        ax.set_ylim(-1.05, 1.05)
        axes = [ax]
        for m in range(5):
            ax = fig.add_subplot(gs[1 + m, c])
            im = ax.imshow(r[c, m].T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower",
                           extent=(t_step[0] - half, t_step[-1] + half, -0.5, r.shape[3] - 0.5), interpolation="nearest")
            if c == 0:
                ax.set_ylabel(f"member {m + 1}\nchannel", color=INK, fontsize=9)
            axes.append(ax)
        ax = fig.add_subplot(gs[6, c])
        ax.plot(t_step, q[c], color=ORANGE, lw=1.4)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("time in the 30 s window (s)", color=INK, fontsize=9)
        agree_axes.append(ax)
        score = scores.loc[j, col]
        ax.set_title(f"window score {score:.2f}, above {np.mean(noise_scores < score):.0%} of noise windows",
                     color=INK, fontsize=9, loc="left")
        axes.append(ax)
        for ax in axes:
            ax.set_xlim(0, window / SR)
            for t, ls in marks:
                ax.axvline(t, color=INK, lw=0.9, ls=ls, alpha=0.8)
            ax.tick_params(colors=INK, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            if ax is not axes[-1]:
                ax.set_xticklabels([])
            if c > 0:
                ax.set_yticklabels([])
        axes[0].grid(color=GRID, lw=0.5)
        axes[-1].grid(color=GRID, lw=0.5)
        if c == 0:
            axes[0].set_ylabel("model input\n(vertical)", color=INK, fontsize=9)
            axes[-1].set_ylabel("per-step\nagreement", color=INK, fontsize=9)
    # One agreement scale for all four windows, so their heights compare.
    span = q.max() - q.min()
    for ax in agree_axes:
        ax.set_ylim(q.min() - 0.05 * span, q.max() + 0.08 * span)
    cax = fig.add_subplot(gs[1:6, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("aligned representation (batch-normalised units)", color=INK, fontsize=9)
    cb.ax.tick_params(colors=INK, labelsize=8)
    fig.suptitle(f"Aligned latent representations, {label} ({band[0]:g}-{band[1]:g} Hz), Alaska OBS dev split. "
                 f"Analyst P solid, S dashed.\nWindow score: the {args.score} score (chosen on dev), "
                 f"ranked among the dev split's noise windows", color=INK, fontsize=11, x=0.01, ha="left", y=0.995)
    out = RESULTS / f"latent_{label}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
