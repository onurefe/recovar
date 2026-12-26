"""Spectra of the Alaska OBS label windows: where the ocean noise lies, and where the P energy lies.

Uses the dev split only (choices made from it are then checked on test).

1. Noise: Welch PSD (10.24 s segments) of every 42.5 s noise window, per channel (Z, 1, 2, H).
2. Events: P signal PSD (P - 0.1 s to P + 4.9 s) against the noise right before it
   (12 s ending 0.5 s before P), both with 2.56 s segments; their ratio is the P SNR spectrum.

Writes results/obs_alaska/spectra_dev.npz with the per-window spectra and metadata, and the figure
results/obs_alaska/spectra_dev.png:
  a. vertical noise PSD per station (each relative to its own 5-15 Hz level, which removes gain differences);
  b. how much stronger the noise is in Oct-Jan than in Jun-Aug (storms; fin whale song at 20-28 Hz);
  c. P SNR spectrum on the vertical by magnitude;
  d. share of events whose band-limited P SNR (power ratio) exceeds 2, for every band.

Run in the recovar env:  python obs_spectra.py  (or  --plot-only  to redraw from the saved spectra)
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "data" / "obs_alaska"
OUT = HERE / "results" / "obs_alaska"
OBS_META = Path.home() / ".seisbench" / "datasets" / "obs"
CHUNKS = ["201805", "201806", "201807", "201808", "201809", "201810", "201811", "201812",
          "201901", "201902", "201903", "201904", "201905", "201906", "201907", "201908"]
SR = 100.0
SIG = (-0.1, 4.9)          # P signal window, s relative to P
NOISE = (-12.5, -0.5)      # noise before P, s relative to P


def trace_times():
    """Start time of every trace, indexed like the SeisBench dataset the builder loaded (chunks in order)."""
    meta = pd.concat([pd.read_csv(OBS_META / f"metadata{c}.csv", usecols=["station_code", "trace_start_time"])
                      for c in CHUNKS], ignore_index=True)
    return meta


def main():
    split = "dev"
    rows = pd.read_csv(DATA / f"label_windows_{split}.csv")
    meta = trace_times()
    assert (meta.station_code.values[rows.trace.values] == rows.station.values).all(), "trace index mismatch"
    rows["month"] = pd.to_datetime(meta.trace_start_time.values[rows.trace.values]).strftime("%Y-%m")
    depth = pd.read_csv(DATA / "xo_stations.csv").groupby("station_code").elevation_m.first()
    rows["water_depth_m"] = -depth.reindex(rows.station).values

    with h5py.File(DATA / f"label_windows_{split}.hdf5") as f:
        history = f.attrs["history_s"]
        x = f["x"][:]
    x = x - x.mean(axis=1, keepdims=True)

    noise = np.where(rows.label.values == "noise")[0]
    f_noise, psd_noise = welch(x[noise], fs=SR, nperseg=1024, noverlap=512, axis=1)   # (n, f, 4)

    event = np.where(rows.label.values == "event")[0]
    p = np.round((history + rows.p_in_window_s.values[event]) * SR).astype(int)
    def gather(lo, hi):
        k = np.arange(int(round(lo * SR)), int(round(hi * SR)))
        return x[event[:, None], p[:, None] + k[None, :]]                               # (n, samples, 4)
    f_ev, psd_sig = welch(gather(*SIG), fs=SR, nperseg=256, noverlap=128, axis=1)
    _, psd_pre = welch(gather(*NOISE), fs=SR, nperseg=256, noverlap=128, axis=1)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"spectra_{split}.npz",
                        f_noise=f_noise, psd_noise=psd_noise.astype(np.float32), noise_rows=noise,
                        f_ev=f_ev, psd_sig=psd_sig.astype(np.float32), psd_pre=psd_pre.astype(np.float32),
                        event_rows=event)
    rows.to_csv(OUT / f"spectra_{split}_rows.csv", index=False)
    print(f"{len(noise)} noise windows, {len(event)} event windows -> {OUT / f'spectra_{split}.npz'}")


INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
ML_BINS = ((-9, 2), (2, 2.5), (2.5, 3), (3, 9))
ML_COLORS = ("#9ecae1", "#4292c6", "#2171b5", "#08306b")        # light -> dark = small -> large
BAND = (5, 20)                                                    # band the current models use


def plot(split="dev"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(OUT / f"spectra_{split}.npz")
    rows = pd.read_csv(OUT / f"spectra_{split}_rows.csv")
    fn, pn = z["f_noise"], z["psd_noise"][:, :, 0]
    nr = rows.iloc[z["noise_rows"]].reset_index(drop=True)
    fe, sig, pre = z["f_ev"], z["psd_sig"][:, :, 0], z["psd_pre"][:, :, 0]
    er = rows.iloc[z["event_rows"]].reset_index(drop=True)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    (a, b), (c, d) = ax
    keep = (fn >= 0.1) & (fn <= 45)

    # a. noise PSD per station, relative to its 5-15 Hz level
    st = pd.DataFrame(10 * np.log10(pn)).groupby(nr.station.values).median()
    ref = 10 * np.log10(pd.DataFrame(pn).groupby(nr.station.values).median().loc[:, (fn >= 5) & (fn < 15)].mean(1))
    rel = st.sub(ref, axis=0).loc[:, keep]
    for _, r in rel.iterrows():
        a.plot(fn[keep], r.values, color=MUTED, lw=0.5, alpha=0.45)
    a.plot(fn[keep], rel.median().values, color=INK, lw=2, label="median over stations")
    a.set_ylabel("noise power (dB, relative to the\nstation's own 5-15 Hz level)", color=INK, fontsize=9)
    a.set_title(f"a. Vertical noise, {rel.shape[0]} stations: microseism below 1 Hz dominates",
                loc="left", fontsize=10, color=INK)
    a.text(0.2, rel.median().values[np.argmin(abs(fn[keep] - 0.2))] + 4, "microseism", color=INK, fontsize=9)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")

    # b. winter minus summer, per-station-relative
    month = nr.month.str[5:]
    lv = pd.DataFrame(10 * np.log10(pn[:, keep]))
    lv = lv - lv.groupby(nr.station.values).transform("median")
    diff = lv[month.isin(["10", "11", "12", "01"]).values].median() - lv[month.isin(["06", "07", "08"]).values].median()
    b.plot(fn[keep], diff.values, color=INK, lw=1.6)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_ylabel("Oct-Jan minus Jun-Aug (dB)", color=INK, fontsize=9)
    b.set_title("b. Seasonal noise: winter storms (< 2 Hz), fin whale song (20-28 Hz)",
                loc="left", fontsize=10, color=INK)

    # c. P SNR spectrum by magnitude
    k = (fe >= 0.5) & (fe <= 45)
    snr = 10 * np.log10(sig / pre)
    for (lo, hi), col in zip(ML_BINS, ML_COLORS):
        m = ((er.ML >= lo) & (er.ML < hi)).values
        lab = f"ML < {hi}" if lo < -5 else (f"ML >= {lo}" if hi > 5 else f"ML {lo}-{hi}")
        c.plot(fe[k], np.median(snr[m][:, k], axis=0), color=col, lw=2, label=f"{lab} (n={m.sum()})")
    c.axhline(0, color=MUTED, lw=0.8)
    c.set_ylabel("median P SNR (dB)\nP to P+5 s vs the 12 s before P", color=INK, fontsize=9)
    c.set_title("c. Where the P energy stands out: 4-15 Hz", loc="left", fontsize=10, color=INK)
    c.legend(frameon=False, fontsize=8.5, loc="upper left")

    for axis in (a, b, c):
        axis.set_xscale("log")
        axis.set_xlim(0.1 if axis is not c else 0.5, 45)
        axis.axvspan(*BAND, color=GRID, alpha=0.5, lw=0)
        axis.set_xlabel("frequency (Hz)", color=INK, fontsize=9)
        axis.grid(color=GRID, lw=0.5, which="major")
    c.text(np.sqrt(BAND[0] * BAND[1]), c.get_ylim()[0] + 1, "current band", ha="center", color=MUTED, fontsize=8.5)

    # d. band grid
    edges = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
    lows, highs = edges[:-1], edges[1:]
    grid = np.full((len(highs), len(lows)), np.nan)
    for i, lo in enumerate(lows):
        for j, hi in enumerate(highs):
            if hi > lo:
                kb = (fe >= lo) & (fe < hi)
                grid[j, i] = (sig[:, kb].sum(1) / pre[:, kb].sum(1) > 2).mean()
    im = d.imshow(grid, origin="lower", cmap="Blues", vmin=0.4, vmax=0.95, aspect="auto")
    for i in range(len(lows)):
        for j in range(len(highs)):
            if np.isfinite(grid[j, i]):
                d.text(i, j, f"{grid[j, i]:.2f}"[1:], ha="center", va="center", fontsize=6.5,
                       color="white" if grid[j, i] > 0.8 else INK)
    d.add_patch(plt.Rectangle((lows.index(BAND[0]) - 0.5, highs.index(BAND[1]) - 0.5), 1, 1,
                              fill=False, ec="#D55E00", lw=2))
    d.set_xticks(range(len(lows)), lows, fontsize=8)
    d.set_yticks(range(len(highs)), highs, fontsize=8)
    d.set_xlabel("low corner (Hz)", color=INK, fontsize=9)
    d.set_ylabel("high corner (Hz)", color=INK, fontsize=9)
    d.set_title("d. Share of events with band P SNR > 2 (box: 5-20 Hz)", loc="left", fontsize=10, color=INK)
    fig.colorbar(im, ax=d, fraction=0.045, pad=0.02).ax.tick_params(labelsize=8)

    for axis in ax.flat:
        axis.tick_params(colors=INK, labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.suptitle(f"Alaska OBS ({split} split): {len(nr)} noise windows, {len(er)} event windows",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"spectra_{split}.png", dpi=150)
    print(f"-> {OUT / f'spectra_{split}.png'}")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        main()
    plot()
