"""
Window-level detection check on the Alaska OBS label-check windows (build_obs_alaska): 30 s
windows with an analyst-picked P 3-12 s in ("event") against windows that end 4-5 s before the
P of the same traces ("noise", no other dataset event due at the station). ROC AUC of each score,
overall and by magnitude and by the event's own P signal-to-noise ratio. Choices (score forms,
STA/LTA settings) are made on the dev split and reported on the test split.

Scores:
- RECOVAR checkpoints (--weights): the 35 s around the window band-passed in the Fourier domain
  (the band of the checkpoint's run, 1-20 Hz by default), the 30 s window cropped, demeaned and
  normalized per channel, as in training (Z, 1, 2);
  runs trained on other inputs (RunConfig.inputs, e.g. "cmi") read them from label_<inputs>_inputs_<split>.npy
  (obs_cmi_inputs);
  the forms of rutford_label_check (original "weighted", top-k mean of per-step covariance "cov"
  or correlation "norm").
- STA/LTA on Z: Butterworth band-pass (zero phase) over the stored 10 s of history and the window,
  STA over the next nsta samples / LTA over the previous nlta samples; the maximum over the window.
  A grid of bands, STA and LTA lengths; the column name says which ("stalta_2-20Hz_1s_10s").
- Supervised pickers (obs_picker_scores, if its file exists): PickBlue and land PhaseNet models.
- The KL statistic that weights the reconstruction loss (obs_kl_weights.window_weight) on the 5-20 Hz
  model input, as a detector on its own: its maximum, mean and 95th percentile over the window
  ("klweight_5-20Hz:p95"), the baseline the KL-weighted models must beat.

P SNR: rms of the 1-20 Hz Z trace over 3 s after the P over its rms over 5 s before it.

    python -m experiment_scripts.obs.obs_label_check --weights <ep.h5> [<ep2.h5> ...] [--tag t] [--set other]
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from experiment_scripts.label_checks import auc
from data_preparation.sta_lta import centred_sta_lta
from experiment_scripts.label_checks import load_run_model, model_scores, top_k_scores

HERE = Path(__file__).resolve().parents[2]
WINDOWS = HERE / "data" / "obs_alaska"
RESULTS = HERE / "results" / "obs_alaska"
BAND = (1.0, 20.0)
CONTEXT = 2.5                       # s band-passed on each side of the window, as in training (35 s pieces)
STALTA_BANDS = ((1.0, 20.0), (2.0, 20.0), (5.0, 20.0), (5.0, 40.0), (10.0, 40.0))
STALTA_STA = (0.5, 1.0, 2.0, 3.0, 4.0)
STALTA_LTA = (5.0, 10.0)
ML_BINS = ((-9, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 9))
SNR_BINS = ((0, 1.5), (1.5, 3.0), (3.0, np.inf))


def run_band(weights):
    """((freqmin, freqmax), inputs source or None) of the run a checkpoint belongs to (its config.json)."""
    config = next(d / "config.json" for d in Path(weights).parents if (d / "config.json").exists())
    with open(config) as f:
        d = json.load(f)
    return (d["data"]["freqmin"], d["data"]["freqmax"]), d.get("inputs")


def recovar_inputs(x, sr, history, window, band=BAND):
    """(n, window samples, 3) model inputs from the stored segments (n, samples, Z12H)."""
    c, w0 = int(CONTEXT * sr), int(history * sr)
    piece = x[:, w0 - c:w0 + window + c, :3].astype(np.float64)
    xw = np.fft.rfft(piece, axis=1)
    f = np.fft.rfftfreq(piece.shape[1], 1.0 / sr)
    xw[:, (f < band[0]) | (f > band[1]), :] = 0
    out = np.fft.irfft(xw, n=piece.shape[1], axis=1)[:, c:c + window]
    out -= out.mean(axis=1, keepdims=True)
    out /= 1e-37 + np.sqrt(np.sum(out ** 2, axis=1, keepdims=True))
    return out.astype(np.float32)


def stalta_scores(x, sr, history, window):
    z = x[:, :, 0].astype(np.float64)
    z -= z.mean(axis=1, keepdims=True)
    w0, w1 = int(history * sr), int(history * sr) + window
    out = {}
    for lo, hi in STALTA_BANDS:
        zf = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), z, axis=1)
        for sta in STALTA_STA:
            for lta in STALTA_LTA:
                nsta, nlta = int(sta * sr), int(lta * sr)
                out[f"stalta_{lo:g}-{hi:g}Hz_{sta:g}s_{lta:g}s"] = np.array(
                    [centred_sta_lta(t, nsta, nlta)[w0:w1 - nsta].max() for t in zf])
    return out


def p_snr(x, meta, sr, history):
    sos = butter(4, BAND, btype="band", fs=sr, output="sos")
    z = sosfiltfilt(sos, x[:, :, 0] - x[:, :, 0].mean(axis=1, keepdims=True), axis=1)
    snr = np.full(len(x), np.nan)
    for j in np.where(meta.label.values == "event")[0]:
        p = int(round((history + meta.p_in_window_s.values[j]) * sr))
        snr[j] = np.sqrt(np.mean(z[j, p:p + int(3 * sr)] ** 2) / np.mean(z[j, p - int(5 * sr):p] ** 2))
    return snr


def auc_table(df):
    ev, no = df[df.label == "event"], df[df.label == "noise"]
    rows = []
    for col in [c for c in df.columns if ":" in c or c.startswith("stalta")]:
        row = {"score": col, "all": auc(ev[col], no[col])}
        for name, key, bins in (("ML", "ML", ML_BINS), ("SNR", "p_snr", SNR_BINS)):
            for lo, hi in bins:
                m = (ev[key] >= lo) & (ev[key] < hi)
                row[f"{name} [{lo:g},{hi:g}) n={m.sum()}"] = auc(ev[col][m], no[col])
        rows.append(row)
    return pd.DataFrame(rows)


KL_BAND = (5, 20)


def kl_weight_scores(x, sr, history, window, band, processes=12):
    from multiprocessing import Pool
    from .obs_kl_weights import window_weight
    with Pool(processes) as pool:
        c = np.array(pool.map(window_weight, list(recovar_inputs(x, sr, history, window, band)), chunksize=64))
    name = f"klweight_{band[0]:g}-{band[1]:g}Hz"
    return {f"{name}:max": c.max(1), f"{name}:mean": c.mean(1), f"{name}:p95": np.percentile(c, 95, axis=1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="*", default=[])
    parser.add_argument("--tag", default="")
    parser.add_argument("--set", default="alaska", help="label windows: alaska (dev, test) or other (build_obs_other)")
    args = parser.parse_args()
    global WINDOWS, RESULTS
    from data_preparation.obs.build_obs_other import LABEL_SETS
    folder, splits = LABEL_SETS[args.set]
    WINDOWS, RESULTS = HERE / "data" / folder, HERE / "results" / folder
    RESULTS.mkdir(parents=True, exist_ok=True)
    models = {Path(w).stem: (load_run_model(w), *run_band(w)) for w in args.weights}
    suffix = f"_{args.tag}" if args.tag else ""
    for split in splits:
        meta = pd.read_csv(WINDOWS / f"label_windows_{split}.csv")
        with h5py.File(WINDOWS / f"label_windows_{split}.hdf5", "r") as f:
            x, sr = f["x"][:], float(f.attrs["sampling_rate"])
            history, window = float(f.attrs["history_s"]), int(f.attrs["window_s"] * sr)
        meta["p_snr"] = p_snr(x, meta, sr, history)
        cols = stalta_scores(x, sr, history, window)
        cols.update(kl_weight_scores(x, sr, history, window, KL_BAND))
        for tag, (model, band, inputs) in models.items():
            xin = (recovar_inputs(x, sr, history, window, band) if inputs is None
                   else np.load(WINDOWS / f"label_{inputs}_inputs_{split}.npy").astype(np.float32))
            weighted, curves = model_scores(model, xin)
            for score, v in {"weighted": weighted, **top_k_scores(curves)}.items():
                cols[f"{tag}:{score}"] = v
        df = pd.concat([meta, pd.DataFrame(cols)], axis=1)
        pickers = RESULTS / f"pickers_{split}.csv"
        if pickers.exists():
            df = pd.concat([df, pd.read_csv(pickers)], axis=1)
        df.to_csv(RESULTS / f"scores_{split}{suffix}.csv", index=False)
        table = auc_table(df)
        table.to_csv(RESULTS / f"auc_{split}{suffix}.csv", index=False)
        print(f"\n{split}: {(df.label == 'event').sum()} event and {(df.label == 'noise').sum()} noise windows")
        with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
            print(table.to_string(index=False))


if __name__ == "__main__":
    main()
