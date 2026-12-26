"""
RECOVAR as it is meant to be used, a window detector: one score per 3 s window (the Rutford
model, 1000 Hz), on labelled windows of one test day. No picking, no QuakeMigrate.

Event windows: a catalogued icequake (Kufner et al. 2021) within MAX_KM hypocentral distance
of the station, its predicted P placed at a random 0.3-1.2 s into the window (S then follows
inside it); no other catalogued P or S in the window.

Noise windows, two sets (the catalogue lists only ~1 in 10 of the real events, so windows away
from catalogued events alone still hold many icequakes):
  catalogue-clean  no catalogued arrival within 3 s of the window
  strict           also no STA/LTA QuakeMigrate detection (rutford_qm, 100 chance events a
                   day) with origin from 2 s before to 5 s after the window start, i.e. none
                   whose arrivals can reach the window. This set is cleaned with STA/LTA's help,
                   so it favours STA/LTA in the reference comparison. Only on days with a
                   STA/LTA QuakeMigrate detect run (2019-01-20).

Scores, for each model given: RECOVAR's default window score (agreement_score, lag-weighted),
and the per-step agreement at lag 0 (the product of two members' aligned representations, each
channel demeaned over the window, averaged over channels and the 10 member pairs) aggregated over
the 94 latent steps by the mean of the k largest steps (k = 94: the mean, the lag-0 score; k = 1:
the maximum). Two forms of the per-step agreement: "cov" as above, "norm" with every channel
also scaled to unit RMS over the window, as in the alignment loss. As a reference, the maximum of
a centred STA/LTA (vertical, 10-200 Hz, 0.01/0.25 s) in the window. ROC AUC per noise set, by
magnitude; the AUC table goes to label_check_auc_<day>.csv.

Longer models (the 6 s, 6000-sample ones) see a window centred on the same point as the 3 s
window, extended by c = 1.5 s on each side (event P then at 1.8-2.7 s). With such a model in
the run, every rule above is applied to the extended span [w0 - c, w0 + 3 + c] instead of
[w0, w0 + 3], so all models score the same windows; a "stalta_<len>s" column then gives the
STA/LTA maximum over the longer window too. With 3 s models only, the windows and rules are
exactly the original ones. Each checkpoint is built from its run's config.json (architecture,
alignment head).

--stations N: windows hold the station and its N - 1 nearest neighbours side by side (3N channels,
rutford_stations); a model with 3 input channels sees the station's own only, so single- and
multi-station models score the same windows. Rules and event selection stay those of the station
itself; a window with a gap at any of the N stations is left out. Two STA/LTA references use all
N stations: "stalta_mean<N>", the mean of the stations' window maxima, and "stalta_stack<N>", the
window maximum of their averaged STA/LTA (no moveout correction; moveouts are 0.1-0.4 s). A
3-channel model is also run on each station and combined the same two ways: "<score>_mean<N>",
the mean of the stations' scores, and "<form>_k<k>_stack<N>", the top-k score of their averaged
per-step agreement.

    python -m experiment_scripts.rutford.rutford_label_check --weights <ep.h5> [<ep_k1.h5> ...] --day 2019-01-21 [--stations 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read
from scipy.signal import butter, find_peaks, sosfiltfilt

from data_preparation.rutford.build_rutford_continuous import OUT as CONTINUOUS
from data_preparation.rutford.build_rutford_training import SR
from .rutford_curve_check import RESULTS
from experiment_scripts.label_checks import auc
from data_preparation.sta_lta import centred_sta_lta
from data_preparation.rutford.rutford_catalogue import load_catalogue, travel_times
from .scan_rutford import WINDOW, bandpass
from experiment_scripts.label_checks import load_run_model, model_scores, top_k_scores
from data_preparation.rutford.rutford_stations import by_distance, group, stacked

MAX_KM = 3.5
PAD = 1000                      # samples of context on each side for the band-pass
RUNS = CONTINUOUS.parent / "rutford_qm" / "runs"
STALTA_THRESHOLD_100 = 1.573    # rutford_compare: STA/LTA coalescence at 100 chance events a day (2019-01-20)
ML_BINS = ((-2.0, -1.4), (-1.4, -1.1), (-1.1, -0.3))


def qm_detections(day, threshold):
    """STA/LTA QuakeMigrate detection times (s after the day start), or None without a detect run."""
    jday = pd.Timestamp(day).dayofyear
    path = RUNS / "stalta" / "detect" / "scanmseed" / f"{pd.Timestamp(day).year}_{jday:03d}.scanmseed"
    if not path.exists():
        return None
    st = read(str(path))
    st.merge(method=-1)
    coa = st.select(station="COA")[0]
    idx, _ = find_peaks(coa.data / 1e5, height=threshold, distance=int(0.4 * coa.stats.sampling_rate))
    return np.sort(coa.times()[idx] + (coa.stats.starttime.timestamp - pd.Timestamp(day, tz="UTC").timestamp()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", required=True, help="one or more models; scores are tagged by file stem")
    parser.add_argument("--day", default="2019-01-20")
    parser.add_argument("--n", type=int, default=2000, help="windows per class")
    parser.add_argument("--tag", default="", help="suffix for the output files, to keep runs apart")
    parser.add_argument("--stations", type=int, default=1, help="the station and its nearest neighbours, side by side")
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    cat, stations = load_catalogue()
    day0 = pd.Timestamp(args.day, tz="UTC")
    cat = cat[(cat.time >= day0 - pd.Timedelta(seconds=30)) & (cat.time < day0 + pd.Timedelta(days=1, seconds=30))].reset_index(drop=True)
    det = qm_detections(args.day, STALTA_THRESHOLD_100)
    names = sorted(set(stations.name) & {p.stem for p in (CONTINUOUS / args.day).glob("*.mseed")})
    neighbours = by_distance(args.day)
    per_station = int(np.ceil(args.n / len(names)))

    models = {Path(w).stem: load_run_model(w) for w in args.weights}
    lengths = sorted({m.N_TIMESTEPS for m in models.values()} | {WINDOW})
    ext = (lengths[-1] - WINDOW) // 2           # samples added on each side for the longest model
    c = ext / SR
    kinds = ("catalogue-clean",) if det is None else ("catalogue-clean", "strict")
    sos = butter(4, [10, 200], btype="band", fs=SR, output="sos")
    rows = []
    for name in names:
        st = stations[stations.name == name].iloc[0]
        tp, ts, dist = travel_times(cat, st)
        o = (cat.time - day0).dt.total_seconds().values
        p, s = o + tp.values, o + ts.values
        arrivals = np.sort(np.r_[p, s])
        grouped = group(args.day, name, args.stations, neighbours[name])
        t0, raw, gap = stacked(args.day, grouped)
        wt0 = (pd.Timestamp(str(t0)) - day0).total_seconds()

        def clear(a, b, times):
            j = np.searchsorted(times, a)
            return j >= len(times) or times[j] > b

        starts, labels, mls = [], [], []
        # Event windows.
        cand = np.where((dist.values <= MAX_KM) & (p > 5) & (p < 86395))[0]
        rng.shuffle(cand)
        for k in cand:
            w0 = p[k] - rng.uniform(0.3, 1.2)
            others = arrivals[(arrivals > w0 - c - 0.5) & (arrivals < w0 + 3 + c + 0.5)]
            if len(others) > 2:            # only this event's own P and S
                continue
            starts.append(w0); labels.append("event"); mls.append(cat.ML.iloc[k])
            if labels.count("event") >= per_station:
                break
        # Noise windows.
        for kind in kinds:
            n = 0
            for w0 in rng.uniform(5, 86390, 200 * per_station):
                if not clear(w0 - c - 3, w0 + c + 6, arrivals):
                    continue
                if kind == "strict" and not clear(w0 - c - 5, w0 + c + 2, det):
                    continue
                starts.append(w0); labels.append(kind); mls.append(np.nan)
                n += 1
                if n >= per_station:
                    break

        # Every window is centred on w0 + 1.5 s; one of n samples spans [mid - n/2, mid + n/2).
        w, keep = {n: [] for n in lengths}, []
        for i, w0 in enumerate(starts):
            i0 = int(round((w0 - wt0) * SR))
            lo, hi = i0 - ext - PAD, i0 + WINDOW + ext + PAD
            if lo < 0 or hi > len(raw) or gap[lo:hi].any():
                continue
            seg = raw[lo:hi].astype(np.float64)
            xf = bandpass(seg)
            sls = [centred_sta_lta(sosfiltfilt(sos, z - z.mean()), 11, 251) for z in seg[:, 2::3].T]
            mid = PAD + ext + WINDOW // 2
            for n in lengths:
                w[n].append(xf[mid - n // 2:mid + n // 2])
            refs = {f"stalta_{n / SR:g}s" if n != WINDOW else "stalta": sls[0][mid - n // 2:mid + n // 2].max()
                    for n in lengths}
            if len(sls) > 1:
                part = slice(mid - WINDOW // 2, mid + WINDOW // 2)
                refs[f"stalta_mean{len(sls)}"] = np.mean([sl[part].max() for sl in sls])
                refs[f"stalta_stack{len(sls)}"] = np.mean([sl[part] for sl in sls], axis=0).max()
            keep.append((i, refs))
        for n in lengths:
            w[n] = np.stack(w[n]).astype(np.float32)
            w[n] -= w[n].mean(axis=1, keepdims=True)
            w[n] /= 1e-37 + np.sqrt(np.sum(np.square(w[n]), axis=1, keepdims=True))
        cols = {}
        for tag, model in models.items():
            x = w[model.N_TIMESTEPS]
            # One result per group of model.N_CHANNELS channels: per station for a 3-channel model
            # on multi-station windows, the station itself first.
            per = [model_scores(model, x[:, :, i:i + model.N_CHANNELS])
                   for i in range(0, x.shape[2], model.N_CHANNELS)]
            scores = [{"weighted": weighted, **top_k_scores(curves)} for weighted, curves in per]
            for score, v in scores[0].items():
                cols[f"{tag}:{score}"] = v
            if len(per) > 1:
                for score in scores[0]:
                    cols[f"{tag}:{score}_mean{len(per)}"] = np.mean([s[score] for s in scores], axis=0)
                stack = {form: np.mean([curves[form] for _, curves in per], axis=0) for form in per[0][1]}
                for score, v in top_k_scores(stack).items():
                    cols[f"{tag}:{score}_stack{len(per)}"] = v
        for n_kept, (i, refs) in enumerate(keep):
            rows.append({"station": name, "label": labels[i], "ML": mls[i], **refs,
                         **{col: v[n_kept] for col, v in cols.items()}})
        print(f"{name}: {sum(r['station'] == name for r in rows)} windows", flush=True)

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    df.to_csv(RESULTS / f"label_check_{args.day}{suffix}.csv", index=False)
    ev = df[df.label == "event"]
    print(f"\n{len(ev)} event windows; noise: " + ", ".join(f"{(df.label == k).sum()} {k}" for k in kinds))
    table = []
    for kind in kinds:
        no = df[df.label == kind]
        for col in [c for c in df.columns if ":" in c or c.startswith("stalta")]:
            row = {"noise": kind, "score": col, "all": auc(ev[col], no[col])}
            for lo, hi in ML_BINS:
                m = (ev.ML >= lo) & (ev.ML < hi)
                row[f"ML [{lo},{hi}) n={m.sum()}"] = auc(ev[col][m], no[col])
            table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(RESULTS / f"label_check_auc_{args.day}{suffix}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
