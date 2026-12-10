"""
Tests coupling RECOVAR with an onset picker (AIC by default), on a dataset made by
build_ingv_dataset. The onset picker is chosen with --picker; see PICKERS.

Every pipeline gives at most one P pick per 60 s trace:

  stalta_pick               STA/LTA trigger, onset refined by the picker around the trigger.
                            The classical picker (scautopick with its AIC post-picker works
                            this way). Swept over the STA/LTA threshold.
  stalta_pick_recovar       The same candidate picks; the first one whose 30 s window, centred
                            on the pick, RECOVAR scores at or above a threshold is kept. Swept
                            over both thresholds.
  recovar_changepoint_pick  RECOVAR scores sliding 30 s windows; in the best one, the
                            changepoint of RECOVAR's latent sequence gives a coarse onset,
                            refined by the picker. Swept over the RECOVAR threshold.
  recovar_window_pick       As above, but the picker runs over the whole best window.
  recovar_coarse            The latent changepoint alone, without the picker.
  oracle_pick               The picker in a 7 s window holding the analyst pick at a random
                            2-5 s: its own accuracy, for reference (as in compare_pickers).

A pick is correct when within TOLERANCE_S of the analyst P pick. Precision is correct picks
over all picks (picks on noise traces, and badly timed picks on earthquake traces, are
false); recall is correct picks over earthquake traces.

    python -m aic_coupling.run_test aic_coupling/data/ingv2023_150ev --picker aic
"""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .pickers import (MODEL_WINDOW, Z, Recovar, aic_pick, multiscale_pick, picker_filter,  # noqa: E402
                      recovar_preprocess, sta_lta, triggers)

TOLERANCE_S = 0.5
STALTA_THRESHOLDS = np.round(np.arange(1.5, 15.01, 0.25), 2)
STALTA_OFF = 1.0
PICK_BEFORE_S, PICK_AFTER_S = 3.0, 1.5     # picker window around an STA/LTA trigger
RECOVAR_THRESHOLDS = np.round(np.linspace(0.0, 1.0, 201), 3)
SLIDING_STRIDE_S = 5.0                      # recovar_changepoint_pick: stride of its sliding windows
WINDOW_GRID_S = 0.5                         # pick-centred windows are snapped to this grid
ORACLE_WINDOW_S, ORACLE_JITTER_S = 7.0, (2.0, 5.0)

# Onset pickers: (filtered trace (samples, 3), i0, i1, sampling rate) -> onset sample in [i0, i1).
PICKERS = {
    "aic": ("AIC", lambda xf, i0, i1, sr: aic_pick(xf[:, Z], i0, i1)),
    "multiscale_loglik": ("multi-scale likelihood",
                          lambda xf, i0, i1, sr: multiscale_pick(xf[:, Z:Z + 1], i0, i1, sr)),
    # The likelihood at one scale: AIC with 8 consecutive samples as an 8-channel vector.
    "aic_block8": ("AIC on 8-sample blocks",
                   lambda xf, i0, i1, sr: multiscale_pick(xf[:, Z:Z + 1], i0, i1, sr, scales=(8,))),
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def load(prefix):
    prefix = str(prefix)
    meta = pd.read_csv(prefix + ".csv")
    with h5py.File(prefix + ".hdf5", "r") as f:
        x = f["waveforms"][()]
        attrs = dict(f.attrs)
    return x, meta, float(attrs["sampling_rate"]), int(attrs["pad_samples"]), int(attrs["trace_samples"])


# --------------------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------------------

def classical_candidates(xf, sr, pad, n, picker):
    """For every trace and STA/LTA threshold: the candidate picks, in time order."""
    rows = []
    for i in range(len(xf)):
        cf = sta_lta(xf[i][:, Z], sr)
        picked = {}                     # a trigger onset found at several thresholds is picked once
        for thr in STALTA_THRESHOLDS:
            for order, (on, peak) in enumerate(triggers(cf, thr, STALTA_OFF, pad, pad + n)):
                if on not in picked:
                    picked[on] = picker(xf[i], on - PICK_BEFORE_S * sr, on + PICK_AFTER_S * sr, sr)
                pick = picked[on]
                rows.append((i, thr, order, on, peak, pick if pick is not None else on))
    return pd.DataFrame(rows, columns=["trace", "stalta_threshold", "order", "trigger", "stalta_peak", "pick"])


def score_windows(recovar, x, sr, starts_per_trace):
    """RECOVAR scores and latent changepoints (samples from the window start) of the given windows."""
    scores, onsets = {}, {}
    batch, keys = [], []

    def flush():
        if batch:
            s, c = recovar(np.concatenate(batch))
            for key, si, ci in zip(keys, s, c):
                scores[key], onsets[key] = float(si), float(ci)
            batch.clear()
            keys.clear()

    for i, starts in starts_per_trace.items():
        starts = sorted(set(int(s) for s in starts))
        batch.append(recovar_preprocess(x[i], starts, sr))
        keys.extend((i, s) for s in starts)
        if len(keys) >= 512:
            flush()
    flush()
    return scores, onsets


def cached_score_windows(cache_path, x, sr, starts_per_trace):
    """
    score_windows, reusing the windows already scored in `cache_path` and adding the new
    ones to it. Delete the file after changing the model weights or RECOVAR's preprocessing.
    """
    scores, onsets = {}, {}
    if cache_path.exists():
        c = np.load(cache_path)
        for i, st, sc, on in zip(c["trace"], c["start"], c["score"], c["onset"]):
            scores[(int(i), int(st))], onsets[(int(i), int(st))] = float(sc), float(on)
    missing = {i: {int(st) for st in sts if (i, int(st)) not in scores} for i, sts in starts_per_trace.items()}
    missing = {i: sts for i, sts in missing.items() if sts}
    n_missing = sum(len(v) for v in missing.values())
    print(f"RECOVAR windows: {len(scores)} cached, {n_missing} to score", flush=True)
    if n_missing:
        new_scores, new_onsets = score_windows(Recovar(), x, sr, missing)
        scores.update(new_scores)
        onsets.update(new_onsets)
        keys = sorted(scores)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, trace=np.array([k[0] for k in keys]), start=np.array([k[1] for k in keys]),
                 score=np.array([scores[k] for k in keys]), onset=np.array([onsets[k] for k in keys]))
    return scores, onsets


def centred_start(pick, sr, total):
    grid = int(WINDOW_GRID_S * sr)
    start = int(round((pick - MODEL_WINDOW // 2) / grid) * grid)
    return min(max(start, 0), total - MODEL_WINDOW)


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------

def outcome(picks, p_samples, sr):
    """Precision and recall of one pick per trace (NaN for none)."""
    is_eq = ~np.isnan(p_samples)
    has_pick = ~np.isnan(picks)
    correct = is_eq & has_pick & (np.abs(picks - np.nan_to_num(p_samples)) <= TOLERANCE_S * sr)
    n_picks, n_correct = int(has_pick.sum()), int(correct.sum())
    precision = n_correct / n_picks if n_picks else 1.0
    recall = n_correct / int(is_eq.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n_picks": n_picks, "n_correct": n_correct,
            "n_noise_picks": int((has_pick & ~is_eq).sum()),
            "n_mistimed_picks": int((has_pick & is_eq & ~correct).sum())}


def residual_stats(picks, p_samples, s_samples, sr, mask=None):
    """Statistics of pick - P (s) over earthquake traces that got a pick (and are in `mask`)."""
    m = ~np.isnan(p_samples) & ~np.isnan(picks)
    if mask is not None:
        m &= mask
    r = (picks[m] - p_samples[m]) / sr
    near_s = np.abs(picks[m] - s_samples[m]) <= TOLERANCE_S * sr
    inside = np.abs(r) <= TOLERANCE_S
    return {
        "n": int(m.sum()),
        "within_0.1s": float(np.mean(np.abs(r) <= 0.1)),
        "within_0.2s": float(np.mean(np.abs(r) <= 0.2)),
        "within_0.5s": float(np.mean(inside)),
        "within_1.0s": float(np.mean(np.abs(r) <= 1.0)),
        "median_s": float(np.median(r[inside])) if inside.any() else np.nan,
        "mae_within_tol_s": float(np.mean(np.abs(r[inside]))) if inside.any() else np.nan,
        "std_within_tol_s": float(np.std(r[inside])) if inside.any() else np.nan,
        "share_on_s": float(np.mean(near_s)),
    }


def best_by_f1(results):
    return max(results, key=lambda r: r["f1"])


def bootstrap_f1(pick_sets, p_samples, events, sr, reference, n_boot=2000, seed=0):
    """
    F1 of each pipeline's picks over bootstrap resamples of whole events (an event's
    earthquake and noise traces are drawn together). Returns, per pipeline, the 95%
    interval of F1, and of its difference from `reference` with the share of resamples
    in which the pipeline is better.
    """
    codes = pd.factorize(events)[0]
    members = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    f1 = {name: np.empty(n_boot) for name in pick_sets}
    for b in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for name, picks in pick_sets.items():
            f1[name][b] = outcome(picks[idx], p_samples[idx], sr)["f1"]
    rows = []
    for name in pick_sets:
        diff = f1[name] - f1[reference]
        rows.append({"pipeline": name,
                     "f1_ci_low": np.percentile(f1[name], 2.5), "f1_ci_high": np.percentile(f1[name], 97.5),
                     f"diff_vs_{reference}_ci_low": np.percentile(diff, 2.5),
                     f"diff_vs_{reference}_ci_high": np.percentile(diff, 97.5),
                     f"share_better_than_{reference}": float(np.mean(diff > 0))})
    return pd.DataFrame(rows)


def pareto(points):
    """Upper envelope of (recall, precision) points: best precision at each recall or higher."""
    pts = sorted(points, key=lambda p: -p[0])
    out, best = [], -1.0
    for r, p in pts:
        if p > best:
            out.append((r, p))
            best = p
    return sorted(out)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def run(prefix, out_dir, picker_name):
    label, picker = PICKERS[picker_name]
    x, meta, sr, pad, n = load(prefix)
    total = x.shape[1]
    p = (meta["p_arrival_sample"].to_numpy() + pad)          # padded-trace coordinates
    s = (meta["s_arrival_sample"].to_numpy() + pad)
    is_eq = (meta["label"] == "eq").to_numpy()
    print(f"{len(meta)} traces: {is_eq.sum()} earthquake, {(~is_eq).sum()} noise, "
          f"{meta.event_id.nunique()} events, {meta.station.nunique()} stations", flush=True)

    # Classical candidates.
    xf = [picker_filter(x[i], sr) for i in range(len(x))]
    cand = classical_candidates(xf, sr, pad, n, picker)
    print(f"{len(cand)} STA/LTA candidates over {len(STALTA_THRESHOLDS)} thresholds", flush=True)

    # RECOVAR windows: centred on every candidate pick, and sliding over every trace.
    cand["window_start"] = [centred_start(pk, sr, total) for pk in cand["pick"]]
    sliding = [pad + int(k * SLIDING_STRIDE_S * sr)
               for k in range(int((n - MODEL_WINDOW) / (SLIDING_STRIDE_S * sr)) + 1)]
    starts = {i: set(sliding) for i in range(len(x))}
    for i, st in zip(cand["trace"], cand["window_start"]):
        starts[i].add(st)
    # Window scores don't depend on the picker: one cache for all pickers.
    scores, onsets = cached_score_windows(out_dir.parent / "recovar_windows.npz", x, sr, starts)
    cand["recovar_score"] = [scores[(i, st)] for i, st in zip(cand["trace"], cand["window_start"])]

    results = {}
    picks_at = {}

    # stalta_pick
    first = cand[cand.order == 0].set_index(["stalta_threshold", "trace"])["pick"]
    rows = []
    for thr in STALTA_THRESHOLDS:
        picks = np.full(len(x), np.nan)
        if thr in first.index.get_level_values(0):
            sel = first.loc[thr]
            picks[sel.index.to_numpy()] = sel.to_numpy()
        rows.append({"stalta_threshold": thr, **outcome(picks, p, sr)})
        picks_at[("stalta_pick", thr)] = picks
    results["stalta_pick"] = rows

    # stalta_pick_recovar
    rows = []
    for thr in STALTA_THRESHOLDS:
        c = cand[cand.stalta_threshold == thr].sort_values(["trace", "order"])
        for tau in RECOVAR_THRESHOLDS[::2]:
            # The first candidate of each trace that RECOVAR keeps.
            kept = c[c.recovar_score >= tau].groupby("trace")["pick"].first()
            picks = np.full(len(x), np.nan)
            picks[kept.index.to_numpy()] = kept.to_numpy()
            rows.append({"stalta_threshold": thr, "recovar_threshold": tau, **outcome(picks, p, sr)})
            picks_at[("stalta_pick_recovar", thr, tau)] = picks
    results["stalta_pick_recovar"] = rows

    # recovar_changepoint_pick and recovar_window_pick
    best_start = np.array([max(sliding, key=lambda st: scores[(i, st)]) for i in range(len(x))])
    best_score = np.array([scores[(i, st)] for i, st in enumerate(best_start)])
    coarse = np.array([st + onsets[(i, st)] for i, st in enumerate(best_start)])
    guided = np.array([picker(xf[i], coarse[i] - PICK_BEFORE_S * sr, coarse[i] + PICK_AFTER_S * sr, sr)
                       for i in range(len(x))], dtype=float)
    whole = np.array([picker(xf[i], st, st + MODEL_WINDOW, sr) for i, st in enumerate(best_start)],
                     dtype=float)
    for name, pk in (("recovar_changepoint_pick", guided), ("recovar_window_pick", whole), ("recovar_coarse", coarse)):
        rows = []
        for tau in RECOVAR_THRESHOLDS:
            picks = np.where(best_score >= tau, pk, np.nan)
            rows.append({"recovar_threshold": tau, **outcome(picks, p, sr)})
            picks_at[(name, tau)] = picks
        results[name] = rows

    # oracle_pick
    # Same windows as compare_pickers: P at a random 2-5 s of a 7 s window.
    eq_idx = np.where(is_eq)[0]
    oracle_start = np.round(p[eq_idx] - np.random.default_rng(0).uniform(*ORACLE_JITTER_S, len(eq_idx)) * sr)
    oracle = np.full(len(x), np.nan)
    for i, i0 in zip(eq_idx, oracle_start.astype(int)):
        pk = picker(xf[i], i0, i0 + int(ORACLE_WINDOW_S * sr), sr)
        oracle[i] = np.nan if pk is None else pk

    # Trace-level detection, ignoring pick times.
    stalta_max = np.array([sta_lta(t[:, Z], sr)[pad:pad + n].max() for t in xf])
    detection_auc = {"stalta_max": roc_auc_score(is_eq, stalta_max),
                     "recovar_best_window": roc_auc_score(is_eq, best_score)}

    # ----------------------------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, residuals, precise, best_picks = [], {}, [], {}
    precise_pick = is_eq & (meta["p_uncertainty_s"] <= 0.1).to_numpy()
    for name in ("stalta_pick", "stalta_pick_recovar", "recovar_changepoint_pick", "recovar_window_pick", "recovar_coarse"):
        b = best_by_f1(results[name])
        key = (name,) + tuple(b[k] for k in ("stalta_threshold", "recovar_threshold") if k in b)
        summary.append({"pipeline": name, **b, **{f"res_{k}": v for k, v in
                                                   residual_stats(picks_at[key], p, s, sr).items()}})
        precise.append({"pipeline": name, **residual_stats(picks_at[key], p, s, sr, precise_pick)})
        residuals[name] = (picks_at[key] - p) / sr
        best_picks[name] = picks_at[key]
    bootstrap = bootstrap_f1(best_picks, p, meta["event_id"].to_numpy(), sr, reference="stalta_pick")
    bootstrap.to_csv(out_dir / "bootstrap_f1.csv", index=False)
    # At the same recall as the classical picker's best F1: how precise is each pipeline?
    target = best_by_f1(results["stalta_pick"])["recall"]
    for row in summary:
        candidates = [r for r in results[row["pipeline"]] if r["recall"] >= target - 1e-9]
        row["precision_at_stalta_best_recall"] = max((r["precision"] for r in candidates), default=np.nan)
    summary.append({"pipeline": "oracle_pick", **{f"res_{k}": v for k, v in
                                                 residual_stats(oracle, p, s, sr).items()}})
    precise.append({"pipeline": "oracle_pick", **residual_stats(oracle, p, s, sr, precise_pick)})
    residuals["oracle_pick"] = (oracle - p) / sr
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False)
    precise = pd.DataFrame(precise)
    precise.to_csv(out_dir / "residuals_precise_picks.csv", index=False)
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(out_dir / f"sweep_{name}.csv", index=False)
    with open(out_dir / "detection_auc.json", "w") as f:
        json.dump(detection_auc, f, indent=2)

    # Per-trace results at each pipeline's best F1.
    per_trace = meta.copy()
    per_trace["recovar_best_window_score"] = best_score
    per_trace["recovar_coarse_onset_s"] = (coarse - pad) / sr
    per_trace["stalta_max"] = stalta_max
    for name in residuals:
        per_trace[f"residual_{name}_s"] = residuals[name]
    for name, picks in best_picks.items():
        per_trace[f"pick_{name}_s"] = (picks - pad) / sr      # seconds from the 60 s trace start
    per_trace.to_csv(out_dir / "per_trace.csv", index=False)

    plot_pr(results, out_dir / "precision_recall.png", label)
    plot_residuals(residuals, out_dir / "residuals.png", label)
    np.savez(out_dir / "arrays.npz", best_start=best_start, best_score=best_score, coarse=coarse,
             guided=guided, whole=whole, oracle=oracle)

    pd.set_option("display.width", 200)
    cols = ["pipeline", "stalta_threshold", "recovar_threshold", "precision", "recall", "f1",
            "n_noise_picks", "n_mistimed_picks", "precision_at_stalta_best_recall",
            "res_within_0.1s", "res_within_0.2s", "res_within_0.5s", "res_median_s", "res_mae_within_tol_s",
            "res_share_on_s"]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))
    print(f"Residuals at best F1, on the {precise_pick.sum()} earthquake traces whose analyst pick is ±0.1 s:")
    print(precise.round(3).to_string(index=False))
    print("F1 at best thresholds, bootstrapped over events (95% intervals):")
    print(bootstrap.round(3).to_string(index=False))
    print("Detection AUC (trace level, timing ignored):", {k: round(v, 3) for k, v in detection_auc.items()})
    print(f"Wrote results to {out_dir}")


def plot_pr(results, path, label):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    styles = {"stalta_pick": (f"STA/LTA → {label}", "#4c72b0"),
              "stalta_pick_recovar": (f"STA/LTA → {label} → RECOVAR filter", "#dd8452"),
              "recovar_changepoint_pick": (f"RECOVAR → latent changepoint → {label}", "#55a868"),
              "recovar_window_pick": (f"RECOVAR → {label} on whole window", "#8c8c8c")}
    for name, (label, color) in styles.items():
        pts = pareto([(r["recall"], r["precision"]) for r in results[name] if r["n_picks"] > 0])
        ax.plot([q[0] for q in pts], [q[1] for q in pts], label=label, color=color, lw=2)
        b = best_by_f1(results[name])
        ax.scatter([b["recall"]], [b["precision"]], color=color, zorder=3, s=30)
    ax.set_xlabel(f"Recall (P pick within ±{TOLERANCE_S} s)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"Picking with {label}: precision vs recall (dots: best F1)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(residuals, path, label):
    names = ["stalta_pick", "stalta_pick_recovar", "recovar_window_pick", "recovar_changepoint_pick", "oracle_pick"]
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2), sharey=True)
    bins = np.arange(-2.0, 2.01, 0.05)
    for ax, name in zip(axes, names):
        r = residuals[name]
        r = r[~np.isnan(r)]
        ax.hist(np.clip(r, -2, 2), bins=bins, color="#4c72b0")
        ax.axvspan(-TOLERANCE_S, TOLERANCE_S, color="#55a868", alpha=0.1)
        ax.set_title(f"{name}\n{np.mean(np.abs(r) <= 0.2):.0%} within ±0.2 s (n={len(r)})", fontsize=9)
        ax.set_xlabel("pick − analyst P (s), clipped to ±2")
    axes[0].set_ylabel("earthquake traces")
    fig.suptitle(f"Onset picker: {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset path without extension, e.g. aic_coupling/data/ingv2023_150ev")
    parser.add_argument("--picker", choices=sorted(PICKERS), default="aic")
    parser.add_argument("--out", default=None,
                        help="results folder (default: aic_coupling/results/<dataset>/<picker>); the RECOVAR "
                             "window cache is kept in its parent folder")
    args = parser.parse_args()
    out = Path(args.out) if args.out else (Path(__file__).resolve().parent / "results" / Path(args.dataset).name
                                           / args.picker)
    run(args.dataset, out, args.picker)
