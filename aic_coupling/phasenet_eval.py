"""
PhaseNet against, and coupled with, RECOVAR, scored like the other pipelines (one P pick
per trace, correct within 0.5 s of the analyst pick). Uses the probabilities saved by
phasenet_annotate, and the results run_test saved for the aic and aic_block8 pickers.

For each PhaseNet model (weights):
  phasenet                 the trace's highest P probability is the pick, kept when it reaches
                           a threshold (swept).
  recovar_phasenet         RECOVAR detects (its best sliding window scores at or above a
                           threshold); the pick is the highest P probability in that window.
  phasenet_recovar_filter  PhaseNet's pick, kept when its probability and RECOVAR's score of
                           the 30 s window centred on it both reach their thresholds.
And the picker alone: the highest P probability inside the same fixed windows as timing.py.

    python -m aic_coupling.phasenet_eval aic_coupling/data/ingv2023_150ev --weights stead instance
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .pickers import MODEL_WINDOW, Z, aic_pick, multiscale_pick, picker_filter  # noqa: E402
from .run_test import (RECOVAR_THRESHOLDS, best_by_f1, bootstrap_f1, cached_score_windows,  # noqa: E402
                       centred_start, load, outcome, pareto)
from .timing import WINDOWS, paired, timing_stats  # noqa: E402

PROB_THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)
REFERENCES = {"STA/LTA → AIC (baseline)": ("aic", "stalta_pick", "#4c72b0"),
              "RECOVAR → AIC 8-block on window": ("aic_block8", "recovar_window_pick", "#55a868")}
WEIGHT_COLORS = {"stead": "#dd8452", "instance": "#8172b3", "original": "#c44e52"}


def run(prefix, results_dir, weights_list):
    x, meta, sr, pad, n = load(prefix)
    is_eq = (meta["label"] == "eq").to_numpy()
    p = meta["p_arrival_sample"].to_numpy() + pad
    p_s = meta["p_arrival_sample"].to_numpy() / sr                # seconds from the trace start
    precise = is_eq & (meta["p_uncertainty_s"] <= 0.1).to_numpy()
    if not precise.any():
        precise = is_eq.copy()      # no pick uncertainties (e.g. ISC picks): use every earthquake trace
    subset_label = "±0.1 s analyst picks" if (meta["p_uncertainty_s"] <= 0.1).any() else "all earthquake traces"
    events = meta["event_id"].to_numpy()
    arrays = np.load(results_dir / "aic" / "arrays.npz")
    best_start, best_score = arrays["best_start"], arrays["best_score"]
    ref_trace = {k: pd.read_csv(results_dir / pk / "per_trace.csv") for k, (pk, _, _) in REFERENCES.items()}

    # Picks in seconds from the trace start, at each pipeline's best F1; sweeps for the curves.
    best_picks, sweeps, best_rows = {}, {}, []
    for label, (pk, pipeline, _) in REFERENCES.items():
        best_picks[label] = ref_trace[label][f"pick_{pipeline}_s"].to_numpy()
        sweeps[label] = pd.read_csv(results_dir / pk / f"sweep_{pipeline}.csv")
    detection = {"STA/LTA max": ref_trace["STA/LTA → AIC (baseline)"]["stalta_max"].to_numpy(),
                 "RECOVAR best window": best_score}

    window_picks = {}
    for w in weights_list:
        prob = np.load(results_dir / f"phasenet_{w}.npz")["p"]
        trace_part = prob[:, pad:pad + n]
        pn_pick = pad + trace_part.argmax(axis=1)
        pn_max = trace_part.max(axis=1)
        detection[f"PhaseNet ({w}) max P"] = pn_max
        in_window = np.array([best_start[i] + prob[i, best_start[i]:best_start[i] + MODEL_WINDOW].argmax()
                              for i in range(len(x))])
        starts = {i: {centred_start(pk, sr, x.shape[1])} for i, pk in enumerate(pn_pick)}
        scores, _ = cached_score_windows(results_dir / "recovar_windows.npz", x, sr, starts)
        filt_score = np.array([scores[(i, next(iter(starts[i])))] for i in range(len(x))])

        def sweep(name, picks_s, gates):
            rows, picks_at = [], {}
            for key, keep in gates:
                pk = np.where(keep, picks_s, np.nan)
                rows.append({**key, **outcome(pk, p_s, 1.0)})
                picks_at[tuple(key.values())] = pk
            b = best_by_f1(rows)
            label = f"{name} ({w})"
            sweeps[label] = pd.DataFrame(rows)
            best_picks[label] = picks_at[tuple(v for k, v in b.items() if k.endswith("threshold"))]
            best_rows.append({"pipeline": label, **b})

        sweep("PhaseNet", (pn_pick - pad) / sr,
              [({"phasenet_threshold": t}, pn_max >= t) for t in PROB_THRESHOLDS])
        sweep("RECOVAR → PhaseNet on window", (in_window - pad) / sr,
              [({"recovar_threshold": t}, best_score >= t) for t in RECOVAR_THRESHOLDS])
        sweep("PhaseNet → RECOVAR filter", (pn_pick - pad) / sr,
              [({"phasenet_threshold": a, "recovar_threshold": b}, (pn_max >= a) & (filt_score >= b))
               for a in PROB_THRESHOLDS[::2] for b in RECOVAR_THRESHOLDS[::4]])
        window_picks[w] = prob

    for label in REFERENCES:
        best_rows.insert(0, {"pipeline": label, **outcome(best_picks[label], p_s, 1.0)})
    summary = pd.DataFrame(best_rows)
    boot = [bootstrap_f1(best_picks, p_s, events, 1.0, reference=ref).set_index("pipeline")
            for ref in REFERENCES]
    for b, ref in zip(boot, REFERENCES):
        summary = summary.join(b.filter(like="diff_vs").rename(columns=lambda c, ref=ref: c.replace(
            f"diff_vs_{ref}", "diff_vs_" + ("baseline" if "STA" in ref else "recovar_block8"))), on="pipeline")
    summary = summary.join(boot[0][["f1_ci_low", "f1_ci_high"]], on="pipeline")

    # Timing of the pipelines at best F1.
    timing_rows, pair_rows = [], []
    base = best_picks["STA/LTA → AIC (baseline)"] - p_s
    for label, picks in best_picks.items():
        r = picks - p_s
        for subset, mask in (("all", is_eq), ("precise", precise)):
            timing_rows.append({"pipeline": label, "picks": subset, **timing_stats(r[mask])})
            pair_rows.append({"pipeline": label, "picks": subset, **paired(base[mask], r[mask], events[mask])})

    # The pickers alone, on the same fixed windows as timing.py.
    eq = np.where(is_eq)[0]
    z = [picker_filter(x[i], sr)[:, Z:Z + 1] for i in eq]
    picker_rows = []
    picker_res = {}
    for wname, (length, jitter) in WINDOWS.items():
        i0 = np.round(p[eq] - np.random.default_rng(0).uniform(*jitter, len(eq)) * sr).astype(int)
        i1 = i0 + int(length * sr)
        res = {"AIC": np.array([aic_pick(z[j][:, 0], i0[j], i1[j]) for j in range(len(eq))], float),
               "AIC 8-block, all offsets": np.array(
                   [multiscale_pick(z[j], i0[j], i1[j], sr, scales=(8,), all_offsets=True)
                    for j in range(len(eq))], float)}
        for w, prob in window_picks.items():
            res[f"PhaseNet ({w})"] = np.array([i0[j] + prob[i, i0[j]:i1[j]].argmax()
                                               for j, i in enumerate(eq)], float)
        for name, pk in res.items():
            r = (pk - p[eq]) / sr
            picker_res[(wname, name)] = r
            for subset, mask in (("all", np.ones(len(eq), bool)), ("precise", precise[eq])):
                picker_rows.append({"window": wname, "picker": name, "picks": subset, **timing_stats(r[mask]),
                                    **{f"vs_aic_{k}": v for k, v in paired(
                                        picker_res[(wname, "AIC")][mask], r[mask], events[eq][mask]).items()
                                       if k in ("n_both", "mae_diff_ci_low", "mae_diff_ci_high")}})

    det = {k: roc_auc_score(is_eq, v) for k, v in detection.items()}
    timing_df, pair_df, picker_df = pd.DataFrame(timing_rows), pd.DataFrame(pair_rows), pd.DataFrame(picker_rows)
    summary.to_csv(results_dir / "phasenet_pipelines.csv", index=False)
    timing_df.merge(pair_df[["pipeline", "picks", "n_both", "mae_diff_ci_low", "mae_diff_ci_high"]],
                    on=["pipeline", "picks"]).to_csv(results_dir / "phasenet_pipelines_timing.csv", index=False)
    picker_df.to_csv(results_dir / "phasenet_pickers_timing.csv", index=False)
    pd.Series(det).to_csv(results_dir / "phasenet_detection_auc.csv", header=["roc_auc"])
    plot(sweeps, best_picks, p_s, precise, results_dir / "phasenet.png", subset_label)

    pd.set_option("display.width", 230)
    print("=== Pipelines at best F1 (95% intervals: event bootstrap of the F1 difference)")
    cols = ["pipeline", "phasenet_threshold", "recovar_threshold", "precision", "recall", "f1", "n_noise_picks",
            "n_mistimed_picks", "diff_vs_baseline_ci_low", "diff_vs_baseline_ci_high",
            "diff_vs_recovar_block8_ci_low", "diff_vs_recovar_block8_ci_high"]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))
    tcols = ["n_correct", "within_0.05s", "within_0.1s", "within_0.2s", "bias_s", "std_s", "mae_s"]
    print(f"\n=== Pipeline timing at best F1, {subset_label} (shares include traces with no pick)")
    t = timing_df[timing_df.picks == "precise"].merge(
        pair_df[pair_df.picks == "precise"][["pipeline", "n_both", "mae_diff_ci_low", "mae_diff_ci_high"]],
        on="pipeline")
    print(t[["pipeline"] + tcols + ["n_both", "mae_diff_ci_low", "mae_diff_ci_high"]].round(3).to_string(index=False))
    print(f"\n=== Pickers alone on fixed windows, {subset_label} (vs AIC: mean |r| difference, both correct)")
    t = picker_df[picker_df.picks == "precise"]
    print(t[["window", "picker"] + tcols + ["vs_aic_mae_diff_ci_low", "vs_aic_mae_diff_ci_high"]]
          .round(3).to_string(index=False))
    print("\n=== Detection ROC AUC (earthquake vs noise trace, timing ignored)")
    print({k: round(v, 3) for k, v in det.items()})
    print(f"\nWrote phasenet_*.csv and phasenet.png to {results_dir}")


def plot(sweeps, best_picks, p_s, precise, path, subset_label):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    t = np.linspace(0, 0.5, 201)
    for label in sweeps:
        if label in REFERENCES:
            color, style = REFERENCES[label][2], "-"
        else:
            w = label.split("(")[-1].rstrip(")")
            color = WEIGHT_COLORS.get(w, "#937860")
            style = {"PhaseNet": "-", "RECOVAR → PhaseNet on window": "--",
                     "PhaseNet → RECOVAR filter": ":"}[label.split(" (")[0]]
        df = sweeps[label]
        pts = pareto([(r.recall, r.precision) for r in df.itertuples() if r.n_picks > 0])
        axes[0].plot([q[0] for q in pts], [q[1] for q in pts], color=color, ls=style, lw=2, label=label)
        a = np.abs(best_picks[label] - p_s)[precise]
        axes[1].plot(t, [np.mean(a <= ti) for ti in t], color=color, ls=style, lw=1.8, label=label)
    axes[0].set(xlabel="Recall (P pick within ±0.5 s)", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_title("Precision vs recall", fontsize=10)
    axes[1].set(xlabel="|pick − catalogue P| ≤ t (s)", ylabel=f"share of {subset_label}", ylim=(0, 1))
    axes[1].set_title(f"Timing at best F1 (n={precise.sum()})", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left" if ax is axes[0] else "lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="e.g. aic_coupling/data/ingv2023_150ev")
    parser.add_argument("--weights", nargs="+", default=["stead", "instance"])
    parser.add_argument("--results", default=None, help="default: aic_coupling/results/<dataset>")
    args = parser.parse_args()
    results = Path(args.results) if args.results else (Path(__file__).resolve().parent / "results"
                                                       / Path(args.dataset).name)
    run(args.dataset, results, args.weights)
