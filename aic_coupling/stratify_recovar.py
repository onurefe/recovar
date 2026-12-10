"""
Where does RECOVAR help? Detection and full pipelines, broken down by the same strata as
stratify.py (SNR quarter, the analyst's onset uncertainty when the picks have one, distance,
magnitude).

  Detection: whether a detector flags an earthquake trace, timing ignored. Each detector's
             threshold is set on the noise traces so it flags the same share of them (FPR);
             noise traces have no SNR or distance, so a common false-alarm rate is what makes
             the strata comparable. Detectors: the trace's highest STA/LTA, RECOVAR's best
             sliding window score, PhaseNet's highest P probability.
  Pipelines: whether an earthquake trace gets a correct pick (within 0.5 s; and within 0.1 s)
             from each pipeline at its best F1 thresholds.

Intervals are 95% event-bootstrap intervals of the difference from RECOVAR (detection
thresholds are set again in every resample).

    python -m aic_coupling.stratify_recovar aic_coupling/data/ingv2023_150ev
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .run_test import load  # noqa: E402
from .stratify import factors_of, strata  # noqa: E402

FPRS = (0.05, 0.02)
N_BOOT = 1000
COLORS = {"STA/LTA": "#4c72b0", "RECOVAR": "#55a868", "PhaseNet (stead)": "#dd8452", "PhaseNet (instance)": "#8172b3",
          "STA/LTA → AIC": "#4c72b0", "RECOVAR → AIC 8-block": "#55a868"}
TITLES = {"snr_bin": "SNR quarter", "onset": "Analyst's onset uncertainty", "distance": "Epicentral distance",
          "magnitude": "Magnitude"}


def run(prefix, results_dir, weights_list):
    x, meta, sr, pad, n = load(prefix)
    eq, m, _, _ = strata(x, meta, sr, pad)
    del x
    factors = factors_of(m)
    is_eq = (meta["label"] == "eq").to_numpy()
    p_s = meta["p_arrival_sample"].to_numpy() / sr
    aic = pd.read_csv(results_dir / "aic" / "per_trace.csv")
    block8 = pd.read_csv(results_dir / "aic_block8" / "per_trace.csv")
    assert (aic["trace_name"] == meta["trace_name"]).all() and (block8["trace_name"] == meta["trace_name"]).all()

    scores = {"STA/LTA": aic["stalta_max"].to_numpy(), "RECOVAR": aic["recovar_best_window_score"].to_numpy()}
    picks = {"STA/LTA → AIC": aic["pick_stalta_pick_s"].to_numpy(),
             "RECOVAR → AIC 8-block": block8["pick_recovar_window_pick_s"].to_numpy()}
    best = pd.read_csv(results_dir / "phasenet_pipelines.csv").set_index("pipeline")
    for w in weights_list:
        prob = np.load(results_dir / f"phasenet_{w}.npz")["p"][:, pad:pad + n]
        scores[f"PhaseNet ({w})"] = prob.max(axis=1)
        thr = best.loc[f"PhaseNet ({w})", "phasenet_threshold"]
        picks[f"PhaseNet ({w})"] = np.where(prob.max(axis=1) >= thr, prob.argmax(axis=1) / sr, np.nan)

    eq_row = np.full(len(meta), -1)
    eq_row[eq] = np.arange(len(eq))
    levels = {f: m[f].cat.codes.to_numpy() for f in factors}
    names = {f: list(m[f].cat.categories) for f in factors}

    def by_level(values, rows, f):
        lv = levels[f][rows]
        ok = lv >= 0
        num = np.bincount(lv[ok], weights=values[ok].astype(float), minlength=len(names[f]))
        den = np.bincount(lv[ok], minlength=len(names[f]))
        return num / np.maximum(den, 1)

    def detection(idx, fpr):
        noise, eqi = idx[~is_eq[idx]], idx[is_eq[idx]]
        out = {}
        for det, sc in scores.items():
            hit = sc[eqi] > np.quantile(sc[noise], 1 - fpr)
            for f in factors:
                out[(det, f)] = by_level(hit, eq_row[eqi], f)
        return out

    def pipelines(idx, tol):
        eqi = idx[is_eq[idx]]
        out = {}
        for name, pk in picks.items():
            ok = np.abs(pk[eqi] - p_s[eqi]) <= tol      # NaN (no pick) is not ok
            for f in factors:
                out[(name, f)] = by_level(ok, eq_row[eqi], f)
        return out

    codes = pd.factorize(meta["event_id"])[0]
    members = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    rng = np.random.default_rng(0)
    samples = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
               for _ in range(N_BOOT)]
    everything = np.arange(len(meta))

    def table(stat, arg, reference):
        point = stat(everything, arg)
        boots = [stat(s, arg) for s in samples]
        methods = sorted({k[0] for k in point}, key=list(COLORS).index)
        rows = []
        for f in factors:
            counts = m[f].value_counts().reindex(names[f])
            for j, level in enumerate(names[f]):
                row = {"factor": f, "level": level, "n": int(counts.iloc[j])}
                for meth in methods:
                    row[meth] = point[(meth, f)][j]
                for meth in methods:
                    if meth == reference:
                        continue
                    d = [b[(reference, f)][j] - b[(meth, f)][j] for b in boots]
                    row[f"{reference} − {meth}"] = "[{:+.2f}, {:+.2f}]".format(*np.percentile(d, [2.5, 97.5]))
                rows.append(row)
        return pd.DataFrame(rows), methods

    out = {}
    for fpr in FPRS:
        out[f"detection at {fpr:.0%} false alarms"] = table(detection, fpr, "RECOVAR")
    for tol in (0.5, 0.1):
        out[f"correct pick within {tol} s"] = table(pipelines, tol, "RECOVAR → AIC 8-block")

    pd.set_option("display.width", 250)
    for title, (t, _) in out.items():
        slug = title.replace(" ", "_").replace("%", "pct").replace(".", "")
        t.to_csv(results_dir / f"stratified_recovar_{slug}.csv", index=False)
        print(f"\n=== {title} (share of earthquake traces; intervals: event bootstrap of the difference)")
        print(t.round(3).to_string(index=False))
    plot({k: v for k, v in out.items() if "2%" not in k}, factors, results_dir / "stratified_recovar.png")
    print(f"\nWrote stratified_recovar_*.csv and stratified_recovar.png to {results_dir}")


def plot(out, factors, path):
    fig, axes = plt.subplots(len(out), len(factors), figsize=(4.3 * len(factors), 3.4 * len(out)),
                             sharey="row", squeeze=False)
    for r, (title, (t, methods)) in enumerate(out.items()):
        for c, f in enumerate(factors):
            ax = axes[r, c]
            tf = t[t.factor == f]
            xs = np.arange(len(tf))
            for meth in methods:
                ax.plot(xs, tf[meth], marker="o", lw=1.8, color=COLORS[meth], label=meth)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{lv}\n(n={k})" for lv, k in zip(tf["level"], tf["n"])], fontsize=7)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(TITLES[f], fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=9)
                ax.legend(fontsize=7, loc="lower right")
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
