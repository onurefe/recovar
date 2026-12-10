"""
Where do classical pickers do well? Onset accuracy of each picker, alone on the same fixed
windows as timing.py (P at a random 2-5 s of a 7 s window, so detection plays no part), broken
down by signal-to-noise ratio, the analyst's pick uncertainty (how clear the onset looked to
them), epicentral distance and magnitude.

SNR is 10 log10 of the mean energy in [P, P + 2 s] over that in [P - 5.5 s, P - 0.5 s], on the
vertical component filtered as the pickers see it (causal 1-20 Hz).

    python -m aic_coupling.stratify aic_coupling/data/ingv2023_150ev
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .pickers import Z, aic_pick, multiscale_pick, picker_filter  # noqa: E402
from .run_test import load  # noqa: E402
from .timing import WINDOWS  # noqa: E402

WINDOW = "7s"
PICKERS = ["AIC", "AIC 8-block", "PhaseNet (stead)", "PhaseNet (instance)"]
COLORS = {"AIC": "#4c72b0", "AIC 8-block": "#55a868", "PhaseNet (stead)": "#dd8452",
          "PhaseNet (instance)": "#8172b3"}


def snr_db(z, p, sr):
    p = int(round(p))
    signal = z[p:p + int(2 * sr)]
    noise = z[p - int(5.5 * sr):p - int(0.5 * sr)]
    return 10 * np.log10(np.mean(signal ** 2) / np.mean(noise ** 2))


def bootstrap_diff(ok_a, ok_b, events, n_boot=2000, seed=0):
    """95% event-bootstrap interval of mean(ok_b) - mean(ok_a)."""
    codes = pd.factorize(events)[0]
    members = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        d.append(ok_b[idx].mean() - ok_a[idx].mean())
    return np.percentile(d, [2.5, 97.5])


FACTORS = ["snr_bin", "onset", "distance", "magnitude"]


def factors_of(m):
    """The strata a dataset supports: onset clarity needs the analyst's pick uncertainties."""
    return [f for f in FACTORS if not (f == "onset" and m["p_uncertainty_s"].isna().all())]


def strata(x, meta, sr, pad):
    """
    The earthquake traces (indexes into meta), their metadata with the strata as ordered
    categories (snr_bin, onset, distance, magnitude), their filtered vertical components and
    their P picks on the padded grid.
    """
    eq = np.where((meta["label"] == "eq").to_numpy())[0]
    m = meta.iloc[eq].reset_index(drop=True)
    p = m["p_arrival_sample"].to_numpy() + pad
    z = [picker_filter(x[i], sr)[:, Z:Z + 1] for i in eq]
    m["snr_db"] = [snr_db(z[j][:, 0], p[j], sr) for j in range(len(eq))]
    m["snr_bin"] = pd.qcut(m["snr_db"], 4, labels=["lowest SNR quarter", "2nd", "3rd", "highest SNR quarter"])
    onset_levels = ["clear (±0.1 s)", "±0.3 s", "unclear (≥ ±0.6 s)"]
    m["onset"] = pd.Categorical(np.where(m["p_uncertainty_s"] <= 0.1, onset_levels[0],
                                         np.where(m["p_uncertainty_s"] <= 0.3, onset_levels[1], onset_levels[2])),
                                categories=onset_levels, ordered=True)
    m["distance"] = pd.cut(m["distance_deg"] * 111.19, [0, 30, 70, 120, 200],
                           labels=["< 30 km", "30-70 km", "70-120 km", "> 120 km"])
    m["magnitude"] = pd.cut(m["magnitude"], [0, 2.1, 2.5, 10], labels=["M ≤ 2.1", "2.1-2.5", "> 2.5"])
    return eq, m, z, p


def run(prefix, results_dir):
    x, meta, sr, pad, n = load(prefix)
    eq, m, z, p = strata(x, meta, sr, pad)

    length, jitter = WINDOWS[WINDOW]
    i0 = np.round(p - np.random.default_rng(0).uniform(*jitter, len(eq)) * sr).astype(int)
    i1 = i0 + int(length * sr)
    picks = {"AIC": [aic_pick(z[j][:, 0], i0[j], i1[j]) for j in range(len(eq))],
             "AIC 8-block": [multiscale_pick(z[j], i0[j], i1[j], sr, scales=(8,), all_offsets=True)
                             for j in range(len(eq))]}
    for w in ("stead", "instance"):
        prob = np.load(results_dir / f"phasenet_{w}.npz")["p"][eq]
        picks[f"PhaseNet ({w})"] = [i0[j] + prob[j, i0[j]:i1[j]].argmax() for j in range(len(eq))]
    res = {k: (np.array(v, dtype=float) - p) / sr for k, v in picks.items()}

    for k, r in res.items():
        m[f"residual_{k}"] = r

    rows = []
    for factor in factors_of(m):
        for level, g in m.groupby(factor, observed=True, sort=True):
            idx = g.index.to_numpy()
            row = {"factor": factor, "level": level, "n": len(g),
                   "snr_db_median": g["snr_db"].median()}
            ok = {}
            for k in PICKERS:
                r = res[k][idx]
                ok[k] = (np.abs(r) <= 0.1).astype(float)
                inl = r[np.abs(r) <= 0.5]
                row[f"{k}: within 0.1 s"] = ok[k].mean()
                row[f"{k}: within 0.5 s"] = np.mean(np.abs(r) <= 0.5)
                row[f"{k}: MAE of correct (s)"] = np.abs(inl).mean() if len(inl) else np.nan
                row[f"{k}: bias of correct (s)"] = inl.mean() if len(inl) else np.nan
            ev = g["event_id"].to_numpy()
            for other in ("PhaseNet (stead)", "PhaseNet (instance)"):
                lo, hi = bootstrap_diff(ok[other], ok["AIC 8-block"], ev)
                row[f"8-block − {other}, within 0.1 s: CI low"] = lo
                row[f"8-block − {other}, within 0.1 s: CI high"] = hi
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "stratified_pickers.csv", index=False)
    m.to_csv(results_dir / "stratified_pickers_per_trace.csv", index=False)
    plot(table, results_dir / "stratified_pickers.png", factors_of(m))

    pd.set_option("display.width", 250)
    for metric in ("within 0.1 s", "within 0.5 s", "MAE of correct (s)", "bias of correct (s)"):
        print(f"\n=== {metric} ({WINDOW} windows, picker alone)")
        cols = ["factor", "level", "n"] + [f"{k}: {metric}" for k in PICKERS]
        t = table[cols].copy()
        t.columns = ["factor", "level", "n"] + PICKERS
        print(t.round(3).to_string(index=False))
    print("\n=== 8-block AIC minus PhaseNet, share within 0.1 s: 95% event-bootstrap intervals")
    cols = [c for c in table.columns if "CI" in c]
    t = table[["factor", "level", "n"] + cols].copy()
    t.columns = ["factor", "level", "n", "vs stead low", "vs stead high", "vs instance low", "vs instance high"]
    print(t.round(3).to_string(index=False))
    print(f"\nSNR (dB) quartile edges: {np.percentile(m['snr_db'], [0, 25, 50, 75, 100]).round(1)}")
    print(f"Wrote stratified_pickers.csv and .png to {results_dir}")


def plot(table, path, factors):
    titles = {"snr_bin": "SNR quarter", "onset": "Analyst's onset uncertainty", "distance": "Epicentral distance",
              "magnitude": "Magnitude"}
    fig, axes = plt.subplots(2, len(factors), figsize=(4.3 * len(factors), 7), sharey="row", squeeze=False)
    for col, factor in enumerate(factors):
        t = table[table.factor == factor]
        xs = np.arange(len(t))
        for row, metric in enumerate(("within 0.1 s", "within 0.5 s")):
            ax = axes[row, col]
            for k in PICKERS:
                ax.plot(xs, t[f"{k}: {metric}"], marker="o", color=COLORS[k], label=k, lw=1.8)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{lvl}\n(n={n})" for lvl, n in zip(t["level"], t["n"])], fontsize=7)
            ax.grid(alpha=0.3)
            ax.set_ylim(0, 1)
            if row == 0:
                ax.set_title(titles[factor], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"share picked {metric} of analyst P")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="e.g. aic_coupling/data/ingv2023_150ev")
    parser.add_argument("--results", default=None, help="default: aic_coupling/results/<dataset>")
    args = parser.parse_args()
    results = Path(args.results) if args.results else (Path(__file__).resolve().parent / "results"
                                                       / Path(args.dataset).name)
    run(args.dataset, results)
