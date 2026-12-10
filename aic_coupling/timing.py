"""
Timing accuracy of the onset pickers and of the picking pipelines, against the analyst P picks.

A. Pickers on the same windows as compare_pickers (P at a random place in each window):
   AIC and the 8-sample-block likelihood, the latter also evaluated on every alignment of
   its block grid ("offsets") or refined by AIC within one block ("refine"), each on causally
   and zero-phase filtered data.
B. Pipelines, from the picks run_test saved at each pipeline's best F1.

Timing is measured on correct picks (|pick - P| <= 0.5 s): bias (mean), median, spread
(std), mean absolute error and RMSE; and the share of all earthquake traces picked within
0.02-0.5 s. Paired comparisons use the traces both pickers got right, with event-bootstrap
95% intervals. Precise picks are analyst picks rated +-0.1 s; the others cannot resolve timing
much below their +-0.3 s or larger uncertainty.

    python -m aic_coupling.timing aic_coupling/data/ingv2023_150ev
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .pickers import Z, aic_pick, aic_refine, multiscale_pick, picker_filter  # noqa: E402
from .run_test import load  # noqa: E402
from .summarize import COMPARED, BASELINE  # noqa: E402

TOLERANCE_S = 0.5
WINDOWS = {"7s": (7.0, (2.0, 5.0)), "30s": (30.0, (5.0, 25.0))}   # as in compare_pickers


def pickers(sr):
    """name -> (zerophase filter?, picker taking (z (n, 1), i0, i1))."""
    def block8(z, i0, i1, **kw):
        return multiscale_pick(z, i0, i1, sr, scales=(8,), **kw)

    def refine(z, i0, i1):
        coarse = block8(z, i0, i1)
        return None if coarse is None else aic_refine(z[:, 0], i0, i1, coarse, half_width=8)

    out = {}
    for zp, suffix in ((False, ""), (True, "_zerophase")):
        out["aic" + suffix] = (zp, lambda z, i0, i1: aic_pick(z[:, 0], i0, i1))
        out["block8" + suffix] = (zp, block8)
        out["block8_offsets" + suffix] = (zp, lambda z, i0, i1: block8(z, i0, i1, all_offsets=True))
    out["block8_refine"] = (False, refine)
    return out


def timing_stats(r, n_total=None):
    """r: residuals (s) of the picks made, NaN for none. Shares are of n_total traces."""
    n_total = len(r) if n_total is None else n_total
    a = np.abs(r)
    inl = r[a <= TOLERANCE_S]
    out = {"n_traces": n_total, "n_correct": len(inl)}
    for t in (0.02, 0.05, 0.1, 0.2, 0.5):
        out[f"within_{t:g}s"] = float(np.sum(a <= t) / n_total)
    out.update({"bias_s": inl.mean(), "median_s": np.median(inl), "std_s": inl.std(),
                "mae_s": np.abs(inl).mean(), "rmse_s": np.sqrt(np.mean(inl ** 2))})
    return out


def paired(r_a, r_b, events, n_boot=2000, seed=0):
    """
    On traces both got right: mean |r| of a and b, and the 95% event-bootstrap interval of
    mean|r_b| - mean|r_a| (negative: b is more accurate).
    """
    both = (np.abs(r_a) <= TOLERANCE_S) & (np.abs(r_b) <= TOLERANCE_S)
    a, b, ev = np.abs(r_a[both]), np.abs(r_b[both]), events[both]
    codes = pd.factorize(ev)[0]
    members = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        diffs.append(b[idx].mean() - a[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"n_both": int(both.sum()), "mae_a_s": a.mean(), "mae_b_s": b.mean(),
            "mae_diff_s": b.mean() - a.mean(), "mae_diff_ci_low": lo, "mae_diff_ci_high": hi}


def run(prefix, results_dir):
    x, meta, sr, pad, n = load(prefix)
    eq = np.where((meta["label"] == "eq").to_numpy())[0]
    p = meta["p_arrival_sample"].to_numpy()[eq] + pad
    precise = meta["p_uncertainty_s"].to_numpy()[eq] <= 0.1
    events = meta["event_id"].to_numpy()[eq]
    z = {zp: [picker_filter(x[i], sr, zerophase=zp)[:, Z:Z + 1] for i in eq] for zp in (False, True)}
    # Datasets without pick uncertainties (e.g. ISC picks) have no "precise" subset.
    subsets_a = [("all", np.ones(len(eq), bool))] + ([("precise", precise)] if precise.any() else [])

    # A. Pickers on fixed windows.
    rows, pair_rows, residuals_a = [], [], {}
    for wname, (length, jitter) in WINDOWS.items():
        i0 = np.round(p - np.random.default_rng(0).uniform(*jitter, len(eq)) * sr).astype(int)
        i1 = i0 + int(length * sr)
        res = {}
        for name, (zp, pick) in pickers(sr).items():
            pk = np.array([pick(z[zp][j], i0[j], i1[j]) for j in range(len(eq))], dtype=float)
            res[name] = (pk - p) / sr
            for subset, mask in subsets_a:
                rows.append({"window": wname, "picker": name, "picks": subset,
                             **timing_stats(res[name][mask])})
        for name in res:
            if name != "aic":
                for subset, mask in subsets_a:
                    pair_rows.append({"window": wname, "a": "aic", "b": name, "picks": subset,
                                      **paired(res["aic"][mask], res[name][mask], events[mask])})
        residuals_a[wname] = res
    pickers_table, pickers_pairs = pd.DataFrame(rows), pd.DataFrame(pair_rows)

    # B. Pipelines, from run_test's saved picks.
    runs = {pk: pd.read_csv(results_dir / pk / "per_trace.csv") for pk in sorted({c[0] for c in COMPARED})}
    base = runs[BASELINE[0]]
    is_eq = (base["label"] == "eq").to_numpy()
    p_s = base["p_arrival_sample"].to_numpy()[is_eq] / sr
    precise_b = base["p_uncertainty_s"].to_numpy()[is_eq] <= 0.1
    subsets_b = [("all", np.ones(int(is_eq.sum()), bool))] + ([("precise", precise_b)] if precise_b.any() else [])
    events_b = base["event_id"].to_numpy()[is_eq]
    rows, pair_rows, residuals_b = [], [], {}
    for picker, pipeline, label, *_ in COMPARED:
        r = runs[picker][f"pick_{pipeline}_s"].to_numpy()[is_eq] - p_s
        residuals_b[label] = r
        for subset, mask in subsets_b:
            rows.append({"pipeline": f"{picker}/{pipeline}", "picks": subset, **timing_stats(r[mask])})
    base_r = residuals_b[COMPARED[0][2]]
    for (picker, pipeline, label, *_) in COMPARED[1:]:
        for subset, mask in subsets_b:
            pair_rows.append({"a": "aic/stalta_pick", "b": f"{picker}/{pipeline}", "picks": subset,
                              **paired(base_r[mask], residuals_b[label][mask], events_b[mask])})
    pipelines_table, pipelines_pairs = pd.DataFrame(rows), pd.DataFrame(pair_rows)

    for name, table in (("timing_pickers", pickers_table), ("timing_pickers_paired", pickers_pairs),
                        ("timing_pipelines", pipelines_table), ("timing_pipelines_paired", pipelines_pairs)):
        table.to_csv(results_dir / f"{name}.csv", index=False)
    plot(residuals_a, residuals_b, subsets_a[-1][1], subsets_b[-1][1], results_dir / "timing.png",
         "±0.1 s analyst picks" if precise.any() else "all earthquake traces")

    pd.set_option("display.width", 230)
    cols = ["n_correct", "within_0.02s", "within_0.05s", "within_0.1s", "within_0.2s", "within_0.5s",
            "bias_s", "median_s", "std_s", "mae_s", "rmse_s"]
    for subset, _ in subsets_a:
        print(f"\n=== A. Pickers, same windows ({subset} earthquake traces)")
        t = pickers_table[pickers_table.picks == subset]
        print(t[["window", "picker"] + cols].round(3).to_string(index=False))
    print("\n=== A. Paired vs AIC on traces both got right: mean |residual| (s), b - a with 95% interval")
    print(pickers_pairs[["window", "b", "picks", "n_both", "mae_a_s", "mae_b_s", "mae_diff_ci_low",
                         "mae_diff_ci_high"]].round(4).to_string(index=False))
    for subset, _ in subsets_b:
        print(f"\n=== B. Pipelines at best F1 ({subset} earthquake traces; shares include traces with no pick)")
        t = pipelines_table[pipelines_table.picks == subset]
        print(t[["pipeline"] + cols].round(3).to_string(index=False))
    print("\n=== B. Paired vs STA/LTA -> AIC on traces both got right")
    print(pipelines_pairs[["b", "picks", "n_both", "mae_a_s", "mae_b_s", "mae_diff_ci_low",
                           "mae_diff_ci_high"]].round(4).to_string(index=False))
    print(f"\nWrote timing_*.csv and timing.png to {results_dir}")


def plot(residuals_a, residuals_b, precise, precise_b, path, subset_label):
    t = np.linspace(0, 0.5, 201)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    styles = {"aic": ("AIC", "#4c72b0", "-"), "aic_zerophase": ("AIC, zero-phase", "#4c72b0", ":"),
              "block8": ("8-block", "#55a868", "--"), "block8_offsets": ("8-block, all offsets", "#55a868", "-"),
              "block8_offsets_zerophase": ("8-block, all offsets, zero-phase", "#55a868", ":"),
              "block8_refine": ("8-block + AIC refine", "#c44e52", "-")}
    for ax, wname in zip(axes[:2], ("7s", "30s")):
        for name, (label, color, style) in styles.items():
            a = np.abs(residuals_a[wname][name][precise])
            ax.plot(t, [np.mean(a <= ti) for ti in t], color=color, ls=style, lw=1.8, label=label)
        ax.set_title(f"Pickers, {wname} windows, {subset_label} (n={precise.sum()})", fontsize=10)
    for label, r in residuals_b.items():
        a = np.abs(r[precise_b])
        color, style = next((c[3], c[4]) for c in COMPARED if c[2] == label)
        axes[2].plot(t, [np.mean(a <= ti) for ti in t], color=color, ls=style, lw=1.8, label=label)
    axes[2].set_title(f"Pipelines at best F1, {subset_label} (n={precise_b.sum()})", fontsize=10)
    for ax in axes:
        ax.set_xlabel("|pick − analyst P| ≤ t (s)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("share of earthquake traces")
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
