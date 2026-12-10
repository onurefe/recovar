"""
Compares pipelines across onset pickers, from the results run_test wrote for each picker:
F1 at each pipeline's best thresholds with event-bootstrap intervals of its difference from
the classical baseline (STA/LTA trigger refined by AIC), and their precision-recall curves.

    python -m aic_coupling.summarize aic_coupling/results/ingv2023_150ev
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .run_test import TOLERANCE_S, bootstrap_f1, outcome, pareto  # noqa: E402

BASELINE = ("aic", "stalta_pick")
# (picker folder, pipeline, label, colour, line style) for the figure and the table.
COMPARED = [
    ("aic", "stalta_pick", "STA/LTA → AIC (baseline)", "#4c72b0", "-"),
    ("aic", "stalta_pick_recovar", "STA/LTA → AIC → RECOVAR filter", "#dd8452", "--"),
    ("aic_block8", "stalta_pick_recovar", "STA/LTA → AIC 8-block → RECOVAR filter", "#dd8452", "-"),
    ("aic", "recovar_window_pick", "RECOVAR → AIC on window", "#55a868", "--"),
    ("multiscale_loglik", "recovar_window_pick", "RECOVAR → multi-scale likelihood on window", "#8172b3", "-"),
    ("aic_block8", "recovar_window_pick", "RECOVAR → AIC 8-block on window", "#55a868", "-"),
]


def run(results_dir):
    runs = {}
    for picker in sorted({c[0] for c in COMPARED}):
        runs[picker] = pd.read_csv(results_dir / picker / "per_trace.csv")
    base = runs[BASELINE[0]]
    p = base["p_arrival_sample"].to_numpy() / 100.0     # seconds from the trace start
    for picker, d in runs.items():
        if not (d["trace_name"].to_numpy() == base["trace_name"].to_numpy()).all():
            raise ValueError(f"{picker}: traces are not in the same order as {BASELINE[0]}")

    picks = {f"{pk}/{pl}": runs[pk][f"pick_{pl}_s"].to_numpy() for pk, pl, *_ in COMPARED}
    reference = f"{BASELINE[0]}/{BASELINE[1]}"
    boot = bootstrap_f1(picks, p, base["event_id"].to_numpy(), sr=1.0, reference=reference)
    point = pd.DataFrame([{"pipeline": k, **outcome(v, p, 1.0)} for k, v in picks.items()])
    table = point.merge(boot, on="pipeline")
    table.to_csv(results_dir / "comparison_across_pickers.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    for picker, pipeline, label, color, style in COMPARED:
        sweep = pd.read_csv(results_dir / picker / f"sweep_{pipeline}.csv")
        pts = pareto([(r.recall, r.precision) for r in sweep.itertuples() if r.n_picks > 0])
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=color, ls=style, lw=2, label=label)
    ax.set_xlabel(f"Recall (P pick within ±{TOLERANCE_S} s)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Picking pipelines across onset pickers", fontsize=10)
    fig.tight_layout()
    fig.savefig(results_dir / "comparison_across_pickers.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    cols = ["pipeline", "precision", "recall", "f1", "n_noise_picks", "n_mistimed_picks", "f1_ci_low",
            "f1_ci_high", f"diff_vs_{reference}_ci_low", f"diff_vs_{reference}_ci_high"]
    print(table[cols].round(3).to_string(index=False))
    print(f"Wrote {results_dir / 'comparison_across_pickers.csv'} and .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="e.g. aic_coupling/results/ingv2023_150ev")
    run(Path(parser.parse_args().results_dir))
