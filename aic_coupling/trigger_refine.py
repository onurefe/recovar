"""
Trigger-then-refine picking on the continuous Balıkesir records: RECOVAR's score triggers,
AIC refines in a short window holding one change.

  Trigger:  in RECOVAR's coarse scores (scan_continuous, every 5 s), a window that crosses
            THRESHOLD, or jumps by RISE while above it. Windows are then re-scored every 1 s
            back to the previous coarse window, and the first one at or above THRESHOLD is the
            trigger window.
  Refine:   RECOVAR was trained with the P pick at least 6 s from the window edges, so when a
            window first scores high its onset lies near 24 s (on GORD the catalogued P sits a
            median 24.8 s into it). Two-sided AIC on 8-sample blocks, every grid offset, runs
            in [REFINE_FROM_S, REFINE_TO_S] of the trigger window. No filtering of the pick.

Picks of several triggers within MERGE_S are merged. Writes picks_trigger.csv for associate.py:

    python -m aic_coupling.trigger_refine
    /opt/miniconda3/envs/seisbench/bin/python -m aic_coupling.associate --picks picks_trigger.csv \\
        --threshold 0.45 --min-ratio 0 --tag trigger
"""
import argparse

import numpy as np
import pandas as pd

from .build_balikesir_dataset import START, STATIONS
from .pickers import MODEL_WINDOW, Z, Recovar, multiscale_pick, picker_filter, recovar_preprocess
from .scan_continuous import OUT, SR, continuous_array, onset_ratio

THRESHOLD = 0.45
RISE = 0.2
FINE_STEP_S = 1.0
REFINE_FROM_S, REFINE_TO_S = 21.0, 30.0
MERGE_S = 0.5
CONTEXT = 1500           # samples of context on each side for RECOVAR's bandpass


def triggers(scores):
    ok = ~np.isnan(scores)
    prev, cur = scores[:-1], scores[1:]
    hit = ok[1:] & ok[:-1] & (cur >= THRESHOLD) & ((prev < THRESHOLD) | (cur - prev >= RISE))
    return np.where(hit)[0] + 1


def refine_station(sta, hours, recovar):
    c = np.load(OUT / f"scores_{sta}.npz")
    starts, scores = c["starts"], c["scores"]
    x = continuous_array(sta, hours)
    gap = np.isnan(x).any(axis=1)
    xf = np.nan_to_num(x)
    cg = np.concatenate([[0], np.cumsum(gap)])
    trig = triggers(scores)

    cache = OUT / f"fine_scores_{sta}.npz"
    step = int(FINE_STEP_S * SR)
    n_fine = int(round((starts[1] - starts[0]) / step))
    fine = np.stack([starts[trig - 1] + k * step for k in range(1, n_fine + 1)], axis=1)   # (triggers, steps)
    if cache.exists() and np.array_equal(np.load(cache)["fine"], fine):
        fine_scores = np.load(cache)["scores"]
    else:
        flat = fine.ravel()
        usable = (cg[np.minimum(flat + MODEL_WINDOW, len(xf))] - cg[flat]) == 0
        fs = np.full(len(flat), np.nan, dtype=np.float32)
        idx = np.where(usable)[0]
        for b in range(0, len(idx), 256):
            sel = idx[b:b + 256]
            w = np.concatenate([recovar_preprocess(xf[max(s - CONTEXT, 0):s + MODEL_WINDOW + CONTEXT],
                                                   [min(CONTEXT, s)], SR) for s in flat[sel]])
            fs[sel] = recovar(w)[0]
        fine_scores = fs.reshape(fine.shape)
        np.savez(cache, fine=fine, scores=fine_scores)

    z = picker_filter(xf, SR)[:, Z:Z + 1]
    picks = []
    for t, i in enumerate(trig):
        above = np.where(fine_scores[t] >= THRESHOLD)[0]
        s0 = fine[t, above[0]] if len(above) else starts[i]
        sc = float(fine_scores[t, above[0]]) if len(above) else float(scores[i])
        a, b = s0 + int(REFINE_FROM_S * SR), min(s0 + int(REFINE_TO_S * SR), len(z))
        if cg[b] - cg[a] > 0:
            continue
        pk = multiscale_pick(z, a, b, SR, scales=(8,), all_offsets=True)
        if pk is not None:
            picks.append((pk, sc))
    picks.sort()
    merged = []
    for pk, sc in picks:
        if merged and pk - merged[-1][0] <= MERGE_S * SR:
            merged[-1][1] = max(merged[-1][1], sc)
        else:
            merged.append([pk, sc])
    print(f"  {sta}: {len(trig)} triggers, {len(merged)} picks", flush=True)
    return pd.DataFrame([{"station": sta, "time": str(START + pk / SR), "timestamp": float(START) + pk / SR,
                          "score": sc, "onset_ratio": onset_ratio(z[:, 0], pk)} for pk, sc in merged])


def run(hours):
    recovar = Recovar()
    picks = pd.concat([refine_station(sta, hours, recovar) for sta in STATIONS], ignore_index=True)
    picks.to_csv(OUT / "picks_trigger.csv", index=False)
    print(f"Wrote {len(picks)} picks to {OUT / 'picks_trigger.csv'}; onset ratio < 1 (falling energy): "
          f"{(picks.onset_ratio < 1).mean():.0%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=int, default=12)
    run(parser.parse_args().hours)
