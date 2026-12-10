"""
Compares the event lists of several pickers on the continuous Balıkesir records (each run
through associate, flag_ghosts, inspect_events and crosscheck): which catalogue events each
finds, by magnitude, and which of each one's new events the others find too. Two located
events are the same when within MATCH_TIME_S and MATCH_DISTANCE_KM.

    python -m aic_coupling.compare_detections
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .scan_continuous import OUT as SCAN  # noqa: E402

RUNS = {"RECOVAR + AIC 8-block": "thr0.45", "RECOVAR trigger → AIC 8-block": "trigger",
        "PhaseNet (stead)": "phasenet_stead_p0.3", "PhaseNet (instance)": "phasenet_instance_p0.3"}
COLORS = {"RECOVAR + AIC 8-block": "#55a868", "RECOVAR trigger → AIC 8-block": "#1b7837",
          "PhaseNet (stead)": "#dd8452", "PhaseNet (instance)": "#8172b3"}
MATCH_TIME_S, MATCH_DISTANCE_KM = 3.0, 25.0


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def found_in(e, other):
    """The status of the matching event in `other`, or None."""
    ok = (np.abs(other.time.to_numpy() - e.time) <= MATCH_TIME_S) & \
         (km_between(e.latitude, e.longitude, other.latitude.to_numpy(), other.longitude.to_numpy())
          <= MATCH_DISTANCE_KM)
    if not ok.any():
        return None
    j = np.where(ok)[0][np.argmin(np.abs(other.time.to_numpy()[ok] - e.time))]
    return other.status.iloc[j]


def run():
    ev = {name: pd.read_csv(SCAN / f"events_{tag}_crosschecked.csv") for name, tag in RUNS.items()}
    det = {name: pd.read_csv(SCAN / f"catalogue_detected_{tag}.csv") for name, tag in RUNS.items()}
    cat = det[next(iter(RUNS))][["event_id", "magnitude", "n_our_stations_picked"]].copy()
    for name in RUNS:
        cat[name] = det[name].set_index("event_id").loc[cat.event_id, "detected"].to_numpy()
    visible = cat[cat.n_our_stations_picked >= 4]

    print(f"=== Catalogue events our 8 stations picked at >= 4 stations: {len(visible)}")
    names = list(RUNS)
    for name in names:
        print(f"  {name:24s} finds {visible[name].mean():.0%}")
    r, pi = names[0], "PhaseNet (instance)"
    combos = {"both": visible[r] & visible[pi], f"only {r}": visible[r] & ~visible[pi],
              f"only {pi}": ~visible[r] & visible[pi], "neither": ~visible[r] & ~visible[pi]}
    print("  " + ", ".join(f"{k}: {v.sum()}" for k, v in combos.items()))
    bins = pd.cut(visible.magnitude, [0, 1.5, 2.0, 2.5, 3.0, 9])
    print("\nShare found by magnitude:")
    print(visible.groupby(bins, observed=True)[names].mean().assign(n=visible.groupby(bins, observed=True).size())
          .round(2).to_string())

    print("\n=== New events (in neither ISC nor EMSC), and whether the other pickers find them")
    rows = []
    for name in names:
        new = ev[name][ev[name].status.str.startswith("new")]
        for _, e in new.iterrows():
            row = {"found by": name, "grade": e.status[-2], "origin_time": e.origin_time[:19],
                   "latitude": round(e.latitude, 2), "longitude": round(e.longitude, 2), "n_stations": e.n_stations,
                   "magnitude_est": round(e.magnitude_est, 2)}
            for other in names:
                if other != name:
                    row[other] = found_in(e, ev[other]) or "-"
            rows.append(row)
    new = pd.DataFrame(rows)
    new.to_csv(SCAN / "new_events_compared.csv", index=False)
    for name in names:
        n = new[new["found by"] == name]
        others = [o for o in names if o != name]
        print(f"\n{name}: {len(n)} new ({(n.grade == 'A').sum()} grade A)")
        for o in others:
            hit = n[o] != "-"
            print(f"  also located by {o}: {hit.sum()} (grade A: {(hit & (n.grade == 'A')).sum()} of {(n.grade == 'A').sum()})")
    print(f"\n{names[0]} grade-A new events and what the PhaseNet runs make of them:")
    print(new[(new["found by"] == names[0]) & (new.grade == "A")].drop(columns="found by").to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    centers = np.arange(len(bins.cat.categories))
    for k, name in enumerate(names):
        width = 0.8 / len(names)
        ax.bar(centers + (k - (len(names) - 1) / 2) * width, visible.groupby(bins, observed=False)[name].mean(), width=width,
               color=COLORS[name], label=name)
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(bins.cat.categories, bins.value_counts(sort=False))], fontsize=8)
    ax.set(ylabel="share of catalogue events located", xlabel="catalogue magnitude", ylim=(0, 1))
    ax.set_title("Catalogue events found, 12 h after the Sındırgı M6.1", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(SCAN / "catalogue_recall_by_magnitude.png", dpi=150)
    print(f"\nWrote new_events_compared.csv and catalogue_recall_by_magnitude.png to {SCAN}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
