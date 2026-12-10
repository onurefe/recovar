"""
Checks the events located by associate.py, especially those not in the catalogue.

  Magnitude: a local-magnitude-like estimate, M = log10 A + b log10 R + c_station, with A the
             peak vertical amplitude (counts, causal 1-20 Hz) in the 5 s after the P pick and R the
             hypocentral distance. b and the station terms are fitted on the located events that
             match the catalogue (the station terms absorb the instruments' different gains); an
             event's magnitude is the median over its stations.
  Context:   time to the nearest catalogued origin (events in another event's coda are easy to miss).
  Figures:   an overview (map, magnitude against time, magnitude distribution) and, for the new
             events, record sections of the vertical components with the picks and the P times
             predicted from the location.

    python -m aic_coupling.inspect_events --threshold 0.45 --sections 24
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from obspy import UTCDateTime

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .build_balikesir_dataset import START  # noqa: E402
from .pickers import Z, picker_filter  # noqa: E402
from .scan_continuous import OUT as SCAN, SR, continuous_array  # noqa: E402

VP = 6.0


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def run(threshold, hours, n_sections, tag=None):
    tag = tag or f"thr{threshold:g}"
    events = pd.read_csv(SCAN / f"events_{tag}.csv")
    assign = pd.read_csv(SCAN / f"assignments_{tag}.csv")
    assign_all = assign
    assign = assign[assign.phase == "P"]          # amplitudes after P picks
    stations = pd.read_csv(SCAN / "stations.csv").set_index("id")
    cat = pd.read_csv(SCAN / "catalogue.csv")

    # Filtered vertical components, one station at a time.
    z = {}
    for sta in stations.index:
        x = continuous_array(sta, hours)
        z[sta] = picker_filter(np.nan_to_num(x), SR)[:, Z].astype(np.float32)
        z[sta][np.isnan(x[:, Z])] = np.nan

    # Amplitudes at each event's picked stations.
    rows = []
    for _, a in assign.iterrows():
        e = events.loc[events.idx == a.event_idx].iloc[0]
        k = int(round((a.time - float(START)) * SR))
        seg = z[a.station][k:k + int(5 * SR)]
        if len(seg) == 0 or np.isnan(seg).all():
            continue
        s = stations.loc[a.station]
        epi = km_between(e.latitude, e.longitude, s.latitude, s.longitude)
        rows.append({"event_idx": a.event_idx, "station": a.station, "log_amp": np.log10(np.nanmax(np.abs(seg)) + 1e-9),
                     "log_r": np.log10(np.hypot(epi, e.depth)), "catalogue_magnitude": e.catalogue_magnitude})
    amp = pd.DataFrame(rows)

    # Fit M - log A = b log R + c_station on matched events.
    fit = amp.dropna(subset=["catalogue_magnitude"])
    sta_names = sorted(amp.station.unique())
    design = np.column_stack([fit.log_r] + [(fit.station == s).astype(float) for s in sta_names])
    coef, *_ = np.linalg.lstsq(design, fit.catalogue_magnitude - fit.log_amp, rcond=None)
    b, c = coef[0], dict(zip(sta_names, coef[1:]))
    amp["m_station"] = amp.log_amp + b * amp.log_r + amp.station.map(c)
    events["magnitude_est"] = events.idx.map(amp.groupby("event_idx").m_station.median())
    m = events.dropna(subset=["catalogue_magnitude", "magnitude_est"])
    resid = m.magnitude_est - m.catalogue_magnitude
    print(f"Magnitude estimate: b = {b:.2f}; on matched events, estimate - catalogue: "
          f"median {resid.median():+.2f}, spread (std) {resid.std():.2f}, n = {len(m)}")

    # Context: nearest catalogued origin.
    ct = cat.timestamp.to_numpy()
    # For a matched event, the nearest *other* catalogued origin (the closest one is itself).
    events["nearest_catalogue_s"] = [np.sort(np.abs(ct - t))[0 if new else 1]
                                     for t, new in zip(events.time, events.new)]
    events.to_csv(SCAN / f"events_{tag}_inspected.csv", index=False)

    new, old = events[events.new], events[~events.new]
    print(f"\nNew events: {len(new)}; magnitude estimate median {new.magnitude_est.median():.2f} "
          f"(catalogue events found: {old.catalogue_magnitude.median():.2f}; whole catalogue: {cat.magnitude.median():.2f})")
    print("New events by estimated magnitude:", pd.cut(new.magnitude_est, [-1, 1, 1.5, 2, 2.5, 3, 9]).value_counts()
          .sort_index().to_dict())
    print(f"New events within 30 s of a catalogued origin: {(new.nearest_catalogue_s <= 30).mean():.0%} "
          f"(catalogue events found, to another catalogued origin: {(old.nearest_catalogue_s <= 30).mean():.0%})")
    cols = ["origin_time", "latitude", "longitude", "depth", "n_stations", "magnitude_est", "nearest_catalogue_s"]
    print("\nNew events with the most stations:")
    print(new.sort_values(["n_stations", "magnitude_est"], ascending=False)[cols].head(15).round(2).to_string(index=False))

    overview(events, cat, stations, SCAN / f"overview_{tag}.png")
    sections(new.sort_values(["n_stations", "magnitude_est"], ascending=False).head(n_sections), assign_all,
             stations, z, SCAN / f"new_events_{tag}.png")
    print(f"\nWrote events_{tag}_inspected.csv, overview_{tag}.png and new_events_{tag}.png to {SCAN}")


def overview(events, cat, stations, path):
    new, old = events[events.new], events[~events.new]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    ax.scatter(cat.longitude, cat.latitude, s=8, c="#bbbbbb", label=f"catalogue ({len(cat)})")
    ax.scatter(old.longitude, old.latitude, s=10, c="#4c72b0", label=f"found, in catalogue ({len(old)})")
    ax.scatter(new.longitude, new.latitude, s=14, c="#c44e52", label=f"found, not in catalogue ({len(new)})")
    ax.scatter(stations.longitude, stations.latitude, marker="^", s=70, c="k", label="stations")
    for sta, s in stations.iterrows():
        ax.annotate(sta, (s.longitude, s.latitude), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="longitude", ylabel="latitude", title="Epicentres")
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    hours = lambda t: (t - float(START)) / 3600  # noqa: E731
    ax.scatter(hours(cat.timestamp), cat.magnitude, s=8, c="#bbbbbb", label="catalogue")
    ax.scatter(hours(new.time), new.magnitude_est, s=12, c="#c44e52", label="not in catalogue (estimated M)")
    ax.set(xlabel=f"hours after {START.strftime('%Y-%m-%d %H:%M')} UTC", ylabel="magnitude", title="Magnitude against time")
    ax.legend(fontsize=7)
    ax = axes[2]
    bins = np.arange(0, 6.01, 0.2)
    ax.hist(cat.magnitude.dropna(), bins=bins, color="#bbbbbb", label="catalogue")
    ax.hist(new.magnitude_est.dropna(), bins=bins, color="#c44e52", alpha=0.8, label="not in catalogue (estimated)")
    ax.set(xlabel="magnitude", ylabel="events", title="Magnitude distribution")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def sections(new, assign, stations, z, path):
    if not len(new):
        return
    ncol = 4
    nrow = int(np.ceil(len(new) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.2 * nrow), squeeze=False)
    for ax, (_, e) in zip(axes.flat, new.iterrows()):
        picked = assign[assign.event_idx == e.idx]
        dist = {sta: km_between(e.latitude, e.longitude, s.latitude, s.longitude) for sta, s in stations.iterrows()}
        order = sorted(dist, key=dist.get)
        k0 = int(round((e.time - float(START)) * SR))
        t = np.arange(int(-5 * SR), int(30 * SR)) / SR
        for row, sta in enumerate(order):
            seg = z[sta][k0 - int(5 * SR):k0 + int(30 * SR)]
            if len(seg) != len(t) or np.isnan(seg).all():
                continue
            seg = seg / (np.nanmax(np.abs(seg)) + 1e-12)
            ax.plot(t, row + 0.45 * seg, lw=0.5, c="k")
            tp = np.hypot(dist[sta], e.depth) / VP
            ax.plot([tp, tp], [row - 0.45, row + 0.45], c="#55a868", lw=1)
            for _, a in picked[picked.station == sta].iterrows():
                tpk = a.time - e.time
                ax.plot([tpk, tpk], [row - 0.45, row + 0.45], c="#c44e52" if a.phase == "P" else "#4c72b0", lw=1.2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{s} {dist[s]:.0f} km" for s in order], fontsize=6)
        ax.set_title(f"{pd.to_datetime(e.time, unit='s'):%H:%M:%S}  M≈{e.magnitude_est:.1f}  "
                     f"{e.n_stations} st.", fontsize=8)
        ax.set_xlabel("s after origin (red: P pick, blue: S pick, green: predicted P)", fontsize=6)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(new):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument("--sections", type=int, default=24, help="new events to draw")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    run(args.threshold, args.hours, args.sections, args.tag)
