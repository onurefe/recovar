"""
Scans the continuous Balıkesir records with RECOVAR and picks P onsets with AIC on 8-sample
blocks, for association.

At each station, RECOVAR scores 30 s windows every STRIDE_S seconds (preprocessed as in
training). In every window scoring at least MIN_SCORE, AIC on 8-sample blocks picks the onset
on the causally filtered vertical component. AIC finds any change of variance, including a
coda dying away, so each pick also records its onset ratio: RMS amplitude in the second after
it over that in the two seconds before (rising ones are kept in association). Picks of overlapping
windows within MERGE_S of
each other are merged, keeping the highest window score. The detection threshold is applied
later, in association, so it can be changed without scanning again.

Also writes the stations' coordinates and the ISC catalogue of the interval.

    python -m experiment_scripts.balikesir.scan_continuous --hours 12
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read_events
from obspy.clients.fdsn import Client

from data_preparation.balikesir.build_balikesir_dataset import CACHE, START, STATIONS, station_stream
from recovar_picker.classical import Z, local_onset_pick, multiscale_pick, picker_filter

SR = 100.0
STRIDE_S = 5.0
MIN_SCORE = 0.2
MERGE_S = 0.5
BLOCK_S = 600.0
OUT = Path(__file__).resolve().parents[2] / "results" / "balikesir_scan"
MODEL_WINDOW = 3000        # samples the detector sees
WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "representation_cross_covariances.h5"


def recovar_preprocess(x, starts, sr, fmin=1.0, fmax=20.0, window=MODEL_WINDOW):
    """
    Model windows of `window` samples starting at `starts`, preprocessed as in training: the
    whole trace is bandpassed by zeroing its Fourier coefficients outside [fmin, fmax], then
    each window is cropped, demeaned and normalized per channel. Returns (len(starts), window, 3).
    """
    freqs = np.fft.fftfreq(len(x), 1.0 / sr)
    xw = np.fft.fft(x - x.mean(axis=0), axis=0)
    xw[(np.abs(freqs) < fmin) | (np.abs(freqs) > fmax), :] = 0
    xf = np.real(np.fft.ifft(xw, axis=0))
    w = np.stack([xf[s:s + window] for s in starts]).astype(np.float32)
    w = w - w.mean(axis=1, keepdims=True)
    return w / (1e-37 + np.sqrt(np.sum(np.square(w), axis=1, keepdims=True)))


class Recovar:
    """The pretrained detector: window scores and coarse onsets."""

    def __init__(self, weights=WEIGHTS, batch_size=256):
        from recovar_detector import RecovarDetector
        self.model = RecovarDetector()
        self.model.load_weights(str(weights))
        self.batch_size = batch_size

    def __call__(self, windows):
        """
        Earthquake scores (n,) of preprocessed windows, and coarse onsets (n,): the latent
        changepoint of each window, in samples from its start.
        """
        from recovar_detector import agreement_score
        scores, onsets = [], []
        for i in range(0, len(windows), self.batch_size):
            reps = self.model.aligned_representations(windows[i:i + self.batch_size])
            scores.append(agreement_score(reps))
            onsets.append(latent_changepoint(reps.numpy()))
        return np.concatenate(scores), np.concatenate(onsets)


def latent_changepoint(reps, min_segment=3):
    """
    The time at which the ensemble's latent sequence changes most: the boundary k that
    best splits the ensemble-mean representation into two segments with different means,
    i.e. maximizes k (T - k) / T * |mean(f[:k]) - mean(f[k:])|^2. The representations
    preserve the time axis, so this is a coarse onset (one timestep is ~0.32 s at 100 Hz).

    reps: (batch, members, timesteps, channels). Returns (batch,) sample offsets of the
    boundary from the window start.
    """
    f = reps.mean(axis=1)                                   # (batch, T, C)
    n_timesteps = f.shape[1]
    cs = np.cumsum(f, axis=1)
    total = cs[:, -1:, :]
    ks = np.arange(min_segment, n_timesteps - min_segment + 1)
    before = cs[:, ks - 1, :] / ks[None, :, None]
    after = (total - cs[:, ks - 1, :]) / (n_timesteps - ks)[None, :, None]
    gain = ks * (n_timesteps - ks) / n_timesteps * np.sum((before - after) ** 2, axis=-1)
    k = ks[np.argmax(gain, axis=1)]
    return k * MODEL_WINDOW / n_timesteps




def continuous_array(sta, hours):
    """(samples, 3) float array, E N Z, from START for `hours`; NaN where there is no data."""
    st = station_stream(sta, hours)
    end = START + 3600 * hours
    n = int(round(3600 * hours * SR))
    out = np.full((n, 3), np.nan, dtype=np.float32)
    for c, names in enumerate((("E", "2"), ("N", "1"), ("Z",))):
        tr = next((t for t in st if t.stats.channel[-1] in names), None)
        if tr is None:
            continue
        tr = tr.copy()
        tr.trim(START, end, pad=True, fill_value=None, nearest_sample=True)
        k = int(round((tr.stats.starttime - START) * SR))
        data = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(tr.data, dtype=np.float64)), np.nan)
        lo, hi = max(k, 0), min(k + len(data), n)
        out[lo:hi, c] = data[lo - k:hi - k]
    return out


def scan_station(sta, hours, recovar, onset_only=False):
    cache = OUT / f"scores_{sta}.npz"
    x = continuous_array(sta, hours)
    gap = np.isnan(x).any(axis=1)
    xf = np.nan_to_num(x)
    n = len(xf)
    stride, block, margin = int(STRIDE_S * SR), int(BLOCK_S * SR), int(15 * SR)
    starts = np.arange(0, n - MODEL_WINDOW + 1, stride)
    # A window is usable when it has no gap: count gap samples with a cumulative sum.
    cg = np.concatenate([[0], np.cumsum(gap)])
    usable = (cg[starts + MODEL_WINDOW] - cg[starts]) == 0

    if cache.exists():
        c = np.load(cache)
        scores = c["scores"]
    else:
        scores = np.full(len(starts), np.nan, dtype=np.float32)
        for b0 in range(0, n, block):
            sel = np.where((starts >= b0) & (starts < b0 + block) & usable)[0]
            if not len(sel):
                continue
            s0 = max(b0 - margin, 0)
            s1 = min(b0 + block + MODEL_WINDOW + margin, n)
            windows = recovar_preprocess(xf[s0:s1], starts[sel] - s0, SR)
            sc, _ = recovar(windows)
            scores[sel] = sc
        np.savez(cache, starts=starts, scores=scores)
    print(f"  {sta}: {usable.sum()} of {len(starts)} windows usable; "
          f"{np.nansum(scores >= 0.45)} score >= 0.45", flush=True)

    z = picker_filter(xf, SR)[:, Z:Z + 1]
    picks = []
    for i in np.where(scores >= MIN_SCORE)[0]:
        s = starts[i]
        if onset_only:      # one-sided local AIC on 8-sample blocks: onsets only, not coda decay
            pk = local_onset_pick(z, s, s + MODEL_WINDOW, SR)
        else:
            pk = multiscale_pick(z, s, s + MODEL_WINDOW, SR, scales=(8,))
        if pk is not None:
            picks.append((pk, float(scores[i]), onset_ratio(z[:, 0], pk)))
    picks.sort()
    merged = []
    for pk, sc, ratio in picks:
        if merged and pk - merged[-1][0] <= MERGE_S * SR:
            if sc > merged[-1][1]:
                merged[-1] = [pk, sc, ratio, merged[-1][3] + 1]
            else:
                merged[-1][3] += 1
        else:
            merged.append([pk, sc, ratio, 1])
    rows = [{"station": sta, "time": str(START + pk / SR), "timestamp": float(START) + pk / SR,
             "score": sc, "onset_ratio": ratio, "n_windows": nw} for pk, sc, ratio, nw in merged]
    return pd.DataFrame(rows)


def onset_ratio(z, pk):
    """RMS amplitude in the second after sample pk over that in the two seconds before."""
    after = z[pk:pk + int(SR)]
    before = z[max(pk - int(2 * SR), 0):pk]
    if len(after) == 0 or len(before) == 0:
        return np.nan
    return float(np.sqrt(np.mean(after ** 2)) / (np.sqrt(np.mean(before ** 2)) + 1e-12))


def stations_table():
    path = OUT / "stations.csv"
    if not path.exists():
        inv = Client(base_url="https://eida.koeri.boun.edu.tr", timeout=300).get_stations(
            network="KO", station=",".join(STATIONS), starttime=START, endtime=START + 3600, level="station")
        rows = [{"id": s.code, "latitude": s.latitude, "longitude": s.longitude, "elevation": s.elevation}
                for net in inv for s in net]
        pd.DataFrame(rows).drop_duplicates("id").to_csv(path, index=False)
    return pd.read_csv(path)


def catalogue_table(hours):
    rows = []
    for h in range(hours):
        for e in read_events(str(CACHE / "isc" / f"hour{h:02d}.xml")):
            o = e.preferred_origin() or e.origins[0]
            mag = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
            ours = {p.waveform_id.station_code for p in e.picks if p.waveform_id.station_code in STATIONS
                    and (p.phase_hint or "P").upper().startswith("P")}
            rows.append({"event_id": str(e.resource_id).split("evid=")[-1].split("/")[-1],
                         "time": str(o.time), "timestamp": float(o.time), "latitude": o.latitude,
                         "longitude": o.longitude, "depth_km": (o.depth or np.nan) / 1000,
                         "magnitude": mag.mag if mag else np.nan,
                         "magnitude_type": mag.magnitude_type if mag else None,
                         "agency": o.creation_info.agency_id if o.creation_info else None,
                         "n_our_stations_picked": len(ours)})
    cat = pd.DataFrame(rows).sort_values("timestamp")
    cat.to_csv(OUT / "catalogue.csv", index=False)
    return cat


def run(hours, onset_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    stations_table()
    cat = catalogue_table(hours)
    print(f"Catalogue: {len(cat)} events in {hours} h", flush=True)
    recovar = Recovar()
    picks = pd.concat([scan_station(sta, hours, recovar, onset_only) for sta in STATIONS], ignore_index=True)
    name = "picks_onesided.csv" if onset_only else "picks.csv"
    picks.to_csv(OUT / name, index=False)
    print(f"Wrote {len(picks)} picks (window score >= {MIN_SCORE}) to {OUT / name}", flush=True)
    print(picks.groupby("station").apply(lambda g: pd.Series(
        {f"score>={t}": int((g.score >= t).sum()) for t in (0.2, 0.45, 0.6, 0.8)})).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument("--onset-only", action="store_true",
                        help="one-sided local AIC (pickers.local_onset_pick): the best onset where the "
                             "energy rises, not the best change (picks_onesided.csv)")
    args = parser.parse_args()
    run(args.hours, args.onset_only)
