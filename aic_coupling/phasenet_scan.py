"""
PhaseNet P and S picks on the continuous Balıkesir records (the same stations and hours as
scan_continuous), for association with associate.py. Runs in the SeisBench environment:

    /opt/miniconda3/envs/seisbench/bin/python -m aic_coupling.phasenet_scan --weights stead instance

Picks down to probability MIN_PROB are kept with their peak probability, so the threshold can
be chosen at association.
"""
import argparse
import time

import pandas as pd
from obspy import Stream, read

from .build_balikesir_dataset import CACHE, START, STATIONS
from .scan_continuous import OUT

MIN_PROB = 0.05


def station_stream(sta, hours):
    st = Stream()
    for h in range(hours):
        st += read(str(CACHE / "mseed" / sta / f"hour{h:02d}.mseed"))
    st.merge(method=1, fill_value=None)
    st = st.split()                      # gaps become separate traces; SeisBench handles them
    st.trim(START, START + 3600 * hours)
    return st


def run(weights_list, hours, threads):
    import seisbench.models as sbm
    import torch
    torch.set_num_threads(threads)
    for w in weights_list:
        model = sbm.PhaseNet.from_pretrained(w)
        rows = []
        t0 = time.time()
        for sta in STATIONS:
            out = model.classify(station_stream(sta, hours), P_threshold=MIN_PROB, S_threshold=MIN_PROB)
            for p in out.picks:
                rows.append({"station": sta, "phase": p.phase, "time": str(p.peak_time),
                             "timestamp": float(p.peak_time), "score": float(p.peak_value)})
        picks = pd.DataFrame(rows).sort_values("timestamp")
        path = OUT / f"phasenet_{w}_picks.csv"
        picks.to_csv(path, index=False)
        summary = picks.assign(p30=picks.score >= 0.3).groupby(["station", "phase"]).p30.agg(["size", "sum"])
        print(f"PhaseNet ({w}): {len(picks)} picks with probability >= {MIN_PROB} in {time.time() - t0:.0f} s; "
              f"wrote {path}\nper station and phase (all / >= 0.3):\n{summary.unstack().to_string()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", nargs="+", default=["stead", "instance"])
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.weights, args.hours, args.threads)
