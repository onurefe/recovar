"""
PhaseNet P and S probabilities for every trace of a dataset made by build_ingv_dataset, on
the padded-trace sample grid, saved for phasenet_eval. Needs SeisBench (PyTorch), so it runs
in its own environment, apart from RECOVAR's TensorFlow one:

    /opt/miniconda3/envs/seisbench/bin/python -m aic_coupling.phasenet_annotate \\
        aic_coupling/data/ingv2023_150ev --weights stead instance

SeisBench's annotate does PhaseNet's own preprocessing (normalization, windowing, and the
weights' filter if they define one) on the raw counts.
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, Trace, UTCDateTime


def load_streams(prefix):
    meta = pd.read_csv(str(prefix) + ".csv")
    with h5py.File(str(prefix) + ".hdf5", "r") as f:
        x = f["waveforms"][()]
        sr, pad = float(f.attrs["sampling_rate"]), int(f.attrs["pad_samples"])
    st = Stream()
    starts = []
    for i, row in meta.iterrows():
        t0 = UTCDateTime(row["trace_start_time"]) - pad / sr        # start of the padded trace
        starts.append(t0)
        for c, comp in enumerate("ENZ"):
            # One made-up station per trace, so SeisBench never joins traces of the same station.
            st.append(Trace(x[i, :, c].astype(np.float64), header={
                "network": "XX", "station": f"T{i:04d}", "location": "", "channel": f"HH{comp}",
                "sampling_rate": sr, "starttime": t0}))
    return meta, st, starts, x.shape[1], sr


def on_grid(trace, t0, n, sr):
    """A probability trace placed on the padded trace's sample grid (zero where it has no value)."""
    out = np.zeros(n, dtype=np.float32)
    k = int(round((trace.stats.starttime - t0) * sr))
    data = trace.data.astype(np.float32)
    lo, hi = max(k, 0), min(k + len(data), n)
    if hi > lo:
        out[lo:hi] = data[lo - k:hi - k]
    return out


def run(prefix, weights_list, out_dir, threads):
    import seisbench
    import seisbench.models as sbm
    import torch

    # The package limits BLAS/OpenMP to one thread for the small-matrix pickers; PhaseNet's
    # convolutions do benefit from a few.
    torch.set_num_threads(threads)

    meta, st, starts, n, sr = load_streams(prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    for weights in weights_list:
        model = sbm.PhaseNet.from_pretrained(weights)
        t = time.time()
        ann = model.annotate(st)
        p = np.zeros((len(meta), n), dtype=np.float32)
        s = np.zeros((len(meta), n), dtype=np.float32)
        for tr in ann:
            i = int(tr.stats.station[1:])
            phase = tr.stats.channel.split("_")[-1]
            if phase == "P":
                p[i] = on_grid(tr, starts[i], n, sr)
            elif phase == "S":
                s[i] = on_grid(tr, starts[i], n, sr)
        path = out_dir / f"phasenet_{weights}.npz"
        np.savez_compressed(path, p=p, s=s, trace_name=meta["trace_name"].to_numpy().astype(str),
                            seisbench_version=seisbench.__version__)
        print(f"PhaseNet ({weights}): {len(meta)} traces in {time.time() - t:.0f} s, "
              f"max P prob median {np.median(p.max(axis=1)):.2f}; wrote {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="e.g. aic_coupling/data/ingv2023_150ev")
    parser.add_argument("--weights", nargs="+", default=["stead", "instance"])
    parser.add_argument("--threads", type=int, default=4, help="PyTorch threads")
    parser.add_argument("--out", default=None, help="default: aic_coupling/results/<dataset>")
    args = parser.parse_args()
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "results" / Path(args.dataset).name
    run(args.dataset, args.weights, out, args.threads)
