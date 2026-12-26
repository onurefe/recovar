"""The Alaska traces of the SeisBench OBS dataset (Bornstein et al. 2023, PickBlue), read from SeisBench's own files."""
from pathlib import Path

import numpy as np
import pandas as pd

OBS = Path.home() / ".seisbench" / "datasets" / "obs"
CHUNKS = ["201805", "201806", "201807", "201808", "201809", "201810", "201811", "201812",
          "201901", "201902", "201903", "201904", "201905", "201906", "201907", "201908"]
CHUNK_N = 15000


def trace_table():
    rows = []
    for c in CHUNKS:
        m = pd.read_csv(OBS / f"metadata{c}.csv", low_memory=False)
        m["chunk"] = c
        rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    m = m[m.split.isin(["train", "dev"]) & (m.trace_npts == CHUNK_N)
          & m.trace_component_order.map(lambda s: all(ch in s for ch in "Z12"))]
    return m.reset_index(drop=True)


def read_trace(files, chunk, ref, order):
    """'bucket3$17,:4,:15000' -> (15000, 3) float64 Z, 1, 2."""
    bucket, rest = ref.split("$")
    i = int(rest.split(",")[0])
    x = files[chunk][f"data/{bucket}"][i]                                   # (channels, samples)
    return np.stack([x[order.index(ch), :CHUNK_N] for ch in "Z12"], axis=1).astype(np.float64)
