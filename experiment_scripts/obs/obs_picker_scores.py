"""
Supervised pickers on the Alaska OBS label-check windows (build_obs_alaska): each sees the 30 s
window (3001 samples) and its window score is the maximum of its P probability ("P") or of its
P and S probabilities ("PS").

- PickBlue (PhaseNet base; Bornstein et al. 2023): trained on this dataset's train split, Z12H;
  its own preprocessing (0.5 Hz high-pass on H, detrend, peak per component). Traces without a
  hydrophone get zeros there.
- PhaseNet "original" (Zhu & Beroza 2019, northern California) and "stead": land models, given
  Z, 1, 2 as their Z, N, E.

Runs in the sbobs env; writes results/obs_alaska/pickers_<split>.csv (one row per window, in the
order of label_windows_<split>.csv).

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/sbobs/bin/python -m experiment_scripts.obs.obs_picker_scores
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parents[2]
WINDOWS = HERE / "data" / "obs_alaska"
RESULTS = HERE / "results" / "obs_alaska"


def picker_inputs(x, sr, history, model):
    """(n, channels, 3001) inputs in the model's component order, its filters applied first."""
    x = x.astype(np.float64)
    if model.filter_args:       # PickBlue: a causal 0.5 Hz high-pass on the hydrophone (ObsPy's default form)
        sos = butter(4, model.filter_kwargs["??H"]["freq"], btype="highpass", fs=sr, output="sos")
        x[:, :, 3] = sosfilt(sos, x[:, :, 3] - x[:, :, 3].mean(axis=1, keepdims=True), axis=1)
    ours = {"Z": 0, "1": 1, "2": 2, "H": 3, "N": 1, "E": 2}
    order = [ours[c] for c in model.component_order]
    w0 = int(history * sr)
    return np.transpose(x[:, w0:w0 + model.in_samples, :][:, :, order], (0, 2, 1)).astype(np.float32)


def scores(model, inputs, device):
    model.to(device).eval()
    p, s = model.labels.index("P"), model.labels.index("S")
    out = {"P": [], "PS": []}
    with torch.no_grad():
        for b in range(0, len(inputs), 256):
            batch = model.annotate_batch_pre(torch.tensor(inputs[b:b + 256], device=device), {})
            y = model(batch).cpu().numpy()                                  # (batch, 3, samples)
            out["P"].append(y[:, p].max(axis=1))
            out["PS"].append(np.maximum(y[:, p].max(axis=1), y[:, s].max(axis=1)))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    import argparse
    from data_preparation.obs.build_obs_other import LABEL_SETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="alaska", help="label windows: alaska (dev, test) or other (build_obs_other)")
    set_name = ap.parse_args().set
    folder, splits = LABEL_SETS[set_name]
    global WINDOWS, RESULTS
    WINDOWS, RESULTS = HERE / "data" / folder, HERE / "results" / folder
    import seisbench.models as sbm
    RESULTS.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {"pickblue": sbm.PickBlue(base="phasenet"),
              "phasenet_original": sbm.PhaseNet.from_pretrained("original"),
              "phasenet_stead": sbm.PhaseNet.from_pretrained("stead")}
    if set_name == "ingv":      # trained on INSTANCE (Italian stations, to 2020): the in-domain supervised reference
        models["phasenet_instance"] = sbm.PhaseNet.from_pretrained("instance")
    for split in splits:
        with h5py.File(WINDOWS / f"label_windows_{split}.hdf5", "r") as f:
            x, sr, history = f["x"][:], f.attrs["sampling_rate"], f.attrs["history_s"]
        cols = {}
        for name, model in models.items():
            for kind, v in scores(model, picker_inputs(x, sr, history, model), device).items():
                cols[f"{name}:{kind}"] = v
        pd.DataFrame(cols).to_csv(RESULTS / f"pickers_{split}.csv", index=False)
        print(f"{split}: {len(x)} windows scored by {', '.join(models)}", flush=True)


if __name__ == "__main__":
    main()
