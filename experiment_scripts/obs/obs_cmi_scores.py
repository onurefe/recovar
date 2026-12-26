"""
The OBS covariance-spectrum student's CMI as an event detector on the label-check windows (user's question,
2026-12-23: "How is max CMI as a detector?").

Each label window is stored with 10 s of history (label_windows_<split>.hdf5, Z12H). The student (the checkpoint
obs_cmi_weights uses) runs causally over history + window, Z12 only, from the first stored sample, so event and noise
windows get the same 10 s of past (noise windows lie ~10 s into their traces, so no more is available for them).

    CMI_s(i) = KL(A_s(i) || B_s(i - 1))   past-only, nats, at scale s; assigned to the samples of block i.
    c(t)     = mean over scales of CMI_s / m_s  (m_s from the training weights file, as for the reconstruction weights)

Scores per window (over the 30 s window only, not its history): cmi:max / cmi:mean / cmi:p95 of c(t), and
cmi_<s>s:max, the maximum raw CMI at one scale. Choose on dev, report on test.

    python -m experiment_scripts.obs.obs_cmi_scores [--set other|ingv] [--student obs|ingv]

--student obs11: the Alaska OBS student on 1-20 Hz with 11 scales (to 10.24 s), m_s from its training streams;
scores in cmi_scores_<split>_obs11.csv.
--student ingv: the INGV 2024 land student (spectrum_gauss, shared10, highpass_floor), its scale means m_s from its
own training streams; scores in cmi_scores_<split>_ingvstudent.csv.
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from recovar_picker import model as ms  # noqa: E402
from train_test_environment.picker.train import model_path  # noqa: E402
from recovar_picker.inputs import causal_preprocess  # noqa: E402
from .obs_cmi_weights import ARCH, HEAD, block_cmi_fast  # noqa: E402
from train_test_environment.picker.obs_data import MODE, SPAN  # noqa: E402
from train_test_environment.picker.data import data_paths  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
LABELS = HERE / "data" / "obs_alaska"
RESULTS = HERE / "results" / "obs_alaska"
WEIGHTS = HERE / "data" / "recovar_runs" / "preprocessed" / "OBS_ALASKA" / "OBS_ALASKA_0b764a20_cmiweights.hdf5"
BATCH = 64
# Students (--student): input mode, span, the order of the stored Z, 1/N, 2/E channels it was trained on, the suffix
# of its score files, and its arch. obs: Alaska OBS, 5 Hz high-pass, 10 scales (Z, 1, 2); obs11: Alaska OBS, 1-20 Hz,
# 11 scales to 10.24 s (user, 2026-12-23); ingv: INGV 2024 land, trained on E, N, Z.
STUDENTS = {"obs": (MODE, SPAN, [0, 1, 2], "", ARCH),
            "obs11": ("bandpass1_20_floor", SPAN, [0, 1, 2], "_obs11", "shared11"),
            "ingv": ("highpass_floor", "ingv2024", [2, 1, 0], "_ingvstudent", ARCH)}
STUDENT = STUDENTS["obs"]


def _prep(x):
    return causal_preprocess(x[:, STUDENT[2]].astype(np.float64), STUDENT[0])


def stream_scale_means(model, n=1000, stretch=30000, seed=0):
    """Per-scale mean CMI over n windows of the student's own training streams (each inside one stretch: 5 min for
    INGV, one 150 s trace for OBS), for a student without CMI reconstruction weights."""
    rng = np.random.default_rng(seed)
    files = sorted(data_paths(STUDENT[0], STUDENT[1])[0].glob("*.npy"))
    pad = 15360
    x = np.zeros((n, pad, 3), np.float32)
    for k in range(n):
        a = np.load(files[rng.integers(len(files))], mmap_mode="r")
        j = rng.integers(len(a) // stretch) * stretch
        seg = a[j:j + min(stretch, pad)]
        x[k, :len(seg)] = seg
    sums = cnt = 0
    for b in range(0, n, 32):
        scales, c = block_cmi_fast(model, x[b:b + 32], STUDENT[4])
        sums = sums + np.array([q[:, :stretch // s].sum() for q, s in zip(c, scales)])
        cnt = cnt + np.array([q[:, :stretch // s].size for q, s in zip(c, scales)])
    return sums / cnt


def split_scores(model, split, m_s):
    with h5py.File(LABELS / f"label_windows_{split}.hdf5") as f:
        assert f.attrs["components"] == "Z12H"
        sr, h, win = f.attrs["sampling_rate"], f.attrs["history_s"], f.attrs["window_s"]
        x = f["x"][:, :, :3]
    w0, w1 = int(h * sr), int((h + win) * sr)
    n = x.shape[1]
    smax = max(ms.scales_of(STUDENT[4]))
    pad = -(-n // smax) * smax
    with Pool(12) as p:
        inp = np.stack(p.map(_prep, list(x), chunksize=64))
    inp = np.concatenate([inp, np.zeros((len(inp), pad - n, 3), np.float32)], axis=1)
    cols = {}
    for a in range(0, len(inp), BATCH):
        scales, c = block_cmi_fast(model, inp[a:a + BATCH], STUDENT[4])
        per = [np.repeat(ci, s, axis=1)[:, w0:w1] for ci, s in zip(c, scales)]
        comb = np.mean([q / m for q, m in zip(per, m_s)], axis=0)
        part = {"cmi:max": comb.max(1), "cmi:mean": comb.mean(1), "cmi:p95": np.percentile(comb, 95, axis=1)}
        part.update({f"cmi_{s / sr:g}s:max": q.max(1) for q, s in zip(per, scales)})
        for k, v in part.items():
            cols.setdefault(k, []).append(v)
        if (a // BATCH) % 40 == 0:
            print(f"  {split}: {a + len(inp[a:a + BATCH])}/{len(inp)}", flush=True)
    rows = pd.read_csv(LABELS / f"label_windows_{split}.csv")
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    df.insert(0, "label", rows.label.values)
    df.to_csv(RESULTS / f"cmi_scores_{split}{STUDENT[3]}.csv", index=False)
    y = (df.label == "event").values
    return {k: roc_auc_score(y, df[k]) for k in df.columns[1:]}


def main():
    import argparse
    from data_preparation.obs.build_obs_other import LABEL_SETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="alaska", help="label windows: alaska, other (build_obs_other), ingv (build_ingv_label)")
    ap.add_argument("--student", default="obs", choices=sorted(STUDENTS))
    args = ap.parse_args()
    folder, splits = LABEL_SETS[args.set]
    global LABELS, RESULTS, STUDENT
    LABELS, RESULTS = HERE / "data" / folder, HERE / "results" / folder
    STUDENT = STUDENTS[args.student]
    RESULTS.mkdir(parents=True, exist_ok=True)
    model = ms.build_model(STUDENT[4], HEAD)
    model.load_weights(str(model_path(STUDENT[0], HEAD, STUDENT[1], STUDENT[4])))
    if args.student == "obs":
        with h5py.File(WEIGHTS) as f:
            m_s = np.array(list(json.loads(f.attrs["scale_means"]).values()))
    else:
        m_s = stream_scale_means(model, stretch=15000 if STUDENT[1] == SPAN else 30000)
    print("scale means:", np.round(m_s, 3), flush=True)
    auc = {s: split_scores(model, s, m_s) for s in splits}
    t = pd.DataFrame(auc).sort_values(splits[0], ascending=False)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
