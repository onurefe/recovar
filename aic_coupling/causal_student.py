"""
A causal student that turns RECOVAR's window-level detections into a picker.

The student reads waveforms through causal (masked) convolutions, so its output at sample t
depends only on samples up to t. Every sample of a 60 s window is trained with cross-entropy
against RECOVAR's score for the whole window (the teacher). Before the onset the student
cannot tell an event window from a noise window, so it stays near the base rate; once the
onset arrives it has the evidence and its probability rises. The step-to-step change of the
log-odds is the evidence each new sample brings, so the onset is where the log-odds starts
climbing (as in CUSUM).

  Student input (causal, --input):
      highpass  causal Butterworth high-pass at HP_HZ (order HP_ORDER), then division by the
                RMS of the past RMS_S seconds (one scale for the three components).
      raw       only the past RMS_S seconds' mean removed and their RMS divided out.
  Teacher:     RECOVAR 60 s five-stage model (Balıkesir, best epoch 59), on the same windows
               with its own preprocessing (FFT bandpass with 15 s context, normalization over
               the window); its score is the soft target for every sample of the window.
  Data:        Balıkesir continuous records, hours 12-24 (as the teacher's training data),
               8 stations; 60 s windows on a STRIDE_S grid with a random offset each, in
               gap-free stretches, with WARM_S of filter and RMS warm-up before every window.
               Windows ending in the last VAL_HOURS are the validation set.
  Student:     causal residual blocks (kernel 3, dilations 1 ... 128, CHANNELS channels),
               receptive field 511 samples (5.1 s); no batch normalization, whose batch
               statistics would mix future samples into the past. Each window is fed with
               LEAD samples before it; the loss covers the 60 s window only.
               --arch fullpast (default): the head also reads the running mean and running soft
               maximum (log-mean-exp) of the local features over every sample since the window
               start, so the output at t sees the whole window up to t; at the window's last
               sample it has seen what the teacher saw. --arch local: the stack alone (5.1 s).
  Evaluation:  INGV 2023. Detection: ROC AUC of the maximum probability over the 60 s trace,
               and of the probability at the trace's last sample (the verdict on the whole trace).
               Picking on compare_pickers' 7 s and 30 s windows, from the log-odds L = logit(p):
               'step fit' = the split of L into a lower and a higher level with least squared error;
               'cusum' = the last minimum of L before its maximum in the window;
               'steepest' = the largest one-sample increase of L.

    python -m aic_coupling.causal_student                 # build data if missing, train, evaluate
    python -m aic_coupling.causal_student --evaluate      # evaluate a trained student
    python -m aic_coupling.causal_student --input raw     # the raw-input variant
    python -m aic_coupling.causal_student --arch local    # the 5.1 s student
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

from .build_balikesir_dataset import STATIONS
from .compare_pickers import stats
from .pickers import recovar_preprocess
from .scan_continuous import continuous_array
from .train_60s import DATA, MODELS, SR, W60

HP_HZ, HP_ORDER = 1.0, 4
RMS_S = 10.0
WARM_S = 30.0
STRIDE_S = 20.0
CONTEXT = 1500                       # teacher's preprocessing context on each side (samples)
HOURS = (12, 24)
VAL_HOURS = 2
LEAD = 512                           # samples fed before each window (> receptive field 511)
CHANNELS = 32
DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128)
BATCH, EPOCHS, LR = 64, 15, 1e-3
SEED = 0
TEACHER_WEIGHTS = MODELS / "recovar60s_five_stage_balikesir_scratch.h5"
RESULTS = Path(__file__).resolve().parent / "results" / "ingv2023_150ev"


def causal_preprocess(x, mode="highpass", sr=SR):
    """(n, 3) raw counts without gaps -> (n, 3) float32, each sample from the past only."""
    x = np.asarray(x, dtype=np.float64)
    w = int(RMS_S * sr)
    if mode == "highpass":
        sos = butter(HP_ORDER, HP_HZ, btype="highpass", fs=sr, output="sos")
        zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]          # start in steady state
        y, _ = sosfilt(sos, x, axis=0, zi=zi)
    else:
        c = np.concatenate([np.zeros((1, 3)), np.cumsum(x, axis=0)])
        k = np.arange(len(x))
        lo = np.maximum(k - w, 0)
        cnt = np.maximum(k - lo, 1)[:, None]
        mean_past = np.where((k > 0)[:, None], (c[k] - c[lo]) / cnt, x[0])
        y = x - mean_past
    e = np.concatenate([[0.0], np.cumsum((y ** 2).sum(axis=1))])        # energy of the 3 components
    k = np.arange(len(y))
    lo = np.maximum(k - w, 0)
    rms = np.sqrt((e[k] - e[lo]) / (3 * np.maximum(k - lo, 1)))           # samples before k only
    rms[0] = np.sqrt((y[0] ** 2).mean())
    # A fixed floor and clip: a floor taken from the whole record would let the future leak into
    # the first samples, where the past RMS is still near zero.
    return np.clip(y / np.maximum(rms, 1e-12)[:, None], -1e3, 1e3).astype(np.float32)


def data_paths(mode):
    d = DATA / f"student_balikesir_{mode}"
    return d, d / "windows.csv"


def build_dataset(mode):
    """Normalized streams per station and the window table with teacher scores."""
    import tensorflow as tf
    from recovar import earthquake_score
    from .train_60s import build_model
    d, table = data_paths(mode)
    d.mkdir(parents=True, exist_ok=True)
    teacher = build_model("60s_five_stage")
    teacher.load_weights(str(TEACHER_WEIGHTS))
    rng = np.random.default_rng(SEED)
    lo_h = int((HOURS[0] * 3600 - WARM_S - 60) * SR)                    # a little before hour 12, for warm-up
    split = int((HOURS[1] - VAL_HOURS) * 3600 * SR) - lo_h
    stride, warm = int(STRIDE_S * SR), int(WARM_S * SR)
    rows = []
    for sta in STATIONS:
        t0 = time.time()
        raw = continuous_array(sta, HOURS[1])[lo_h:]
        gap = np.isnan(raw).any(axis=1)
        stream = np.zeros(raw.shape, np.float32)
        edges = np.flatnonzero(np.diff(np.concatenate([[1], gap.astype(int), [1]])))
        starts = []
        for a, b in zip(edges[::2], edges[1::2]):                         # gap-free stretches [a, b)
            if b - a < warm + LEAD + W60 + 2 * CONTEXT:
                continue
            stream[a:b] = causal_preprocess(raw[a:b], mode)
            first = max(a + max(warm + LEAD, CONTEXT), int((WARM_S + 60) * SR))   # never before hour 12
            for s in range(first, b - W60 - CONTEXT, stride):
                s += int(rng.integers(0, stride))
                if s + W60 + CONTEXT > b or s - CONTEXT < a:
                    continue
                if s < split < s + W60 + CONTEXT:                         # keep windows clear of the split
                    continue
                starts.append(s)
        scores = []
        for k in range(0, len(starts), 64):
            batch = np.concatenate([recovar_preprocess(np.nan_to_num(raw[s - CONTEXT:s + W60 + CONTEXT]), [CONTEXT], SR,
                                                       window=W60) for s in starts[k:k + 64]])
            scores.append(earthquake_score(teacher.aligned_representations(batch)))
        scores = np.concatenate(scores) if scores else np.zeros(0)
        np.save(d / f"{sta}.npy", stream)
        rows += [{"station": sta, "start": s, "score": float(sc), "part": "val" if s > split else "train"}
                 for s, sc in zip(starts, scores)]
        print(f"  {sta}: {len(starts)} windows, teacher score median {np.median(scores):.3f}, "
              f"share above 0.5 {np.mean(scores > 0.5):.1%} ({time.time() - t0:.0f} s)", flush=True)
        del raw, stream
    df = pd.DataFrame(rows)
    df.to_csv(table, index=False)
    return df


def past_pool(f):
    """Running mean and running soft maximum (log-mean-exp) of f over every sample from the window
    start (input index LEAD) up to and including t; zeros before the window start."""
    import tensorflow as tf
    g = f[:, LEAD:]
    n = tf.cast(tf.range(1, tf.shape(g)[1] + 1), g.dtype)[None, :, None]
    mean = tf.cumsum(g, axis=1) / n
    soft_max = tf.math.cumulative_logsumexp(g, axis=1) - tf.math.log(n)
    return tf.pad(tf.concat([mean, soft_max], axis=-1), [[0, 0], [LEAD, 0], [0, 0]])


def build_student(arch="fullpast"):
    """arch 'local': the head sees the causal stack only (the past 5.1 s).
    arch 'fullpast': the head also sees the running mean and soft maximum of the local features over
    the whole window so far, so the output at t depends on every sample from the window start to t."""
    import tensorflow as tf
    inp = tf.keras.Input((None, 3))
    h = tf.keras.layers.Conv1D(CHANNELS, 1)(inp)
    for dil in DILATIONS:
        r = tf.keras.layers.Conv1D(CHANNELS, 3, dilation_rate=dil, padding="causal", activation="relu")(h)
        r = tf.keras.layers.Conv1D(CHANNELS, 1)(r)
        h = tf.keras.layers.Add()([h, r])
    h = tf.keras.layers.ReLU()(h)
    if arch == "fullpast":
        f = tf.keras.layers.Conv1D(CHANNELS, 1)(h)                         # the features that get pooled
        h = tf.keras.layers.Concatenate()([h, tf.keras.layers.Lambda(past_pool, name="past_pool")(f)])
    h = tf.keras.layers.Conv1D(CHANNELS, 1, activation="relu")(h)
    out = tf.keras.layers.Conv1D(1, 1)(h)                                  # logits
    return tf.keras.Model(inp, out)


def run_name(mode, arch):
    return mode if arch == "local" else f"{mode}_{arch}"


def student_path(mode, arch="fullpast"):
    return MODELS / f"causal_student_{run_name(mode, arch)}.h5"


def train(mode, epochs=EPOCHS, arch="fullpast"):
    import tensorflow as tf
    d, table = data_paths(mode)
    df = pd.read_csv(table)
    streams = {sta: np.load(d / f"{sta}.npy", mmap_mode="r") for sta in df["station"].unique()}
    weight = np.ones((BATCH, LEAD + W60), np.float32)
    weight[:, :LEAD] = 0

    def batches(part, shuffle):
        sub = df[df["part"] == part].reset_index(drop=True)
        order = np.random.default_rng().permutation(len(sub)) if shuffle else np.arange(len(sub))
        for k in range(0, (len(sub) // BATCH) * BATCH, BATCH):
            rows = sub.iloc[order[k:k + BATCH]]
            x = np.stack([streams[r.station][r.start - LEAD:r.start + W60] for r in rows.itertuples()])
            y = np.repeat(rows["score"].to_numpy(np.float32)[:, None, None], LEAD + W60, axis=1)
            yield x, y, weight

    def dataset(part, shuffle):
        return tf.data.Dataset.from_generator(lambda: batches(part, shuffle), output_signature=(
            tf.TensorSpec((BATCH, LEAD + W60, 3), tf.float32), tf.TensorSpec((BATCH, LEAD + W60, 1), tf.float32),
            tf.TensorSpec((BATCH, LEAD + W60), tf.float32))).prefetch(2)

    model = build_student(arch)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    path = student_path(mode, arch)
    name = run_name(mode, arch)
    (MODELS / f"causal_student_{name}_epochs").mkdir(exist_ok=True)
    model.fit(dataset("train", True), validation_data=dataset("val", False), epochs=epochs, verbose=2,
              callbacks=[tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                                            save_weights_only=True),
                         tf.keras.callbacks.ModelCheckpoint(str(MODELS / f"causal_student_{name}_epochs" / "epoch{epoch:03d}.h5"),
                                                            save_weights_only=True),
                         tf.keras.callbacks.CSVLogger(str(MODELS / f"causal_student_{name}_history.csv"))])
    model.load_weights(str(path))
    return model


def ingv_probabilities(model, mode, arch="fullpast"):
    """Student probability and log-odds at every sample of the padded INGV arrays (N, 8000). The
    preprocessing runs over the whole padded record (10 s of warm-up before the trace). The 'local'
    student runs over the whole record too; the 'fullpast' student gets LEAD samples before the trace
    and pools from the trace start, as in training, so samples outside the trace are NaN."""
    with h5py.File(str(DATA / "ingv2023_150ev.hdf5"), "r") as f:
        x = f["waveforms"][()]; pad, n = int(f.attrs["pad_samples"]), int(f.attrs["trace_samples"])
    xs = np.stack([causal_preprocess(xi, mode) for xi in x])
    if arch == "local":
        logits = np.concatenate([model(xs[k:k + 64], training=False).numpy()[..., 0] for k in range(0, len(xs), 64)])
    else:
        a = pad - LEAD
        logits = np.full(xs.shape[:2], np.nan, np.float32)
        logits[:, pad:pad + n] = np.concatenate([model(xs[k:k + 64, a:pad + n], training=False).numpy()[:, LEAD:, 0]
                                                 for k in range(0, len(xs), 64)])
    return 1 / (1 + np.exp(-logits)), logits


def step_fit(seg):
    """Index splitting seg into a lower and a higher level with the least squared error around the two means."""
    n = len(seg); c1 = np.cumsum(seg); c2 = np.cumsum(seg ** 2)
    k = np.arange(1, n)
    left = c2[k - 1] - c1[k - 1] ** 2 / k
    right = (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k)
    up = (c1[-1] - c1[k - 1]) / (n - k) > c1[k - 1] / k
    return int(k[np.argmin(np.where(up, left + right, np.inf))])


def picks_from_logodds(L, a0, a1):
    seg = L[a0:a1]
    top = int(np.argmax(seg))
    before = seg[:top + 1]
    cusum = a0 + int(len(before) - 1 - np.argmin(before[::-1]))           # last minimum before the maximum
    steep = a0 + int(np.argmax(np.diff(seg))) + 1
    return cusum, steep, a0 + step_fit(seg)


def evaluate(model, mode, arch="fullpast"):
    from sklearn.metrics import roc_auc_score, roc_curve
    meta = pd.read_csv(str(DATA / "ingv2023_150ev.csv"))
    y = (meta["label"] == "eq").to_numpy()
    pad, n = 1000, W60
    name = run_name(mode, arch)
    p, L = ingv_probabilities(model, mode, arch)
    np.savez(RESULTS / f"causal_student_{name}_ingv.npz", p=p.astype(np.float32), logodds=L.astype(np.float32))
    ref = pd.read_csv(MODELS / "ingv_detectors_vs_phasenet.csv").set_index("detector")
    tch = ref.loc["RECOVAR 60 s five stages (Balıkesir, 60 ep.)"]
    print(f"\nTeacher on INGV: AUC {tch['AUC']:.4f}, detected at 1% FA {tch['detected at 1% false alarms']:.1%}, "
          f"at 5% FA {tch['detected at 5% false alarms']:.1%}")
    for label, det in (("max probability over the 60 s trace", p[:, pad:pad + n].max(1)),
                       ("probability at the trace's last sample", p[:, pad + n - 1])):
        f, t, _ = roc_curve(y, det)
        print(f"Student, {label}: AUC {roc_auc_score(y, det):.4f}, detected at 1% FA {np.interp(0.01, f, t):.1%}, "
              f"at 5% FA {np.interp(0.05, f, t):.1%}")
    print(f"Median probability before P (eq traces, trace start..P-1 s): "
          f"{np.median([p[i, pad:pad + max(int(meta.p_arrival_sample[i]) - 100, 1)].mean() for i in np.flatnonzero(y)]):.3f}; "
          f"on noise traces: {np.median(p[~y, pad:pad + n].mean(1)):.3f}")

    eq = np.flatnonzero(y)
    p_abs = meta["p_arrival_sample"].to_numpy()[eq] + pad
    precise = meta["p_uncertainty_s"].to_numpy()[eq] <= 0.1
    pn = np.load(RESULTS / "phasenet_instance.npz")["p"]
    for tag, win in (("7s", 7.0), ("30s", 30.0)):
        prev = pd.read_csv(RESULTS / f"picker_comparison_likelihood_{tag}_per_trace.csv")
        prev = prev.set_index("trace_name").loc[meta["trace_name"].to_numpy()[eq]].reset_index()
        i0 = pad + np.round(prev["window_start_s"].to_numpy() * SR).astype(int)    # padded-array coordinates
        i1 = i0 + int(win * SR)
        out = np.array([picks_from_logodds(L[eq[j]], i0[j], i1[j]) for j in range(len(eq))], dtype=float)
        res = {"student: step fit on log-odds": (out[:, 2] - p_abs) / SR,
               "student: cusum (last minimum of log-odds before its maximum)": (out[:, 0] - p_abs) / SR,
               "student: steepest rise of log-odds": (out[:, 1] - p_abs) / SR,
               "phasenet_instance_argmax": (np.array([i0[j] + np.argmax(pn[eq[j], i0[j]:i1[j]]) for j in range(len(eq))]) - p_abs) / SR}
        for k in ("aic_z", "loglik_z", "loglik_z_scale8"):
            res[k] = prev[f"residual_{k}_s"].to_numpy()
        table = pd.DataFrame([{"picker": k, **{f"all_{a}": b for a, b in stats(r).items()},
                               **{f"precise_{a}": b for a, b in stats(r[precise]).items()}} for k, r in res.items()])
        table.to_csv(RESULTS / f"picker_comparison_student_{name}_{tag}.csv", index=False)
        cols = ["picker", "all_within_0.1s", "all_within_0.2s", "all_within_0.5s", "all_early_gt_0.5s",
                "all_late_gt_0.5s", "all_median_within_0.5s", "precise_within_0.1s", "precise_within_0.5s"]
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
        print(f"\nPicking, {tag} windows (compare_pickers'), {len(eq)} eq traces, {precise.sum()} with ±0.1 s picks")
        print(table[cols].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=["highpass", "raw"], default="highpass")
    parser.add_argument("--arch", choices=["fullpast", "local"], default="fullpast")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--evaluate", action="store_true", help="only evaluate a trained student")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the training data")
    args = parser.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    if args.evaluate:
        model = build_student(args.arch)
        model.load_weights(str(student_path(args.input, args.arch)))
    else:
        if args.rebuild or not data_paths(args.input)[1].exists():
            build_dataset(args.input)
        model = train(args.input, args.epochs, args.arch)
    evaluate(model, args.input, args.arch)


if __name__ == "__main__":
    main()
