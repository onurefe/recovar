"""
Member agreement at shallow encoder stages, as a characteristic function for picking.

RECOVAR's alignment maps see the encoder outputs through tf.stop_gradient, so they never
shape the encoders. New maps can therefore be fitted on top of a trained ensemble with the
encoders frozen. Here, for the 60 s five-stage model trained on Balıkesir:

  Heads:      for each encoder stage and each member, a linear map (C x C) followed by a
              batch normalization without centre or scale, as for the latent, trained with
              the ensemble's own distance loss (pairwise distance after demeaning and
              normalizing each channel over time) on the cached Balıkesir windows.
              Stages (step, channels): down_1 (0.02 s, 8), down_2 (0.04 s, 16),
              down_3 (0.08 s, 32), down_4 (0.16 s, 64), latent (0.32 s, 64). Refitting the
              latent maps checks the procedure against the model's own maps.
  Agreement:  per step, the zero-lag covariance of the aligned features (demeaned over the
              60 s window), averaged over member pairs and channels. Also the five members'
              semblance (energy of their sum over five times their summed energies:
              0.2 = unrelated, 1 = identical).
  Evaluation: INGV 2023. Detection: ROC AUC of the window-mean agreement per stage.
              Picking: AIC on the agreement curve (the same aic_pick used on waveforms) in
              exactly the 7 s and 30 s windows of compare_pickers, against AIC on Z, the
              multi-scale likelihood picker and PhaseNet INSTANCE (argmax of P probability
              in the window).

    python -m aic_coupling.multiscale_agreement            # fit heads if missing, then evaluate
    python -m aic_coupling.multiscale_agreement --refit    # fit the heads again
"""
import argparse
import time
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .compare_pickers import stats
from .pickers import aic_pick, aic_refine, recovar_preprocess
from .train_60s import BATCH, DATA, LR, MODELS, SEED, SR, W60, build_model, build_windows

STAGES = ("down_1", "down_2", "down_3", "down_4", "latent")
CHANNELS = (8, 16, 32, 64, 64)
STEP = (2, 4, 8, 16, 32)                 # samples per step
OFFSET = (0, 0, -8, -8, -8)              # centre of step k = OFFSET + k * STEP (five-stage block, MIDDLE_PAD 2)
N_MEMBERS = 5
EPOCHS = 8
HEADS = MODELS / "multiscale_heads_five_stage.npz"
WEIGHTS = MODELS / "recovar60s_five_stage_balikesir_scratch.h5"
RESULTS = Path(__file__).resolve().parent / "results" / "ingv2023_150ev"
PROFILES = RESULTS / "multiscale_agreement_profiles.npz"


def load_model():
    model = build_model("60s_five_stage")
    model.load_weights(str(WEIGHTS))
    return model


def stage_features(model, x):
    """[member][stage] encoder outputs (batch, steps, channels), in inference mode."""
    import tensorflow as tf
    x = model.normalize2(model.normalize1(tf.cast(x, tf.float32)))
    out = []
    for blk in (model.autoencoder1, model.autoencoder2, model.autoencoder3, model.autoencoder4, model.autoencoder5):
        f1 = blk.down1(x, training=False)
        f2 = blk.down2(f1, training=False)
        f3 = blk.down3(blk.pad1(f2), training=False)
        f4 = blk.down4(f3, training=False)
        h = blk.down5(f4, training=False)
        for r in (blk.resid1, blk.resid2, blk.resid3, blk.resid4, blk.resid5):
            h = r(h, training=False)
        out.append([f1, f2, f3, f4, h])
    return out


def make_heads():
    import tensorflow as tf

    class Heads(tf.Module):
        def __init__(self):
            super().__init__(name="multiscale_heads")
            init = tf.keras.initializers.GlorotNormal(seed=SEED)
            self.maps = [[tf.Variable(init((c, c)), name=f"map_{s}_{m}") for m in range(N_MEMBERS)]
                         for s, c in zip(STAGES, CHANNELS)]
            self.bns = [[tf.keras.layers.BatchNormalization(center=False, scale=False) for _ in range(N_MEMBERS)]
                        for _ in STAGES]
            for s, c in enumerate(CHANNELS):          # build the batch normalizations
                for bn in self.bns[s]:
                    bn.build((None, None, c))

        def aligned(self, feats, s, training):
            """(batch, members, steps, channels) aligned features at stage s."""
            return tf.stack([self.bns[s][m](tf.einsum("btc,dc->btd", feats[m][s], self.maps[s][m]), training=training)
                             for m in range(N_MEMBERS)], axis=1)

        def variables_in_order(self):
            return [v for row in self.maps for v in row] + [v for row in self.bns for bn in row for v in bn.weights]

    return Heads()


def distance_loss(a):
    """The ensemble's distance loss on (batch, members, steps, channels)."""
    import tensorflow as tf
    a = a - tf.reduce_mean(a, axis=2, keepdims=True)
    a = a / (1e-27 + tf.sqrt(tf.reduce_mean(tf.square(a), axis=2, keepdims=True)))
    d = [tf.reduce_mean(tf.sqrt(tf.reduce_mean(tf.square(a[:, i] - a[:, j]), axis=[1, 2])))
         for i, j in combinations(range(N_MEMBERS), 2)]
    return tf.add_n(d) / len(d)


def save_heads(heads, path=HEADS):
    np.savez(path, *[v.numpy() for v in heads.variables_in_order()])


def load_heads(path=HEADS):
    heads = make_heads()
    saved = np.load(path)
    for k, v in enumerate(heads.variables_in_order()):
        v.assign(saved[f"arr_{k}"])
    return heads


def fit_heads(model, epochs=EPOCHS):
    import tensorflow as tf
    windows = build_windows()
    heads = make_heads()
    trainable = [v for row in heads.maps for v in row]
    opt = tf.keras.optimizers.Adam(LR, beta_1=0.99)

    @tf.function
    def train_step(x):
        feats = stage_features(model, x)
        with tf.GradientTape() as tape:
            losses = [distance_loss(heads.aligned(feats, s, True)) for s in range(len(STAGES))]
            total = tf.add_n(losses)
        opt.apply_gradients(zip(tape.gradient(total, trainable), trainable))
        return tf.stack(losses)

    @tf.function
    def val_step(x):
        feats = stage_features(model, x)
        return tf.stack([distance_loss(heads.aligned(feats, s, False)) for s in range(len(STAGES))])

    def batches(arr, shuffle):
        order = np.random.default_rng().permutation(len(arr)) if shuffle else np.arange(len(arr))
        for k in range(0, (len(arr) // BATCH) * BATCH, BATCH):
            yield tf.constant(np.ascontiguousarray(arr[np.sort(order[k:k + BATCH])]))

    @tf.function
    def own_val_step(x):                     # the model's own (jointly trained) latent maps
        feats = stage_features(model, x)
        return distance_loss(tf.stack([getattr(model, f"bn{m + 1}")(
            tf.einsum("btc,dc->btd", feats[m][4], getattr(model, f"linear{m + 1}")), training=False)
            for m in range(N_MEMBERS)], axis=1))

    own = np.mean([own_val_step(x).numpy() for x in batches(windows["val"], False)])
    print(f"validation distance loss of the model's own latent maps: {own:.4f}", flush=True)
    best, log = np.inf, []
    for epoch in range(epochs):
        t = time.time()
        tr = np.mean([train_step(x).numpy() for x in batches(windows["train"], True)], axis=0)
        va = np.mean([val_step(x).numpy() for x in batches(windows["val"], False)], axis=0)
        log.append({"epoch": epoch + 1, **{f"train_{s}": v for s, v in zip(STAGES, tr)},
                    **{f"val_{s}": v for s, v in zip(STAGES, va)}})
        print(f"epoch {epoch + 1}: val " + "  ".join(f"{s} {v:.4f}" for s, v in zip(STAGES, va))
              + f"  ({time.time() - t:.0f} s)", flush=True)
        if va.sum() < best:
            best = va.sum()
            save_heads(heads)
    pd.DataFrame(log).to_csv(MODELS / "multiscale_heads_five_stage_history.csv", index=False)
    return load_heads()


def agreement(a):
    """a (batch, members, steps, channels) -> zero-lag agreement, semblance numerator, denominator (batch, steps)."""
    x = a - a.mean(axis=2, keepdims=True)
    s, e = x.sum(axis=1), (x ** 2).sum(axis=1)
    n_pairs = N_MEMBERS * (N_MEMBERS - 1) / 2
    q = ((s ** 2) - e).sum(-1) / 2 / n_pairs / a.shape[-1]
    return q, (s ** 2).sum(-1), N_MEMBERS * e.sum(-1)


def compute_profiles(model, heads, path=PROFILES):
    import tensorflow as tf
    prefix = DATA / "ingv2023_150ev"
    with h5py.File(str(prefix) + ".hdf5", "r") as f:
        x = f["waveforms"][()]
        pad = int(f.attrs["pad_samples"])

    @tf.function
    def run(w):
        feats = stage_features(model, w)
        out = [heads.aligned(feats, s, False) for s in range(len(STAGES))]
        own = tf.stack([getattr(model, f"bn{m + 1}")(tf.einsum("btc,dc->btd", feats[m][4], getattr(model, f"linear{m + 1}")),
                                                     training=False) for m in range(N_MEMBERS)], axis=1)
        return out + [own]

    names = list(STAGES) + ["latent_trained_maps"]
    acc = {f"{k}_{n}": [] for n in names for k in ("q", "num", "den")}
    for b in range(0, len(x), 32):
        w = np.concatenate([recovar_preprocess(xi, [pad], SR, window=W60) for xi in x[b:b + 32]])
        for n, a in zip(names, run(tf.constant(w))):
            for k, v in zip(("q", "num", "den"), agreement(a.numpy())):
                acc[f"{k}_{n}"].append(v.astype(np.float32))
        print(f"profiles: {b + len(x[b:b + 32])}/{len(x)}", end="\r", flush=True)
    print()
    out = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez(path, **out)
    return out


def on_samples(q, s, n=W60):
    """Agreement at stage s, interpolated to every sample of the 60 s trace."""
    centres = OFFSET[s] + STEP[s] * np.arange(q.shape[-1])
    return np.interp(np.arange(n), centres, q)


def evaluate(prof, out_dir=RESULTS):
    """Tables go to out_dir; inputs (PhaseNet, compare_pickers windows) are read from RESULTS."""
    from sklearn.metrics import roc_auc_score, roc_curve
    prefix = DATA / "ingv2023_150ev"
    meta = pd.read_csv(str(prefix) + ".csv")
    y = (meta["label"] == "eq").to_numpy()
    pad, n = 1000, W60
    names = list(STAGES) + ["latent_trained_maps"]

    rows = []
    for k, nm in enumerate(names):
        s = prof[f"q_{nm}"].mean(-1)
        f, t, _ = roc_curve(y, s)
        sem = prof[f"num_{nm}"].sum(-1) / prof[f"den_{nm}"].sum(-1)
        rows.append({"stage": nm, "AUC (window-mean agreement)": roc_auc_score(y, s),
                     "detected at 1% FA": np.interp(0.01, f, t), "detected at 5% FA": np.interp(0.05, f, t),
                     "semblance, noise median": np.median(sem[~y]), "semblance, eq median": np.median(sem[y])})
    det = pd.DataFrame(rows)
    det.to_csv(out_dir / "multiscale_agreement_detection.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nDetection per stage (INGV 2023):")
    print(det.round(4).to_string(index=False))

    eq = np.flatnonzero(y)
    pn = np.load(RESULTS / "phasenet_instance.npz")["p"]
    p_abs = meta["p_arrival_sample"].to_numpy()[eq] + pad
    precise = meta["p_uncertainty_s"].to_numpy()[eq] <= 0.1
    cf = {nm: np.stack([on_samples(prof[f"q_{nm}"][i], STAGES.index(nm) if nm in STAGES else 4) for i in eq])
          for nm in names}

    for tag, win in (("7s", 7.0), ("30s", 30.0)):
        prev = pd.read_csv(RESULTS / f"picker_comparison_likelihood_{tag}_per_trace.csv")
        prev = prev.set_index("trace_name").loc[meta["trace_name"].to_numpy()[eq]].reset_index()
        i0 = np.round(prev["window_start_s"].to_numpy() * SR).astype(int)           # trace coordinates
        i1 = i0 + int(win * SR)
        a0, a1 = np.clip(i0, 0, n), np.clip(i1, 0, n)
        picks = {}
        for nm in names:
            picks[f"aic_on_agreement_{nm}"] = np.array([aic_pick(cf[nm][j], a0[j], a1[j]) or np.nan for j in range(len(eq))])
        # coarse to fine: down_4, then down_3, down_2, down_1, each searched within two coarser steps
        pk = picks["aic_on_agreement_down_4"].copy()
        for s in (3, 2, 1, 0):
            hw = 2 * STEP[s + 1]
            pk = np.array([aic_refine(cf[STAGES[s]][j], a0[j], a1[j], pk[j], hw) if np.isfinite(pk[j]) else np.nan
                           for j in range(len(eq))], dtype=float)
        picks["aic_on_agreement_coarse_to_fine"] = pk
        stdz = lambda v, j: (v[a0[j]:a1[j]] - v[a0[j]:a1[j]].mean()) / (v[a0[j]:a1[j]].std() + 1e-12)
        picks["aic_on_agreement_mean_of_stages_1-4"] = np.array([
            a0[j] + aic_pick(np.mean([stdz(cf[STAGES[s]][j], j) for s in range(4)], axis=0), 0, a1[j] - a0[j])
            for j in range(len(eq))], dtype=float)
        picks["phasenet_instance_argmax"] = np.array([a0[j] + np.argmax(pn[eq[j], pad + a0[j]:pad + a1[j]])
                                                      for j in range(len(eq))], dtype=float)
        res = {k: (v + pad - p_abs) / SR for k, v in picks.items()}
        for k in ("aic_z", "loglik_z", "loglik_z_scale8"):
            res[k] = prev[f"residual_{k}_s"].to_numpy()
        table = pd.DataFrame([{"picker": k, **{f"all_{a}": b for a, b in stats(r).items()},
                               **{f"precise_{a}": b for a, b in stats(r[precise]).items()}} for k, r in res.items()])
        table.to_csv(out_dir / f"picker_comparison_agreement_{tag}.csv", index=False)
        per = prev[["trace_name", "window_start_s"]].copy()
        for k, r in res.items():
            per[f"residual_{k}_s"] = r
        per.to_csv(out_dir / f"picker_comparison_agreement_{tag}_per_trace.csv", index=False)
        clipped = int(((i0 < 0) | (i1 > n)).sum())
        cols = ["picker", "all_within_0.1s", "all_within_0.2s", "all_within_0.5s", "all_early_gt_0.5s",
                "all_late_gt_0.5s", "all_median_within_0.5s", "precise_within_0.1s", "precise_within_0.5s"]
        print(f"\nPicking, {tag} windows (compare_pickers'), {len(eq)} eq traces, {precise.sum()} with ±0.1 s picks"
              + (f"; {clipped} windows clipped to the 60 s trace" if clipped else ""))
        print(table[cols].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true", help="fit the heads again")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--profiles", action="store_true", help="recompute the INGV profiles")
    args = parser.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    model = load_model()
    heads = fit_heads(model, args.epochs) if args.refit or not HEADS.exists() else load_heads()
    prof = compute_profiles(model, heads) if args.refit or args.profiles or not PROFILES.exists() else dict(np.load(PROFILES))
    evaluate(prof)


if __name__ == "__main__":
    main()
