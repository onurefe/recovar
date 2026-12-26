"""
Trains RECOVAR on the unlabeled Rutford windows (build_rutford_training): 1000 Hz, so the
model's 3000 samples are 3 s and each of its 94 latent steps about 32 ms. The band reaches the
Nyquist frequency, as in experiment_scripts/rutford_experiments.py. Standard training on every
window; no label is read.

--align-top-k k trains with the top-k alignment loss (the mean of the k best-agreeing latent
steps instead of the whole-window correlation; see recovar_detector.RecovarDetector).

Outputs go to data/recovar_runs/ through the workstation settings file, so the
tracked settings.json (another machine's paths) stays untouched.

--batch-multiplier m --keep-top-batches k: dilation (dynamic) training, each step scores m batches and
trains on the top-scoring share, shrinking linearly from all of them to k batches' worth.

--align-kernel K: each member's alignment map is a linear convolution over K latent steps instead
of the pointwise 64x64 map. --model 60s_five_stage: the 6000-sample (6 s) ensemble, 188 latent
steps of 32 ms; it needs traces of more than 6 s (RUTFORD_STALTA_8S). --channels 9: three stations
side by side (RUTFORD_STALTA_3STA).

    python -m experiment_scripts.rutford.rutford_train [--align-top-k 4] [--align-kernel 9] [--model 60s_five_stage]
        [--epochs 20] [--batch-multiplier 10 --keep-top-batches 1]
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))

from train_test_environment.detector import RunConfig, DataConfig, run  # noqa: E402
from train_test_environment.detector.config import MODEL_WINDOWS  # noqa: E402

DATA = DataConfig(freqmin=1.0, freqmax=500.0, pick_ensuring_margin=0.5)
RUN = RunConfig(dataset="RUTFORD_CONTINUOUS", epochs=20, data=DATA)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--align-top-k", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dataset", default="RUTFORD_CONTINUOUS", help="or RUTFORD_STALTA (build_rutford_stalta_training)")
    parser.add_argument("--batch-multiplier", type=int, default=1)
    parser.add_argument("--keep-top-batches", type=float, default=1)
    parser.add_argument("--align-kernel", type=int, default=1)
    parser.add_argument("--model", default="30s", choices=sorted(MODEL_WINDOWS))
    parser.add_argument("--channels", type=int, default=3)
    args = parser.parse_args()
    data = DataConfig(freqmin=1.0, freqmax=500.0, pick_ensuring_margin=0.5, window=MODEL_WINDOWS[args.model])
    cfg = RunConfig(dataset=args.dataset, epochs=args.epochs, data=data, alignment_top_k=args.align_top_k,
                    batch_multiplier=args.batch_multiplier, keep_top_batches=args.keep_top_batches,
                    alignment_kernel=args.align_kernel, model=args.model, channels=args.channels)
    print(cfg.name, flush=True)
    run([cfg], folds=[0], action="train")
