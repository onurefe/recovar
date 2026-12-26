"""
Trains RECOVAR on the unlabeled Alaska OBS pieces (build_obs_alaska, dataset OBS_ALASKA): 100 Hz,
so the model's 3000 samples are 30 s and each of its 94 latent steps 0.32 s. RECOVAR's standard
1-20 Hz band unless --freqmin/--freqmax say otherwise; no label or pick is read.

--recon-weights kl_global / kl_local / kllog_local: the reconstruction error weighted per sample by the KL
statistic (kllog: log(1 + statistic))
(obs_kl_weights; build it for the same band first).
--inputs cmi: train on the 10-channel CMI of the OBS student instead of the waveform (obs_cmi_inputs; build it
for the same band's cache first, --freqmin 5).
--align-top-k k: the top-k alignment loss; --align-kernel K: the convolutional alignment head
(see rutford_train). Outputs go to data/recovar_runs/ through the workstation
settings file.

    python -m experiment_scripts.obs.obs_train [--align-top-k 4 --align-kernel 9] [--freqmin 5] [--epochs 20] [--recon-weights kl_global]
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))

from train_test_environment.detector import RunConfig, DataConfig, run  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="OBS_ALASKA")
    parser.add_argument("--align-top-k", type=int, default=None)
    parser.add_argument("--align-kernel", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freqmin", type=float, default=1.0)
    parser.add_argument("--freqmax", type=float, default=20.0)
    parser.add_argument("--recon-weights", default=None, help="kl_global, kl_local or kllog_local (build experiment_scripts.obs.obs_kl_weights first)")
    parser.add_argument("--inputs", default=None, help="cmi: the student's CMI channels (build experiment_scripts.obs.obs_cmi_inputs first)")
    args = parser.parse_args()
    data = DataConfig(freqmin=args.freqmin, freqmax=args.freqmax)
    cfg = RunConfig(dataset=args.dataset, epochs=args.epochs, data=data, alignment_top_k=args.align_top_k,
                    alignment_kernel=args.align_kernel, recon_weights=args.recon_weights,
                    inputs=args.inputs, channels=10 if args.inputs == "cmi" else 3)
    print(cfg.name, flush=True)
    run([cfg], folds=[0], action="train")
