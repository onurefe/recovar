"""
Experiment scripts and notebooks. Run the scripts from the top of the repository as modules:

    python -m experiment_scripts.paper_experiments [all|train|evaluate] [--gpus 0,1,2,3]

obs/, rutford/, balikesir/ and ingv/ hold the experiments on those data sets, label_checks what they share.
"""
import recovar_picker  # noqa: F401  (keeps BLAS on one thread; must come before numpy)
