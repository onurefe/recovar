"""
The RECOVAR picker (in progress): where in a trace the onset is, without labels. Two ideas: the KL statistic and the CMI
of a causal student.

  model              the causal student: one trunk, two forecasts per time scale, their losses, KL and CMI
  inputs             its causal input
  spectrum_targets   what it learns to forecast: the covariance spectrum of the next 10 s, or
  kl_targets         the strongest KL statistic of the next second
  classical          classical onset pickers (AIC, likelihood, KL), the baselines
"""
import os

# The pickers invert thousands of tiny (1x1 to 8x8) matrices. Multithreaded BLAS only adds
# overhead to that, and under load it made picking hundreds of times slower, so BLAS runs on
# one thread unless the environment says otherwise. Must happen before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
