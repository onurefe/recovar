"""Tests of RECOVAR coupled with onset pickers (AIC and its multi-scale likelihood extension)."""
import os

# The pickers invert thousands of tiny (1x1 to 8x8) matrices. Multithreaded BLAS only adds
# overhead to that, and under load it made picking hundreds of times slower, so BLAS runs on
# one thread unless the environment says otherwise. Must happen before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
