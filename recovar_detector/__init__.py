"""
The RECOVAR detector: one label-free model that tells whether a waveform window holds an earthquake.

    from recovar_detector import RecovarDetector

    detector = RecovarDetector()
    detector.load_weights("models/representation_cross_covariances.h5")
    scores = detector.score(windows)          # (n, 3000, 3) -> (n,)
"""
from .agreement import agreement_score, per_step_agreement
from .autoencoder import ARCHITECTURES
from .config import BATCH_SIZE
from .model import AlignmentHead, RecovarDetector

__all__ = ["RecovarDetector", "AlignmentHead", "ARCHITECTURES", "agreement_score", "per_step_agreement",
           "BATCH_SIZE", "__version__"]

__version__ = "0.2.0"
