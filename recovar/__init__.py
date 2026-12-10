from .representation_learning_models import (RepresentationLearningMultipleAutoencoder,
                                              RepresentationLearningMultipleAutoencoder60s,
                                              RepresentationLearningMultipleAutoencoder60sFiveStage,
                                              transfer_weights)

from .classification import earthquake_score, cross_covariance

from .config import BATCH_SIZE

from .utils import demean, l2_distance, l2_normalize

from .layers import (
    AddNoise,
    NormalizeStd,
    Padding,
    Upsample,
    UpsampleNoactivation,
    Downsample,
    ResIdentity,
)

__all__ = [
    # Representation Learning Model
    'RepresentationLearningMultipleAutoencoder',
    'RepresentationLearningMultipleAutoencoder60s',
    'RepresentationLearningMultipleAutoencoder60sFiveStage',
    'transfer_weights',

    # Classification
    'earthquake_score',

    # Configuration Constants
    'BATCH_SIZE',

    # Version Information
    '__version__',
]

__version__ = '0.1.0'
