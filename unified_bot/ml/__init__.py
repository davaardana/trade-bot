"""Machine Learning Alpha, Dual-Side Triple-Barrier, Platt Calibration, and Meta-Labeling."""

from unified_bot.ml.labeling import (
    PurgedWalkForwardCV,
    TripleBarrierConfig,
    TripleBarrierLabeler,
    compute_time_decay_weights,
    label_dual_side,
)
from unified_bot.ml.models import (
    DualSideEnsembleModel,
    EnsembleAlphaModel,
    ExpectedRModel,
    GradientBoostedStumps,
    HybridCalibrator,
    MetaLabelingFilter,
    MLAlphaModel,
    MLPAlphaModel,
    PlattCalibrator,
    TabularAlphaModel,
    optimize_confidence_threshold,
    select_top_features,
)

__all__ = [
    "DualSideEnsembleModel",
    "EnsembleAlphaModel",
    "ExpectedRModel",
    "GradientBoostedStumps",
    "HybridCalibrator",
    "MLAlphaModel",
    "MLPAlphaModel",
    "MetaLabelingFilter",
    "PlattCalibrator",
    "PurgedWalkForwardCV",
    "TabularAlphaModel",
    "TripleBarrierConfig",
    "TripleBarrierLabeler",
    "compute_time_decay_weights",
    "label_dual_side",
    "optimize_confidence_threshold",
    "select_top_features",
]
