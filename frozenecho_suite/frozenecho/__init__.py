"""FrozenEcho experimental suite."""

from .core import (
    FrozenEchoConfig,
    FrozenEchoScorer,
    OfflineAnchorState,
    SceneDiagnostics,
    StreamingAnchorBuilder,
    mid_rank_normalize,
    minmax_normalize,
    safe_cosine,
)
from .baselines import (
    score_echoood_transplanted,
    score_feature_density,
    score_output_baselines,
)
from .metrics import (
    KITTI360_TAIL_CLASSES,
    SEMKITTI_TAIL_CLASSES,
    compute_auprc_vectorized,
    compute_auroc_and_fpr95,
    compute_closed_set_ssc,
    compute_occupancy_recall,
    dilate_ood_target,
    holm_bonferroni,
    paired_scene_bootstrap,
)

__all__ = [
    "FrozenEchoConfig",
    "FrozenEchoScorer",
    "OfflineAnchorState",
    "SceneDiagnostics",
    "StreamingAnchorBuilder",
    "mid_rank_normalize",
    "minmax_normalize",
    "safe_cosine",
    "score_output_baselines",
    "score_feature_density",
    "score_echoood_transplanted",
    "dilate_ood_target",
    "compute_auprc_vectorized",
    "compute_auroc_and_fpr95",
    "compute_occupancy_recall",
    "compute_closed_set_ssc",
    "paired_scene_bootstrap",
    "holm_bonferroni",
    "SEMKITTI_TAIL_CLASSES",
    "KITTI360_TAIL_CLASSES",
]
