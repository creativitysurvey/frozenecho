"""Complete ablation, factorial disentanglement, sensitivity, and failure-strata suite.

Covers:
  - Table V / Fig. 4 : 2x2 factorial (E_scr, E_rep, I_int) on full, common support, and tail classes
  - Table VI / Fig. 5: LOO vs inclusive local prototypes + empirical Delta_i vs ||T_i||_2
  - Table VII / Fig. 6: Compactness w_k in {kappa_k, kappa_hat_k, 1} + gate g_k + nominal exceedance
  - Table VIII / Fig. 7: Active cue set C, rank vs min-max, max vs mean, single-voxel outlier test, alarm budget
  - Fig. 8            : Sensitivity sweeps tau_conf in {0.2, 0.4, 0.5, 0.6, 0.8}, n_min in {2, 5, 10, 20}
  - Fig. 9            : Occupancy-ceiling decomposition + volume tertile & ego-range strata
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import torch

from .core import FrozenEchoConfig, FrozenEchoScorer, OfflineAnchorState
from .metrics import (
    compute_auprc_vectorized,
    compute_auroc_and_fpr95,
    compute_occupancy_recall,
    dilate_ood_target,
    paired_scene_bootstrap,
)


def compute_factorial_effects(
    frz_eo: Sequence[float],
    frz_fe: Sequence[float],
    ret_eo: Sequence[float],
    ret_fe: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute E_scr, E_rep, I_int (Eq. V.1) with 95% paired scene-bootstrap CI."""
    a = np.asarray(frz_eo, dtype=np.float64)
    b = np.asarray(frz_fe, dtype=np.float64)
    c = np.asarray(ret_eo, dtype=np.float64)
    d = np.asarray(ret_fe, dtype=np.float64)

    delta_frz = b - a
    delta_ret = d - c
    e_scr = 0.5 * (delta_frz + delta_ret)
    e_rep = 0.5 * ((c - a) + (d - b))
    i_int = delta_ret - delta_frz

    return {
        "E_scr": paired_scene_bootstrap(e_scr, n_resamples=n_resamples, seed=seed),
        "E_rep": paired_scene_bootstrap(e_rep, n_resamples=n_resamples, seed=seed),
        "I_int": paired_scene_bootstrap(i_int, n_resamples=n_resamples, seed=seed),
        "delta_scr_frz": paired_scene_bootstrap(delta_frz, n_resamples=n_resamples, seed=seed),
        "delta_scr_ret": paired_scene_bootstrap(delta_ret, n_resamples=n_resamples, seed=seed),
    }


def eval_ablation_configs_on_scene(
    features: torch.Tensor,
    logits: torch.Tensor,
    target: torch.Tensor,
    anchor_state: OfflineAnchorState,
    tail_classes: Sequence[int],
) -> Dict[str, Dict[str, float]]:
    """Evaluate all Table VI, VII, VIII, and Fig. 8 configurations on one scene."""
    configs: Dict[str, FrozenEchoConfig] = {
        # Default (Table III)
        "default": FrozenEchoConfig(),
        # Table VI: LOO vs inclusive
        "loo_local_only": FrozenEchoConfig(active_cues=("lp",), local_ref="loo"),
        "inc_local_only": FrozenEchoConfig(active_cues=("lp",), local_ref="inclusive"),
        "inc_fused": FrozenEchoConfig(local_ref="inclusive"),
        # Table VII: compactness & gating
        "w_rel": FrozenEchoConfig(weighting_mode="rel"),
        "w_const_gated": FrozenEchoConfig(weighting_mode="const", use_gate=True),
        "w_const_ungated": FrozenEchoConfig(weighting_mode="const", use_gate=False),
        # Table VIII: cues, norm, fusion
        "wo_lg": FrozenEchoConfig(active_cues=("lp", "gp")),
        "wo_lp": FrozenEchoConfig(active_cues=("lg", "gp")),
        "wo_gp": FrozenEchoConfig(active_cues=("lg", "lp")),
        "only_lg": FrozenEchoConfig(active_cues=("lg",)),
        "only_gp": FrozenEchoConfig(active_cues=("gp",)),
        "minmax_max": FrozenEchoConfig(cue_norm="minmax", fusion="max"),
        "rank_mean": FrozenEchoConfig(cue_norm="rank", fusion="mean"),
        "minmax_mean": FrozenEchoConfig(cue_norm="minmax", fusion="mean"),
        # Fig. 8a: tau_conf sweep
        "tau_0.2": FrozenEchoConfig(tau_conf=0.2),
        "tau_0.4": FrozenEchoConfig(tau_conf=0.4),
        "tau_0.6": FrozenEchoConfig(tau_conf=0.6),
        "tau_0.8": FrozenEchoConfig(tau_conf=0.8),
        # Fig. 8b: n_min sweep
        "nmin_5": FrozenEchoConfig(n_min=5),
        "nmin_10": FrozenEchoConfig(n_min=10),
        "nmin_20": FrozenEchoConfig(n_min=20),
    }

    dil4, orig, add4 = dilate_ood_target(target, 4)
    dil5, _, add5 = dilate_ood_target(target, 5)
    dil6, _, add6 = dilate_ood_target(target, 6)
    valid_orig = orig != 255
    y_hat_np = logits.argmax(dim=-1).cpu().numpy()
    tail_mask = np.isin(y_hat_np, list(tail_classes))

    results: Dict[str, Dict[str, float]] = {}
    for name, cfg in configs.items():
        scorer = FrozenEchoScorer(anchor_state, cfg)
        s_map, _ = scorer.score_scene(features, logits)
        s_np = s_map.cpu().numpy()
        auroc, fpr95 = compute_auroc_and_fpr95(s_np[valid_orig], orig[valid_orig])
        m = {
            "AuPRC_0.8": 100.0 * compute_auprc_vectorized(dil4[dil4 != 255], s_np[dil4 != 255], add4)[0],
            "AuPRC_1.0": 100.0 * compute_auprc_vectorized(dil5[dil5 != 255], s_np[dil5 != 255], add5)[0],
            "AuPRC_1.2": 100.0 * compute_auprc_vectorized(dil6[dil6 != 255], s_np[dil6 != 255], add6)[0],
            "AuROC": 100.0 * auroc,
            "FPR95": 100.0 * fpr95,
        }
        v_tail = (dil5 != 255) & tail_mask
        if np.sum(dil5[v_tail] == 1) > 0:
            m["AuPRC_tail_1.0"] = 100.0 * compute_auprc_vectorized(dil5[v_tail], s_np[v_tail], 0)[0]
        else:
            m["AuPRC_tail_1.0"] = float("nan")
        results[name] = m
    return results


def compute_ego_range_strata(
    scores: np.ndarray,
    dil_gt: np.ndarray,
    orig_gt: np.ndarray,
    y_hat: np.ndarray,
    voxel_size: float = 0.2,
    vox_origin: Tuple[float, float, float] = (0.0, -25.6, -2.0),
) -> Dict[str, Dict[str, float]]:
    """Stratified AuPRC_1.0 and OR by ego-vehicle range bins (0-20m, 20-35m, >35m)."""
    h, w, z = scores.shape
    xs = vox_origin[0] + (np.arange(h) + 0.5) * voxel_size
    ys = vox_origin[1] + (np.arange(w) + 0.5) * voxel_size
    dist_xy = np.sqrt(xs[:, None] ** 2 + ys[None, :] ** 2)[:, :, None]
    dist_grid = np.broadcast_to(dist_xy, (h, w, z))

    bins = {
        "0_20m": dist_grid < 20.0,
        "20_35m": (dist_grid >= 20.0) & (dist_grid < 35.0),
        "gt_35m": dist_grid >= 35.0,
    }
    out: Dict[str, Dict[str, float]] = {}
    for bname, bmask in bins.items():
        v = bmask & (dil_gt != 255)
        n_pos = int(np.sum(orig_gt[bmask] == 1))
        if n_pos == 0:
            out[bname] = {"AuPRC_1.0": float("nan"), "OR": float("nan"), "n_anom_voxels": 0}
            continue
        aupr, _ = compute_auprc_vectorized(dil_gt[v], scores[v], 0)
        or_val = compute_occupancy_recall(y_hat[bmask], orig_gt[bmask])
        out[bname] = {"AuPRC_1.0": 100.0 * aupr, "OR": 100.0 * or_val, "n_anom_voxels": n_pos}
    return out
