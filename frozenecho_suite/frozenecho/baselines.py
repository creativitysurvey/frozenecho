"""All training-free frozen-host OOD baselines from Section V-A.

Includes:
  (i)   Output-space post-hoc scorers: MSP, MaxLogit, Entropy, Energy, GEN, SML
  (ii)  Voxel-independent embedding-space: FeatureDensity (per-class Gaussian NLL)
  (iii) Semantic-Aware Anomaly Score (ASS, OccOoD [4])
  (iv)  Transplanted EchoOOD_frz (offline mean anchors, inclusive local prototypes,
        unit weights, min-max normalisation)
"""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn.functional as F

from .core import OfflineAnchorState, safe_cosine, minmax_normalize


def _apply_empty_zero(scores_flat: torch.Tensor, y_hat: torch.Tensor, orig_shape: torch.Size) -> torch.Tensor:
    """Assign empty voxels (y_hat == 0) strictly below all non-empty voxels."""
    out = scores_flat.clone()
    p_mask = y_hat > 0
    if p_mask.any():
        # Shift non-empty scores to be strictly positive when needed, or set empty to min - 1
        s_min = out[p_mask].min()
        out[~p_mask] = s_min - 1.0
    else:
        out.zero_()
    return out.reshape(orig_shape)


@torch.no_grad()
def score_output_baselines(
    logits: torch.Tensor,
    sml_mean: Optional[torch.Tensor] = None,
    sml_std: Optional[torch.Tensor] = None,
    gen_gamma: float = 0.1,
    gen_m: int = 10,
) -> Dict[str, torch.Tensor]:
    """Compute all 6 output-space baselines + ASS in one pass."""
    orig_shape = logits.shape[:-1]
    k_total = logits.shape[-1]
    l_flat = logits.reshape(-1, k_total).float()
    y_hat = l_flat.argmax(dim=-1)
    probs = F.softmax(l_flat, dim=-1)

    # 1. MSP (1 - max softmax prob)
    max_prob = probs.max(dim=-1).values
    msp = 1.0 - max_prob

    # 2. MaxLogit (-max logit)
    max_logit = l_flat.max(dim=-1).values
    maxlogit = -max_logit

    # 3. Predictive Entropy
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)

    # 4. Energy (-logsumexp)
    energy = -torch.logsumexp(l_flat, dim=-1)

    # 5. GEN (Liu et al., CVPR 2023): sum_{j=1}^M p_(j)^gamma * (1 - p_(j))^gamma
    m = min(gen_m, k_total)
    top_p = torch.topk(probs, k=m, dim=-1).values.clamp(min=1e-12, max=1.0 - 1e-12)
    gen = (top_p.pow(gen_gamma) * (1.0 - top_p).pow(gen_gamma)).sum(dim=-1)

    # 6. Standardized Max Logits (SML, Jung et al., ICCV 2021)
    if sml_mean is not None and sml_std is not None:
        sm = sml_mean.to(logits.device)
        ss = sml_std.to(logits.device).clamp(min=1e-4)
        sml = torch.zeros_like(max_logit)
        p_mask = y_hat > 0
        if p_mask.any():
            cls_idx = y_hat[p_mask] - 1
            sml[p_mask] = -(max_logit[p_mask] - sm[cls_idx]) / ss[cls_idx]
    else:
        sml = maxlogit.clone()

    # 7. ASS (OccOoD [4]: class-conditioned cosine logit distance + entropy)
    ass = torch.zeros_like(entropy)
    p_idx = torch.nonzero(y_hat > 0, as_tuple=False).squeeze(-1)
    if p_idx.numel() > 0:
        l_p = l_flat[p_idx]
        y_p = y_hat[p_idx] - 1
        k_cls = k_total - 1
        y_oh = F.one_hot(y_p, num_classes=k_cls).float()
        l_sum = y_oh.t() @ l_p
        p_cnt = y_oh.sum(dim=0).long()
        mu_k = l_sum / p_cnt.clamp(min=1).float().unsqueeze(-1)
        s_cos = 1.0 - safe_cosine(l_p, mu_k[y_p])
        ass_p = minmax_normalize(s_cos) + minmax_normalize(entropy[p_idx])
        ass[p_idx] = ass_p

    return {
        "msp": _apply_empty_zero(msp, y_hat, orig_shape),
        "maxlogit": _apply_empty_zero(maxlogit, y_hat, orig_shape),
        "entropy": _apply_empty_zero(entropy, y_hat, orig_shape),
        "energy": _apply_empty_zero(energy, y_hat, orig_shape),
        "gen": _apply_empty_zero(gen, y_hat, orig_shape),
        "sml": _apply_empty_zero(sml, y_hat, orig_shape),
        "ass": _apply_empty_zero(ass, y_hat, orig_shape),
    }


@torch.no_grad()
def score_feature_density(
    features: torch.Tensor,
    logits: torch.Tensor,
    feat_mean: torch.Tensor,
    feat_var: torch.Tensor,
    feat_valid: torch.Tensor,
) -> torch.Tensor:
    """Voxel-independent embedding-space feature density baseline [12].

    Computes per-class diagonal Gaussian negative log-likelihood (Mahalanobis^2 + logdet)
    evaluated on frozen voxel features against training-set class densities.
    """
    orig_shape = logits.shape[:-1]
    c = features.shape[-1]
    k_total = logits.shape[-1]
    f_flat = features.reshape(-1, c).float()
    y_hat = logits.reshape(-1, k_total).argmax(dim=-1)

    mu = feat_mean.to(logits.device)
    var = feat_var.to(logits.device).clamp(min=1e-4)
    valid = feat_valid.to(logits.device)
    log_det = var.log().sum(dim=-1)  # [K_cls]

    scores = torch.zeros((f_flat.shape[0],), dtype=torch.float32, device=logits.device)
    p_idx = torch.nonzero(y_hat > 0, as_tuple=False).squeeze(-1)
    if p_idx.numel() > 0:
        x_p = f_flat[p_idx]
        y_p = y_hat[p_idx] - 1
        diff = x_p - mu[y_p]
        nll = 0.5 * ((diff * diff) / var[y_p]).sum(dim=-1) + 0.5 * log_det[y_p]
        nll = torch.where(valid[y_p], nll, torch.zeros_like(nll))
        scores[p_idx] = nll

    return _apply_empty_zero(scores, y_hat, orig_shape)


@torch.no_grad()
def score_echoood_transplanted(
    features: torch.Tensor,
    logits: torch.Tensor,
    global_prototypes: torch.Tensor,
    global_valid: Optional[torch.Tensor] = None,
    vis_threshold: float = 0.9,
) -> torch.Tensor:
    """Plain EchoOOD [8] matching ProOOD/projects/.../dense_heads/proood.py exactly.

    - Global cue: 1 - cos(feat, global_proto), min-max normalised over scene.
    - Local cue: inclusive mean of confident voxels (1 - gap < vis_threshold),
      1 - cos(feat, local_proto), per-class min-max normalised.
    - Logit cue: 1 - cos(logit, class_mean_logit), min-max normalised.
    - Max fusion across the 3 cues; empty voxels set to min_ood_score.
    """
    orig_shape = logits.shape[:-1]
    c = features.shape[-1]
    k_total = logits.shape[-1]
    k_cls = k_total - 1
    device = logits.device

    f_flat = features.reshape(-1, c).float()
    l_flat = logits.reshape(-1, k_total).float()
    y_hat = l_flat.argmax(dim=-1)
    p_idx = torch.nonzero(y_hat > 0, as_tuple=False).squeeze(-1)

    out = torch.zeros((f_flat.shape[0],), dtype=torch.float32, device=device)
    if p_idx.numel() == 0:
        return out.reshape(orig_shape)

    x_p = f_flat[p_idx]
    l_p = l_flat[p_idx]
    y_p = y_hat[p_idx] - 1

    # 1. Global prototype cue
    g_proto = global_prototypes.to(device).float()
    s_gp = 1.0 - safe_cosine(x_p, g_proto[y_p])
    if global_valid is not None:
        s_gp = torch.where(global_valid.to(device)[y_p], s_gp, torch.zeros_like(s_gp))
    s_gp_norm = minmax_normalize(s_gp)

    # 2. Inclusive local prototype cue (per-class min-max, matching proood.py)
    probs_p = F.softmax(l_p, dim=-1)
    top2 = torch.topk(probs_p, k=2, dim=-1).values
    gap_p = top2[:, 0] - top2[:, 1]
    conf_mask = (1.0 - gap_p) < vis_threshold  # equivalent to gap > 1 - vis_threshold

    y_oh = F.one_hot(y_p, num_classes=k_cls).float()
    if conf_mask.any():
        c_oh = y_oh[conf_mask]
        s_sum = c_oh.t() @ x_p[conf_mask]
        cnt = c_oh.sum(dim=0)
    else:
        s_sum = torch.zeros((k_cls, c), dtype=torch.float32, device=device)
        cnt = torch.zeros((k_cls,), dtype=torch.float32, device=device)
    local_proto = s_sum / (cnt.unsqueeze(-1) + 1e-8)

    s_lp_raw = 1.0 - safe_cosine(x_p, local_proto[y_p])
    s_lp_norm = torch.zeros_like(s_lp_raw)
    for cls_id in range(k_cls):
        cm = y_p == cls_id
        if cm.sum() > 1:
            s_lp_norm[cm] = minmax_normalize(s_lp_raw[cm])

    # 3. Local logit coherence cue
    l_sum = y_oh.t() @ l_p
    p_cnt = y_oh.sum(dim=0)
    mu_k = l_sum / p_cnt.clamp(min=1.0).unsqueeze(-1)
    s_lg_norm = minmax_normalize(1.0 - safe_cosine(l_p, mu_k[y_p]))

    fused_p = torch.stack([s_lg_norm, s_gp_norm, s_lp_norm], dim=0).max(dim=0).values
    out[p_idx] = fused_p
    min_val = fused_p.min()
    out[y_hat == 0] = min_val
    return out.reshape(orig_shape)
