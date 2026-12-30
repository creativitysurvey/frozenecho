"""FrozenEcho: Training-free, compactness-aware, scene-adaptive prototype scorer.

Exact implementation of Algorithm 1 and Equations (III.1)-(III.11) from:
"FrozenEcho: Compactness-Aware Scene-Adaptive Prototype Scoring for Frozen 3D Occupancy Hosts".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import torch
import torch.nn.functional as F


@dataclass
class FrozenEchoConfig:
    """Hyperparameters and ablation switches (Table III defaults)."""

    tau_conf: float = 0.5
    n_min: int = 2
    weighting_mode: str = "abs"  # {"abs", "rel", "const"}
    use_gate: bool = True
    local_ref: str = "loo"  # {"loo", "inclusive"}
    cue_norm: str = "rank"  # {"rank", "minmax"}
    active_cues: Tuple[str, ...] = ("lg", "lp", "gp")
    fusion: str = "max"  # {"max", "mean"}
    eps: float = 1e-8

    def validate(self) -> None:
        if self.weighting_mode not in ("abs", "rel", "const"):
            raise ValueError(f"Invalid weighting_mode: {self.weighting_mode}")
        if self.local_ref not in ("loo", "inclusive"):
            raise ValueError(f"Invalid local_ref: {self.local_ref}")
        if self.cue_norm not in ("rank", "minmax"):
            raise ValueError(f"Invalid cue_norm: {self.cue_norm}")
        if self.fusion not in ("max", "mean"):
            raise ValueError(f"Invalid fusion: {self.fusion}")
        if len(self.active_cues) == 0:
            raise ValueError("active_cues must be non-empty")
        for c in self.active_cues:
            if c not in ("lg", "lp", "gp"):
                raise ValueError(f"Invalid cue name: {c}")


@dataclass
class OfflineAnchorState:
    """Persistent offline state B = {(a_bar_k, R_k^g, v_k)}_{k=1}^{K_cls}."""

    anchors: torch.Tensor          # [K_cls, C], float32, unit-norm (or 0 if v_k=0)
    concentrations: torch.Tensor   # [K_cls], float32, R_k^g in [0, 1]
    valid: torch.Tensor            # [K_cls], bool, v_k = 1{N_k > 0}
    counts: torch.Tensor           # [K_cls], int64, N_k (kept for diagnostics/sharding)
    num_scenes: int = 0
    beta_anc: float = 1.0
    seed: int = 0

    def to(self, device: torch.device) -> "OfflineAnchorState":
        return OfflineAnchorState(
            anchors=self.anchors.to(device),
            concentrations=self.concentrations.to(device),
            valid=self.valid.to(device),
            counts=self.counts.to(device),
            num_scenes=self.num_scenes,
            beta_anc=self.beta_anc,
            seed=self.seed,
        )

    @property
    def storage_bytes(self) -> int:
        """Exact persistent storage footprint of B = (a_bar, R^g, v)."""
        return (
            self.anchors.numel() * self.anchors.element_size()
            + self.concentrations.numel() * self.concentrations.element_size()
            + self.valid.numel() * self.valid.element_size()
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "anchors": self.anchors.cpu(),
                "concentrations": self.concentrations.cpu(),
                "valid": self.valid.cpu(),
                "counts": self.counts.cpu(),
                "num_scenes": self.num_scenes,
                "beta_anc": self.beta_anc,
                "seed": self.seed,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "OfflineAnchorState":
        d = torch.load(path, map_location=map_location)
        return cls(
            anchors=d["anchors"].float(),
            concentrations=d["concentrations"].float(),
            valid=d["valid"].bool(),
            counts=d["counts"].long(),
            num_scenes=int(d.get("num_scenes", 0)),
            beta_anc=float(d.get("beta_anc", 1.0)),
            seed=int(d.get("seed", 0)),
        )


class StreamingAnchorBuilder:
    """Algorithm 1, Phase 1: Single gradient-free streaming pass over training split.

    Also optionally accumulates per-class feature mean/variance and logit mean/std
    in the same pass so FeatureDensity and SML baselines use the exact same scenes.
    """

    def __init__(
        self,
        num_classes: int,
        feat_dim: int,
        eps: float = 1e-8,
        device: Optional[torch.device] = None,
        track_baseline_stats: bool = True,
    ) -> None:
        self.num_classes = num_classes  # K_cls (excluding empty=0)
        self.feat_dim = feat_dim
        self.eps = eps
        self.device = device or torch.device("cpu")
        self.track_baseline_stats = track_baseline_stats

        # Running sums u_k in float32 (Algorithm 1, line 1)
        self.u = torch.zeros((num_classes, feat_dim), dtype=torch.float32, device=self.device)
        self.counts = torch.zeros((num_classes,), dtype=torch.long, device=self.device)
        self.num_scenes = 0

        # Optional baseline statistics (for FeatureDensity & SML & EchoOOD_frz raw mean)
        if track_baseline_stats:
            self.raw_feat_sum = torch.zeros((num_classes, feat_dim), dtype=torch.float64, device=self.device)
            self.raw_feat_sq_sum = torch.zeros((num_classes, feat_dim), dtype=torch.float64, device=self.device)
            self.max_logit_sum = torch.zeros((num_classes,), dtype=torch.float64, device=self.device)
            self.max_logit_sq_sum = torch.zeros((num_classes,), dtype=torch.float64, device=self.device)
            self.pred_counts = torch.zeros((num_classes,), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def update(
        self,
        features: torch.Tensor,
        gt_labels: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
        ignore_label: int = 255,
    ) -> None:
        """Stream one scene's voxel features [N, C] and GT labels [N].

        Empty (0) and ignore-labelled voxels are skipped (Section III-D).
        """
        feats = features.reshape(-1, self.feat_dim).to(self.device, dtype=torch.float32)
        gt = gt_labels.reshape(-1).to(self.device, dtype=torch.long)

        valid_mask = (gt >= 1) & (gt <= self.num_classes) & (gt != ignore_label)
        if valid_mask.any():
            v_feats = feats[valid_mask]
            v_cls = gt[valid_mask] - 1  # 0-indexed into [0, K_cls-1]

            norms = v_feats.norm(dim=-1, keepdim=True).clamp(min=self.eps)
            x_bar = v_feats / norms

            self.u.index_add_(0, v_cls, x_bar)
            ones = torch.ones_like(v_cls, dtype=torch.long)
            self.counts.index_add_(0, v_cls, ones)

            if self.track_baseline_stats:
                v_feats64 = v_feats.double()
                self.raw_feat_sum.index_add_(0, v_cls, v_feats64)
                self.raw_feat_sq_sum.index_add_(0, v_cls, v_feats64 * v_feats64)

        if self.track_baseline_stats and logits is not None:
            l_flat = logits.reshape(-1, self.num_classes + 1).to(self.device, dtype=torch.float32)
            max_vals, preds = l_flat.max(dim=-1)
            p_mask = (preds >= 1) & (preds <= self.num_classes)
            if p_mask.any():
                p_cls = preds[p_mask] - 1
                p_max = max_vals[p_mask].double()
                self.max_logit_sum.index_add_(0, p_cls, p_max)
                self.max_logit_sq_sum.index_add_(0, p_cls, p_max * p_max)
                self.pred_counts.index_add_(0, p_cls, torch.ones_like(p_cls, dtype=torch.long))

        self.num_scenes += 1

    def merge(self, other: "StreamingAnchorBuilder") -> None:
        """Merge sharded accumulators across workers/GPUs."""
        self.u += other.u.to(self.device)
        self.counts += other.counts.to(self.device)
        self.num_scenes += other.num_scenes
        if self.track_baseline_stats and other.track_baseline_stats:
            self.raw_feat_sum += other.raw_feat_sum.to(self.device)
            self.raw_feat_sq_sum += other.raw_feat_sq_sum.to(self.device)
            self.max_logit_sum += other.max_logit_sum.to(self.device)
            self.max_logit_sq_sum += other.max_logit_sq_sum.to(self.device)
            self.pred_counts += other.pred_counts.to(self.device)

    @torch.no_grad()
    def finalize(self, beta_anc: float = 1.0, seed: int = 0) -> OfflineAnchorState:
        """Compute B = {(a_bar_k, R_k^g, v_k)} via Equations (III.1)-(III.2)."""
        valid = self.counts > 0
        u_norms = self.u.norm(dim=-1)  # [K_cls]

        anchors = torch.zeros_like(self.u)
        concentrations = torch.zeros((self.num_classes,), dtype=torch.float32, device=self.device)

        if valid.any():
            anchors[valid] = self.u[valid] / u_norms[valid].clamp(min=self.eps).unsqueeze(-1)
            concentrations[valid] = (u_norms[valid] / self.counts[valid].float()).clamp(0.0, 1.0)

        return OfflineAnchorState(
            anchors=anchors,
            concentrations=concentrations,
            valid=valid,
            counts=self.counts.clone(),
            num_scenes=self.num_scenes,
            beta_anc=beta_anc,
            seed=seed,
        )

    @torch.no_grad()
    def finalize_baseline_stats(self) -> Dict[str, torch.Tensor]:
        """Finalize exact training-split stats for FeatureDensity, SML, and EchoOOD_frz."""
        if not self.track_baseline_stats:
            raise RuntimeError("track_baseline_stats was False")
        valid = self.counts > 0
        feat_mean = torch.zeros((self.num_classes, self.feat_dim), dtype=torch.float32, device=self.device)
        feat_var = torch.ones((self.num_classes, self.feat_dim), dtype=torch.float32, device=self.device)
        if valid.any():
            cnt = self.counts[valid].double().unsqueeze(-1)
            mu = self.raw_feat_sum[valid] / cnt
            var = (self.raw_feat_sq_sum[valid] / cnt - mu * mu).clamp(min=1e-4)
            feat_mean[valid] = mu.float()
            feat_var[valid] = var.float()

        p_valid = self.pred_counts > 0
        sml_mean = torch.zeros((self.num_classes,), dtype=torch.float32, device=self.device)
        sml_std = torch.ones((self.num_classes,), dtype=torch.float32, device=self.device)
        if p_valid.any():
            pcnt = self.pred_counts[p_valid].double()
            smu = self.max_logit_sum[p_valid] / pcnt
            svar = (self.max_logit_sq_sum[p_valid] / pcnt - smu * smu).clamp(min=1e-4)
            sml_mean[p_valid] = smu.float()
            sml_std[p_valid] = svar.sqrt().float()

        return {
            "feat_mean": feat_mean.cpu(),
            "feat_var": feat_var.cpu(),
            "feat_valid": valid.cpu(),
            "sml_mean": sml_mean.cpu(),
            "sml_std": sml_std.cpu(),
            "sml_valid": p_valid.cpu(),
        }


def mid_rank_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Exact scene-wide mid-rank normalisation over P (Equation III.10).

    s_tilde_i = (|{j: s_j < s_i}| + 0.5 * |{j: s_j == s_i}|) / |P|  in (0, 1].
    Fully vectorized in PyTorch (GPU/CPU) with exact tie-block averaging.
    """
    n = scores.numel()
    if n == 0:
        return scores.clone()
    if n == 1:
        return torch.full_like(scores, 0.5, dtype=torch.float32)

    order = torch.argsort(scores)
    sorted_s = scores[order]

    # Identify starts of unique-value runs
    is_new = torch.ones(n, dtype=torch.bool, device=scores.device)
    is_new[1:] = sorted_s[1:] != sorted_s[:-1]
    run_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
    run_ends = torch.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n

    # Mid-rank of a run [start, end) is: start + 0.5 * (end - start) = 0.5 * (start + end)
    # Wait: let's verify against Eq. (III.10)!
    # L = |{j: s_j < v}| = start
    # M = |{j: s_j == v}| = end - start
    # (L + 0.5 * M) / n = (start + 0.5 * (end - start)) / n = 0.5 * (start + end) / n.
    # For tie-free n elements: start=0, end=1 -> 0.5/n; start=n-1, end=n -> (n-0.5)/n.
    # Matches Theorem IV.6 proof: {(m - 1/2)/|P|}_{m=1}^{|P|}!
    run_mid = 0.5 * (run_starts.float() + run_ends.float()) / float(n)
    run_ids = torch.cumsum(is_new.long(), dim=0) - 1
    sorted_ranks = run_mid[run_ids]

    ranks = torch.empty(n, dtype=torch.float32, device=scores.device)
    ranks[order] = sorted_ranks
    return ranks


def minmax_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Min-max normalisation over P (EchoOOD ablation)."""
    if scores.numel() == 0:
        return scores.clone()
    s_min = scores.min()
    s_max = scores.max()
    if s_max > s_min:
        return (scores - s_min) / (s_max - s_min)
    return torch.zeros_like(scores, dtype=torch.float32)


def safe_cosine(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact cosine convention of Section III-C: 0 whenever u=0 or v=0."""
    un = u.norm(dim=-1)
    vn = v.norm(dim=-1)
    denom = un * vn
    zero_mask = (un <= 0.0) | (vn <= 0.0) | (denom <= eps * eps)
    dot = (u * v).sum(dim=-1)
    out = torch.where(zero_mask, torch.zeros_like(dot), dot / denom.clamp(min=eps * eps))
    return out.clamp(-1.0, 1.0)


@dataclass
class SceneDiagnostics:
    """Optional diagnostic outputs for theoretical & mechanism verification."""

    kappa: torch.Tensor                  # [K_cls]
    kappa_hat: torch.Tensor              # [K_cls]
    weights: torch.Tensor                # [K_cls]
    omega_counts: torch.Tensor           # [K_cls]
    pred_counts: torch.Tensor            # [K_cls]
    gated_mask: torch.Tensor             # [K_cls] bool (True if |Omega_k| < n_min)
    raw_cues: Dict[str, torch.Tensor] = field(default_factory=dict)
    norm_cues: Dict[str, torch.Tensor] = field(default_factory=dict)
    self_masking_shift: Optional[torch.Tensor] = None  # Delta_i on confident voxels
    loo_resultant_norm: Optional[torch.Tensor] = None  # ||T_i||_2 on confident voxels
    confident_voxel_indices: Optional[torch.Tensor] = None  # indices in V


class FrozenEchoScorer:
    """Algorithm 1, Phase 2: Per-scene FrozenEcho scoring on a frozen host."""

    def __init__(
        self,
        anchor_state: OfflineAnchorState,
        config: Optional[FrozenEchoConfig] = None,
    ) -> None:
        self.config = config or FrozenEchoConfig()
        self.config.validate()
        self.anchor_state = anchor_state

    @torch.no_grad()
    def score_scene(
        self,
        features: torch.Tensor,
        logits: torch.Tensor,
        return_diagnostics: bool = False,
        compute_self_masking_diag: bool = False,
    ) -> Tuple[torch.Tensor, Optional[SceneDiagnostics]]:
        """Score one scene.

        Args:
            features: [H, W, Z, C] or [N, C] float32 pre-classifier voxel features.
            logits: [H, W, Z, K_cls+1] or [N, K_cls+1] float32 host logits.
            return_diagnostics: Whether to return per-class & cue diagnostics.
            compute_self_masking_diag: Whether to also compute exact Delta_i and ||T_i||_2
                on confident voxels in active classes (for Theorem IV.1 verification).

        Returns:
            score_map: [H, W, Z] or [N] float32 anomaly map (0 on empty voxels).
            diagnostics: Optional SceneDiagnostics.
        """
        cfg = self.config
        orig_shape = logits.shape[:-1]
        num_total_classes = logits.shape[-1]
        k_cls = num_total_classes - 1
        feat_dim = features.shape[-1]
        device = logits.device

        feats_flat = features.reshape(-1, feat_dim).float()
        logits_flat = logits.reshape(-1, num_total_classes).float()
        num_voxels = logits_flat.shape[0]

        # Predictions y_hat (never modified — Definition III.1)
        y_hat = logits_flat.argmax(dim=-1)
        p_idx = torch.nonzero(y_hat > 0, as_tuple=False).squeeze(-1)
        score_flat = torch.zeros((num_voxels,), dtype=torch.float32, device=device)

        if p_idx.numel() == 0:
            diag = None
            if return_diagnostics:
                z = torch.zeros((k_cls,), dtype=torch.float32, device=device)
                zl = torch.zeros((k_cls,), dtype=torch.long, device=device)
                diag = SceneDiagnostics(
                    kappa=z,
                    kappa_hat=z,
                    weights=z,
                    omega_counts=zl,
                    pred_counts=zl,
                    gated_mask=torch.ones((k_cls,), dtype=torch.bool, device=device),
                )
            return score_flat.reshape(orig_shape), diag

        # Extract P tensors
        x_p = feats_flat[p_idx]                    # [|P|, C]
        l_p = logits_flat[p_idx]                   # [|P|, K_cls+1]
        y_p = y_hat[p_idx] - 1                     # [|P|] in 0..K_cls-1

        # Unit-normalise features on P
        x_bar = x_p / x_p.norm(dim=-1, keepdim=True).clamp(min=cfg.eps)

        # Top-2 softmax margin gap_i (Eq. III.3)
        probs_p = F.softmax(l_p, dim=-1)
        top2 = torch.topk(probs_p, k=2, dim=-1).values
        gap_p = top2[:, 0] - top2[:, 1]
        conf_mask = gap_p > cfg.tau_conf           # [|P|] bool

        # Zero-atomic-contention GEMM aggregation for Lambda_k, |P_k|, S_k, |Omega_k|
        y_oh = F.one_hot(y_p, num_classes=k_cls).float()
        lambda_sum = y_oh.t() @ l_p
        p_counts = y_oh.sum(dim=0).long()

        if conf_mask.any():
            c_oh = y_oh[conf_mask]
            s_sum = c_oh.t() @ x_bar[conf_mask]
            omega_counts = c_oh.sum(dim=0).long()
        else:
            s_sum = torch.zeros((k_cls, feat_dim), dtype=torch.float32, device=device)
            omega_counts = torch.zeros((k_cls,), dtype=torch.long, device=device)

        # Scene mean logit mu_k
        mu_k = lambda_sum / p_counts.clamp(min=1).float().unsqueeze(-1)

        # Anchors on device
        anc = self.anchor_state
        a_bar = anc.anchors.to(device)
        r_g = anc.concentrations.to(device)
        v_k = anc.valid.to(device)

        # Compactness kappa_k, kappa_hat_k, gate g_k, weight w_k (Eqs. III.5-III.6)
        gate_bool = omega_counts >= cfg.n_min
        s_norms = s_sum.norm(dim=-1)
        kappa = torch.where(
            gate_bool,
            s_norms / omega_counts.clamp(min=1).float(),
            torch.zeros_like(s_norms),
        ).clamp(0.0, 1.0)
        kappa_hat = torch.where(
            v_k,
            (kappa / r_g.clamp(min=cfg.eps)).clamp(max=1.0),
            kappa,
        )
        if cfg.weighting_mode == "abs":
            w_k = kappa
        elif cfg.weighting_mode == "rel":
            w_k = kappa_hat
        else:
            w_k = torch.ones_like(kappa)

        g_k = gate_bool.float() if cfg.use_gate else torch.ones_like(kappa)

        # Cue 1: Class-conditioned logit coherence s^lg (Eq. III.7)
        s_lg = 1.0 - safe_cosine(l_p, mu_k[y_p], eps=cfg.eps)

        # Cue 2: Global-anchor misalignment s^gp (Eq. III.8)
        s_gp = v_k[y_p].float() * (1.0 - safe_cosine(x_bar, a_bar[y_p], eps=cfg.eps))

        # Cue 3: Compactness-weighted local misalignment s^lp (Eq. III.9)
        s_cls_voxel = s_sum[y_p]  # [|P|, C]
        if cfg.local_ref == "loo":
            p_raw = s_cls_voxel - conf_mask.float().unsqueeze(-1) * x_bar
        else:
            p_raw = s_cls_voxel

        p_norm = p_raw.norm(dim=-1, keepdim=True)
        # If p_raw == 0, unit vector is 0 and safe_cosine returns 0 -> 1 - 0 = 1
        p_bar = torch.where(
            p_norm > 0.0,
            p_raw / p_norm.clamp(min=cfg.eps),
            torch.zeros_like(p_raw),
        )
        raw_local_misalign = 1.0 - safe_cosine(x_bar, p_bar, eps=cfg.eps)
        s_lp = g_k[y_p] * w_k[y_p] * raw_local_misalign

        raw_cue_map = {"lg": s_lg, "gp": s_gp, "lp": s_lp}

        # Cue normalisation over P (Eq. III.10)
        norm_fn = mid_rank_normalize if cfg.cue_norm == "rank" else minmax_normalize
        norm_cue_map = {c: norm_fn(raw_cue_map[c]) for c in cfg.active_cues}

        # Fusion over active_cues (Eq. III.11)
        stacked = torch.stack([norm_cue_map[c] for c in cfg.active_cues], dim=0)
        if cfg.fusion == "max":
            fused_p = stacked.max(dim=0).values
        else:
            fused_p = stacked.mean(dim=0)

        score_flat[p_idx] = fused_p

        diag = None
        if return_diagnostics:
            sm_shift = None
            t_norm = None
            conf_v_idx = None
            if compute_self_masking_diag:
                active_conf = conf_mask & gate_bool[y_p]
                if active_conf.any():
                    x_c = x_bar[active_conf]
                    s_c = s_cls_voxel[active_conf]
                    t_c = s_c - x_c
                    t_n = t_c.norm(dim=-1)
                    p_loo_c = torch.where(
                        t_n.unsqueeze(-1) > 0.0,
                        t_c / t_n.clamp(min=cfg.eps).unsqueeze(-1),
                        torch.zeros_like(t_c),
                    )
                    m_loo = 1.0 - safe_cosine(x_c, p_loo_c, eps=cfg.eps)
                    m_inc = 1.0 - safe_cosine(x_c, s_c, eps=cfg.eps)
                    sm_shift = (m_loo - m_inc).cpu()
                    t_norm = t_n.cpu()
                    conf_v_idx = p_idx[active_conf].cpu()

            diag = SceneDiagnostics(
                kappa=kappa.cpu(),
                kappa_hat=kappa_hat.cpu(),
                weights=w_k.cpu(),
                omega_counts=omega_counts.cpu(),
                pred_counts=p_counts.cpu(),
                gated_mask=(~gate_bool).cpu(),
                raw_cues={k: v.cpu() for k, v in raw_cue_map.items()},
                norm_cues={k: v.cpu() for k, v in norm_cue_map.items()},
                self_masking_shift=sm_shift,
                loo_resultant_norm=t_norm,
                confident_voxel_indices=conf_v_idx,
            )

        return score_flat.reshape(orig_shape), diag
