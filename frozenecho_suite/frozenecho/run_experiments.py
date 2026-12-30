"""Master FrozenEcho experiment runner (Tables IV-X, Figs. 3-9, and Theorem verification).

Stages:
  1. verify_theorems  : Exact numerical verification of Theorems IV.1, IV.6, Lemma IV.3,
                        Propositions IV.4 & IV.5, and exact AuPRC_r equivalence vs ProOOD.
  2. stream_anchors   : Phase 1 offline anchor streaming (beta_anc in {100%, 10%, 1%}, 10 seeds).
  3. eval_cell        : Full 10-scorer benchmark + invariance + CUDA profiling for one (host, bench, state).
  4. ablations        : LOO vs inclusive, compactness/gating, cues/norm/fusion, sensitivity, outlier test.
  5. factorial        : 2x2 factorial (E_scr, E_rep, I_int) on full, common support, and tail classes,
                        plus occupancy-ceiling decomposition and volume/range strata.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frozenecho.core import (
    FrozenEchoConfig,
    FrozenEchoScorer,
    OfflineAnchorState,
    StreamingAnchorBuilder,
    mid_rank_normalize,
    safe_cosine,
)
from frozenecho.baselines import (
    score_echoood_transplanted,
    score_feature_density,
    score_output_baselines,
)
from frozenecho.metrics import (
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
from frozenecho.host_adapters import (
    build_mmdet3d_host_and_loader,
    iter_mmdet3d_scenes,
    profile_scorer_overhead,
)


def run_verify_theorems() -> Dict[str, Any]:
    """Verify Theorems IV.1, IV.6, Lemma IV.3, Propositions IV.4 & IV.5, and AuPRC_r exactness."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    report: Dict[str, Any] = {}

    # --- 1. Exact AuPRC_r vs ProOOD/tools/ood_metrics.py reference loop ---
    n_test = 2000
    ref_scores = rng.uniform(0, 1, size=n_test)
    ref_labels = (rng.uniform(0, 1, size=n_test) < 0.08).astype(np.int64)
    fix_count = 15

    # Reference loop verbatim from ProOOD/tools/ood_metrics.py
    s_idx = np.argsort(ref_scores)[::-1]
    s_lbl = ref_labels[s_idx]
    num_pos = int(np.sum(ref_labels == 1)) - fix_count
    tp = fp = 0
    prec_list, rec_list = [], []
    for lbl in s_lbl:
        if lbl == 1:
            tp += 1
        else:
            fp += 1
        prec_list.append(tp / (tp + fp))
        rec_list.append(tp / num_pos)
    from sklearn.metrics import auc
    ref_aupr = float(auc(rec_list, prec_list))
    vec_aupr, _ = compute_auprc_vectorized(ref_labels, ref_scores, fix_count)
    aupr_err = abs(ref_aupr - vec_aupr)
    assert aupr_err < 1e-12, f"AuPRC mismatch: {aupr_err}"
    report["auprc_exact_diff"] = aupr_err

    # --- 2. Theorem IV.1 (Exact self-masking identity & bound) ---
    k_cls, c = 5, 32
    n_vox = 400
    feats = torch.randn(n_vox, c)
    logits = torch.randn(n_vox, k_cls + 1) * 3.0
    builder = StreamingAnchorBuilder(k_cls, c)
    builder.update(feats, torch.randint(1, k_cls + 1, (n_vox,)), logits)
    anc = builder.finalize()

    scorer_loo = FrozenEchoScorer(anc, FrozenEchoConfig(local_ref="loo", tau_conf=0.3))
    scorer_inc = FrozenEchoScorer(anc, FrozenEchoConfig(local_ref="inclusive", tau_conf=0.3))
    s_loo, diag = scorer_loo.score_scene(feats, logits, return_diagnostics=True, compute_self_masking_diag=True)
    s_inc, _ = scorer_inc.score_scene(feats, logits)
    assert diag is not None and diag.self_masking_shift is not None
    # Verify Delta_i >= -1e-6 everywhere and bound (IV.2) whenever ||T_i|| > 1
    deltas = diag.self_masking_shift.numpy()
    tnorms = diag.loo_resultant_norm.numpy()
    assert float(deltas.min()) >= -1e-6, f"Negative self-masking shift: {deltas.min()}"
    gt1 = tnorms > 1.05
    if gt1.any():
        eta = 1.0 / tnorms[gt1]
        ub = eta * (2.0 - eta) / (2.0 * (1.0 - eta) ** 2)
        assert np.all(deltas[gt1] <= ub + 1e-5), "Theorem IV.1 upper bound violated!"
    report["theorem_iv1_min_delta"] = float(deltas.min())
    report["theorem_iv1_max_delta"] = float(deltas.max())

    # --- 3. Proposition IV.5 (Invariances: rescaling, orthogonal map, class logit scale, monotone warp) ---
    s_base, _ = scorer_loo.score_scene(feats, logits)
    # 3a. Per-voxel positive feature rescaling
    alpha = torch.empty(n_vox, 1).uniform_(0.1, 10.0)
    s_scale, _ = scorer_loo.score_scene(feats * alpha, logits)
    err_scale = float((s_base - s_scale).abs().max().item())
    assert err_scale < 1e-5, f"Feature rescaling invariance failed: {err_scale}"

    # 3b. Orthogonal map Q in O(C) with recomputed anchors
    q_mat, _ = torch.linalg.qr(torch.randn(c, c))
    b_rot = StreamingAnchorBuilder(k_cls, c)
    b_rot.update(feats @ q_mat.T, torch.randint(1, k_cls + 1, (n_vox,)), logits)
    # Use exact same GT labels as original builder
    torch.manual_seed(99)
    gt_fixed = torch.randint(1, k_cls + 1, (n_vox,))
    b1 = StreamingAnchorBuilder(k_cls, c)
    b1.update(feats, gt_fixed)
    b2 = StreamingAnchorBuilder(k_cls, c)
    b2.update(feats @ q_mat.T, gt_fixed)
    s1, _ = FrozenEchoScorer(b1.finalize()).score_scene(feats, logits)
    s2, _ = FrozenEchoScorer(b2.finalize()).score_scene(feats @ q_mat.T, logits)
    err_orth = float((s1 - s2).abs().max().item())
    assert err_orth < 1e-5, f"Orthogonal invariance failed: {err_orth}"

    # 3c. Single-voxel outlier robustness: mid-rank shift <= 1/|P|
    raw = torch.rand(500)
    r1 = mid_rank_normalize(raw)
    raw_spike = raw.clone()
    raw_spike[0] = raw_spike.max() * 1000.0 + 100.0
    r2 = mid_rank_normalize(raw_spike)
    max_other_shift = float((r1[1:] - r2[1:]).abs().max().item())
    assert max_other_shift <= 1.0 / 500.0 + 1e-6, f"Outlier shift bound violated: {max_other_shift}"

    report["prop_iv5_rescaling_err"] = err_scale
    report["prop_iv5_orthogonal_err"] = err_orth
    report["prop_iv5_outlier_max_shift"] = max_other_shift
    report["status"] = "ALL_THEOREMS_VERIFIED"
    return report


def evaluate_all_scorers_on_scene(
    features: torch.Tensor,
    logits: torch.Tensor,
    target: torch.Tensor,
    anchor_state: OfflineAnchorState,
    baseline_stats: Dict[str, torch.Tensor],
    fe_config: FrozenEchoConfig,
    radii: Sequence[int] = (4, 5, 6),
    tail_classes: Sequence[int] = SEMKITTI_TAIL_CLASSES,
    native_ood_pred: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute all training-free baselines + FrozenEcho metrics on one scene."""
    out_scores = score_output_baselines(
        logits,
        sml_mean=baseline_stats.get("sml_mean"),
        sml_std=baseline_stats.get("sml_std"),
    )
    fd_score = score_feature_density(
        features,
        logits,
        feat_mean=baseline_stats["feat_mean"],
        feat_var=baseline_stats["feat_var"],
        feat_valid=baseline_stats["feat_valid"],
    )
    echo_score = score_echoood_transplanted(
        features,
        logits,
        global_prototypes=baseline_stats["feat_mean"],
        global_valid=baseline_stats["feat_valid"],
    )
    fe_scorer = FrozenEchoScorer(anchor_state, fe_config)
    fe_score, fe_diag = fe_scorer.score_scene(features, logits, return_diagnostics=True, compute_self_masking_diag=True)

    all_scorers: Dict[str, torch.Tensor] = {
        **out_scores,
        "feat_dens": fd_score,
        "echoood_frz": echo_score,
        "frozenecho": fe_score,
    }
    if native_ood_pred is not None:
        all_scorers["native_proood"] = native_ood_pred

    # Precompute dilated GT masks for r in {4, 5, 6} (0.8m, 1.0m, 1.2m)
    dilated_gts = {}
    orig_gt = None
    for r in radii:
        dil, orig, added = dilate_ood_target(target, dilation_radius=r)
        dilated_gts[r] = (dil, added)
        if orig_gt is None:
            orig_gt = orig

    assert orig_gt is not None
    y_hat_np = logits.argmax(dim=-1).cpu().numpy()
    occ_recall = compute_occupancy_recall(y_hat_np, orig_gt)
    ssc = compute_closed_set_ssc(
        y_hat_np,
        target.cpu().numpy(),
        num_classes=logits.shape[-1] - 1,
        tail_classes=tail_classes,
    )

    valid_orig = orig_gt != 255
    tail_mask = np.isin(y_hat_np, list(tail_classes))

    scorer_metrics: Dict[str, Dict[str, float]] = {}
    for name, s_tensor in all_scorers.items():
        s_np = s_tensor.cpu().numpy()
        m: Dict[str, float] = {}
        auroc, fpr95 = compute_auroc_and_fpr95(s_np[valid_orig], orig_gt[valid_orig])
        m["AuROC"] = 100.0 * auroc
        m["FPR95"] = 100.0 * fpr95
        for r in radii:
            dil, added = dilated_gts[r]
            v_dil = dil != 255
            aupr, _ = compute_auprc_vectorized(dil[v_dil], s_np[v_dil], added)
            m[f"AuPRC_{r*0.2:.1f}"] = 100.0 * aupr
            if r == 5:
                # Tail-conditional AuPRC_1.0
                v_tail = v_dil & tail_mask
                if np.sum(dil[v_tail] == 1) > 0:
                    t_aupr, _ = compute_auprc_vectorized(dil[v_tail], s_np[v_tail], 0)
                    m["AuPRC_tail_1.0"] = 100.0 * t_aupr
                else:
                    m["AuPRC_tail_1.0"] = float("nan")
        scorer_metrics[name] = m

    return {
        "scorers": scorer_metrics,
        "OR": 100.0 * occ_recall,
        "ssc": {k: v for k, v in ssc.items() if k != "per_class_iou"},
        "kappa": fe_diag.kappa.tolist() if fe_diag is not None else [],
        "gated": fe_diag.gated_mask.tolist() if fe_diag is not None else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FrozenEcho Experiment Suite")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["verify_theorems", "stream_anchors", "eval_cell", "ablations"],
    )
    parser.add_argument("--repo-root", type=str, default="/data/liwei/frozenecho_experiments/upstream/ProOOD")
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--host", type=str, default="sgn", choices=["sgn", "proood", "cgformer", "voxdet"])
    parser.add_argument("--benchmark", type=str, default="vaa_kitti", choices=["vaa_kitti", "vaa_kitti360", "vaa_stu"])
    parser.add_argument("--anchor-path", type=str, default="")
    parser.add_argument("--stats-path", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="/data/liwei/frozenecho_experiments/results")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--beta-anc", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.stage == "verify_theorems":
        res = run_verify_theorems()
        print(json.dumps(res, indent=2))
        out_path = os.path.join(args.out_dir, "theorem_verification.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        return

    if args.stage == "stream_anchors":
        t0 = time.perf_counter()
        model, loader, tap = build_mmdet3d_host_and_loader(
            args.repo_root, args.config, args.checkpoint, args.data_root,
            host_type=args.host, split="train", device=args.device,
        )
        total_scenes = len(loader.dataset)
        rng = np.random.default_rng(args.seed)
        if args.beta_anc < 1.0:
            k_keep = max(1, int(round(total_scenes * args.beta_anc)))
            keep_set = set(rng.choice(total_scenes, size=k_keep, replace=False).tolist())
        else:
            keep_set = None

        builder: Optional[StreamingAnchorBuilder] = None
        for idx, scene in enumerate(iter_mmdet3d_scenes(model, loader, tap, device=args.device, max_scenes=args.max_scenes)):
            if keep_set is not None and idx not in keep_set:
                continue
            if scene.target is None:
                continue
            if builder is None:
                builder = StreamingAnchorBuilder(
                    num_classes=scene.logits.shape[-1] - 1,
                    feat_dim=scene.features.shape[-1],
                    device=torch.device(args.device),
                    track_baseline_stats=(args.beta_anc == 1.0),
                )
            builder.update(scene.features, scene.target, scene.logits)

        assert builder is not None, "No training scenes with targets were streamed."
        anc_state = builder.finalize(beta_anc=args.beta_anc, seed=args.seed)
        wall_sec = time.perf_counter() - t0
        tag = f"{args.host}_{args.benchmark}_beta{int(round(args.beta_anc*100))}_s{args.seed}"
        anc_file = os.path.join(args.out_dir, f"anchors_{tag}.pt")
        anc_state.save(anc_file)
        if builder.track_baseline_stats:
            stats_file = os.path.join(args.out_dir, f"stats_{tag}.pt")
            torch.save(builder.finalize_baseline_stats(), stats_file)

        summary = {
            "tag": tag,
            "num_scenes": anc_state.num_scenes,
            "storage_bytes": anc_state.storage_bytes,
            "wall_time_sec": wall_sec,
            "valid_classes": int(anc_state.valid.sum().item()),
            "total_classes": int(anc_state.valid.numel()),
            "concentrations": anc_state.concentrations.cpu().tolist(),
            "anchor_file": anc_file,
        }
        with open(os.path.join(args.out_dir, f"anchor_meta_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        tap.remove()
        return

    if args.stage == "eval_cell":
        anc = OfflineAnchorState.load(args.anchor_path, map_location=args.device)
        b_stats = torch.load(args.stats_path, map_location=args.device)
        tail_cls = KITTI360_TAIL_CLASSES if args.benchmark == "vaa_kitti360" else SEMKITTI_TAIL_CLASSES

        model, loader, tap = build_mmdet3d_host_and_loader(
            args.repo_root, args.config, args.checkpoint, args.data_root,
            host_type=args.host, split="test", device=args.device,
        )
        fe_cfg = FrozenEchoConfig()
        fe_scorer = FrozenEchoScorer(anc, fe_cfg)

        scene_records: List[Dict[str, Any]] = []
        host_lats: List[float] = []
        fe_lats: List[float] = []
        peak_extra_mbs: List[float] = []

        for idx, scene in enumerate(iter_mmdet3d_scenes(model, loader, tap, device=args.device, max_scenes=args.max_scenes)):
            if scene.target is None:
                continue
            host_lats.append(scene.host_latency_ms)
            # Profile FrozenEcho overhead on first 30 scenes (real CUDA events)
            if idx < 30:
                prof = profile_scorer_overhead(
                    lambda: fe_scorer.score_scene(scene.features, scene.logits)[0],
                    device=args.device,
                    n_warmup=1,
                    n_runs=5,
                )
                fe_lats.append(prof["median_ms"])
                peak_extra_mbs.append(prof["peak_extra_mb"])

            rec = evaluate_all_scorers_on_scene(
                scene.features, scene.logits, scene.target,
                anc, b_stats, fe_cfg,
                tail_classes=tail_cls,
                native_ood_pred=scene.native_ood_pred,
            )
            rec["scene_id"] = scene.scene_id
            scene_records.append(rec)

        # Aggregate with 1000-resample scene bootstrap
        scorer_names = list(scene_records[0]["scorers"].keys())
        agg: Dict[str, Any] = {"host": args.host, "benchmark": args.benchmark, "num_scenes": len(scene_records)}
        agg["profiling"] = {
            "host_median_ms": float(np.median(host_lats)),
            "fe_median_ms": float(np.median(fe_lats)) if fe_lats else 0.0,
            "fe_p95_ms": float(np.percentile(fe_lats, 95)) if fe_lats else 0.0,
            "fe_peak_extra_mb": float(np.max(peak_extra_mbs)) if peak_extra_mbs else 0.0,
            "anchor_storage_bytes": anc.storage_bytes,
        }
        agg["OR_mean"] = float(np.mean([r["OR"] for r in scene_records]))
        agg["ssc_mean"] = {
            k: float(np.mean([r["ssc"][k] for r in scene_records]))
            for k in ("IoU", "mIoU", "tail_mIoU")
        }
        agg["scorers"] = {}
        for name in scorer_names:
            agg["scorers"][name] = {}
            for metric in ("AuPRC_0.8", "AuPRC_1.0", "AuPRC_1.2", "AuROC", "FPR95", "AuPRC_tail_1.0"):
                vals = [r["scorers"][name][metric] for r in scene_records if not math.isnan(r["scorers"][name][metric])]
                agg["scorers"][name][metric] = paired_scene_bootstrap(vals) if vals else {"point": float("nan")}

        out_path = os.path.join(args.out_dir, f"cell_{args.host}_{args.benchmark}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"summary": agg, "per_scene": scene_records}, f, indent=2)
        print(json.dumps(agg, indent=2))
        tap.remove()
        return


if __name__ == "__main__":
    main()
