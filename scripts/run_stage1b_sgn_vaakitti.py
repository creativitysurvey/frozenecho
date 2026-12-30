"""Stage 1B: Frozen SGN-S on VAA-KITTI (500 scenes) — All 9 baselines + FrozenEcho + Tables V-X."""
import os, sys, json, time, argparse, importlib, importlib.util, pkgutil
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
import projects.mmdet3d_plugin as sgn_plugin

for _, modname, _ in pkgutil.walk_packages(sgn_plugin.__path__, sgn_plugin.__name__ + "."):
    try:
        importlib.import_module(modname)
    except Exception:
        pass

# Load VAA_Kitti_OoD_Dataset directly from ProOOD without colliding with SGN's projects package
_vaa_path = "/data/liwei/frozenecho_experiments/upstream/ProOOD/projects/mmdet3d_plugin/datasets/vaa_kitti_dataset_ood.py"
_spec = importlib.util.spec_from_file_location("proood_vaa_kitti_ood", _vaa_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, StreamingAnchorBuilder, FrozenEchoScorer
from frozenecho.baselines import score_output_baselines, score_feature_density, score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu
from frozenecho.metrics import (
    SEMKITTI_TAIL_CLASSES,
    compute_occupancy_recall,
    compute_closed_set_ssc,
    paired_scene_bootstrap,
)
from frozenecho.host_adapters import profile_scorer_overhead

BASE = "/data/liwei/frozenecho_experiments"
VAA = f"{BASE}/data/VAA-KITTI/VAA-KITTIv2"
OUT_DIR = f"{BASE}/results/stage1b_sgn_vaakitti"


def strip_pretrain(obj):
    if isinstance(obj, dict):
        obj.pop("init_cfg", None)
        obj.pop("pretrained", None)
        for v in obj.values():
            strip_pretrain(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_pretrain(v)


def build_sgn_and_dataset():
    cfg = Config.fromfile(f"{BASE}/upstream/SGN/projects/configs/sgn/sgn-S-one-stage-guidance.py")
    strip_pretrain(cfg.model)
    ds_cfg = dict(
        type="VAA_Kitti_OoD_Dataset",
        split="val",
        test_mode=True,
        data_root=VAA,
        preprocess_root=f"{VAA}/dataset",
        eval_range=51.2,
        depthmodel="sql",
        temporal=[],
        labels_tag="labels",
    )
    dataset = build_dataset(ds_cfg)
    model = build_model(cfg.model)
    ckpt = torch.load(f"{BASE}/ckpts/sgn/sgn_s_semkitti.pth", map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0, f"Unexpected key mismatch: miss={len(miss)} unexp={len(unexp)}"
    model = model.cuda().eval()
    return model, dataset


def get_seq_name(dataset, idx):
    if hasattr(dataset, "scans") and idx < len(dataset.scans):
        sc = dataset.scans[idx]
        return str(sc.get("sequence", sc.get("seq", "unknown")))
    return "unknown"


def extract_feats_and_logits(model, data_gpu, hook_box):
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = model(return_loss=False, rescale=True, **data_gpu)
    ev1.record()
    torch.cuda.synchronize()
    lat_ms = float(ev0.elapsed_time(ev1))

    item = out[0] if isinstance(out, list) else out
    logits_b = item["output_voxels"]  # [1, 20, 256, 256, 32]
    target = item["target_voxels"][0].long()  # [256, 256, 32]
    f_raw = hook_box["feat"]  # [1, C, h, w, z]
    if tuple(f_raw.shape[2:]) != tuple(logits_b.shape[2:]):
        f_raw = F.interpolate(f_raw, size=logits_b.shape[2:], mode="trilinear", align_corners=True)
    logits = logits_b[0].permute(1, 2, 3, 0).contiguous().float()
    feats = f_raw[0].permute(1, 2, 3, 0).contiguous().float()
    return feats, logits, target, lat_ms


def phase_stream(args):
    model, dataset = build_sgn_and_dataset()
    hook_box = {}
    h = model.pts_bbox_head.ssc_header.register_forward_pre_hook(lambda _m, inp: hook_box.update(feat=inp[0].detach()))

    n_total = len(dataset)
    end_idx = min(args.end, n_total)
    print(f"[Stream Rank {args.rank}] [{args.start}, {end_idx}) / {n_total}", flush=True)

    seq_builders = {}
    per_scene = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            batch = collate([dataset[idx]], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]
            feats, logits, target, _ = extract_feats_and_logits(model, data_gpu, hook_box)
            seq = get_seq_name(dataset, idx)

            if seq not in seq_builders:
                seq_builders[seq] = StreamingAnchorBuilder(
                    num_classes=19, feat_dim=feats.shape[-1], device=torch.device("cuda:0"), track_baseline_stats=True
                )
            seq_builders[seq].update(feats, target, logits=logits, ignore_label=255)

            # Lightweight per-scene (u, counts) for exact beta_anc subsampling over 10 seeds
            sb = StreamingAnchorBuilder(
                num_classes=19, feat_dim=feats.shape[-1], device=torch.device("cuda:0"), track_baseline_stats=False
            )
            sb.update(feats, target, logits=None, ignore_label=255)
            per_scene.append({"idx": idx, "seq": seq, "u": sb.u.cpu(), "counts": sb.counts.cpu()})

            if (idx - args.start + 1) % 50 == 0 or idx == end_idx - 1:
                print(f"[Stream Rank {args.rank}] {idx-args.start+1}/{end_idx-args.start} ({time.perf_counter()-t0:.0f}s)", flush=True)

    h.remove()
    seq_dump = {
        s: {
            "u": b.u.cpu(), "counts": b.counts.cpu(), "num_scenes": b.num_scenes,
            "raw_feat_sum": b.raw_feat_sum.cpu(), "raw_feat_sq_sum": b.raw_feat_sq_sum.cpu(),
            "max_logit_sum": b.max_logit_sum.cpu(), "max_logit_sq_sum": b.max_logit_sq_sum.cpu(),
            "pred_counts": b.pred_counts.cpu(),
        }
        for s, b in seq_builders.items()
    }
    torch.save({"seq_builders": seq_dump, "per_scene": per_scene}, f"{OUT_DIR}/stream_shard_{args.rank}.pt")
    print(f"[Stream Rank {args.rank}] DONE!", flush=True)


def assemble_loso_stats():
    """Build strict Leave-One-Sequence-Out (LOSO) anchor & baseline states for every sequence."""
    seq_agg = {}
    all_scenes = []
    for r in (0, 1):
        d = torch.load(f"{OUT_DIR}/stream_shard_{r}.pt", map_location="cpu")
        all_scenes.extend(d["per_scene"])
        for s, st in d["seq_builders"].items():
            if s not in seq_agg:
                seq_agg[s] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            else:
                for k, v in st.items():
                    seq_agg[s][k] = seq_agg[s][k] + v

    seqs = sorted(seq_agg.keys())
    loso = {}
    for hold_seq in seqs:
        others = [s for s in seqs if s != hold_seq]
        u = sum(seq_agg[s]["u"] for s in others)
        cnt = sum(seq_agg[s]["counts"] for s in others)
        n_sc = sum(seq_agg[s]["num_scenes"] for s in others)
        rf_sum = sum(seq_agg[s]["raw_feat_sum"] for s in others)
        rf_sq = sum(seq_agg[s]["raw_feat_sq_sum"] for s in others)
        ml_sum = sum(seq_agg[s]["max_logit_sum"] for s in others)
        ml_sq = sum(seq_agg[s]["max_logit_sq_sum"] for s in others)
        p_cnt = sum(seq_agg[s]["pred_counts"] for s in others)

        valid = cnt > 0
        un = u.norm(dim=-1)
        anchors = torch.zeros_like(u)
        conc = torch.zeros((19,), dtype=torch.float32)
        anchors[valid] = u[valid] / un[valid].clamp(min=1e-8).unsqueeze(-1)
        conc[valid] = (un[valid] / cnt[valid].float()).clamp(0.0, 1.0)
        anchor_state = OfflineAnchorState(
            anchors=anchors.cuda(), concentrations=conc.cuda(), valid=valid.cuda(),
            counts=cnt.cuda(), num_scenes=n_sc, beta_anc=1.0, seed=0
        )

        # Baseline stats: FeatureDensity, SML, EchoOOD_frz raw mean
        c_safe = cnt.clamp(min=1).double().unsqueeze(-1)
        feat_mean = (rf_sum / c_safe).float().cuda()
        feat_var = ((rf_sq / c_safe) - (rf_sum / c_safe) ** 2).clamp(min=1e-4).float().cuda()
        p_safe = p_cnt.clamp(min=1).double()
        sml_mean = (ml_sum / p_safe).float().cuda()
        sml_std = ((ml_sq / p_safe) - (ml_sum / p_safe) ** 2).clamp(min=1e-4).sqrt().float().cuda()

        # Pre-build beta_anc in {0.01, 0.10} x 10 seeds from other sequences' per_scene
        other_scenes = [x for x in all_scenes if x["seq"] != hold_seq]
        beta_states = {}
        for beta in (0.01, 0.10):
            beta_states[beta] = []
            k_sub = max(1, int(round(len(other_scenes) * beta)))
            for seed in range(10):
                rng = np.random.default_rng(1000 + seed)
                pick = rng.choice(len(other_scenes), size=k_sub, replace=False)
                us = sum(other_scenes[i]["u"] for i in pick)
                cs = sum(other_scenes[i]["counts"] for i in pick)
                vs = cs > 0
                uns = us.norm(dim=-1)
                as_ = torch.zeros_like(us)
                rs_ = torch.zeros((19,), dtype=torch.float32)
                if vs.any():
                    as_[vs] = us[vs] / uns[vs].clamp(min=1e-8).unsqueeze(-1)
                    rs_[vs] = (uns[vs] / cs[vs].float()).clamp(0.0, 1.0)
                beta_states[beta].append(
                    OfflineAnchorState(
                        anchors=as_.cuda(), concentrations=rs_.cuda(), valid=vs.cuda(),
                        counts=cs.cuda(), num_scenes=k_sub, beta_anc=beta, seed=seed
                    )
                )

        loso[hold_seq] = {
            "anchor_state": anchor_state,
            "feat_mean": feat_mean,
            "feat_var": feat_var,
            "feat_valid": valid.cuda(),
            "sml_mean": sml_mean,
            "sml_std": sml_std,
            "beta_states": beta_states,
        }
    return loso


def phase_eval(args):
    model, dataset = build_sgn_and_dataset()
    loso = assemble_loso_stats()
    hook_box = {}
    h = model.pts_bbox_head.ssc_header.register_forward_pre_hook(lambda _m, inp: hook_box.update(feat=inp[0].detach()))

    n_total = len(dataset)
    end_idx = min(args.end, n_total)
    print(f"[Eval Rank {args.rank}] [{args.start}, {end_idx}) / {n_total} (LOSO seqs={list(loso.keys())})", flush=True)

    # Ablation config definitions (Tables VI, VII, VIII, IX)
    ablation_cfgs = {
        # Table VI: LOO vs Inclusive
        "T6_inclusive": FrozenEchoConfig(local_ref="inclusive"),
        # Table VII: Compactness & Gate
        "T7_abs_nogate": FrozenEchoConfig(weighting_mode="abs", use_gate=False),
        "T7_rel_gate": FrozenEchoConfig(weighting_mode="rel", use_gate=True),
        "T7_const_gate": FrozenEchoConfig(weighting_mode="const", use_gate=True),
        "T7_const_nogate": FrozenEchoConfig(weighting_mode="const", use_gate=False),
        # Table VIII: Cues, Norm, Fusion
        "T8_lg": FrozenEchoConfig(active_cues=("lg",)),
        "T8_lp": FrozenEchoConfig(active_cues=("lp",)),
        "T8_gp": FrozenEchoConfig(active_cues=("gp",)),
        "T8_lg_lp": FrozenEchoConfig(active_cues=("lg", "lp")),
        "T8_lg_gp": FrozenEchoConfig(active_cues=("lg", "gp")),
        "T8_lp_gp": FrozenEchoConfig(active_cues=("lp", "gp")),
        "T8_minmax": FrozenEchoConfig(cue_norm="minmax"),
        "T8_mean": FrozenEchoConfig(fusion="mean"),
        # Table IX: Hyperparameters
        "T9_tau03": FrozenEchoConfig(tau_conf=0.3),
        "T9_tau04": FrozenEchoConfig(tau_conf=0.4),
        "T9_tau06": FrozenEchoConfig(tau_conf=0.6),
        "T9_tau07": FrozenEchoConfig(tau_conf=0.7),
        "T9_nmin1": FrozenEchoConfig(n_min=1),
        "T9_nmin5": FrozenEchoConfig(n_min=5),
        "T9_nmin10": FrozenEchoConfig(n_min=10),
    }

    records = []
    # Empirical self-masking shift bins (Fig. 5): ||T_i||_2 edges
    t_edges = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 1e9]
    sm_sum = np.zeros(len(t_edges) - 1, dtype=np.float64)
    sm_cnt = np.zeros(len(t_edges) - 1, dtype=np.int64)
    # Per-class exceedance at delta=0.8 (Fig. 6)
    cls_exc_cnt = np.zeros(19, dtype=np.int64)
    cls_tot_cnt = np.zeros(19, dtype=np.int64)
    profiler_res = None

    t0 = time.perf_counter()
    with torch.no_grad():
        for idx in range(args.start, end_idx):
            batch = collate([dataset[idx]], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]
            feats, logits, target, lat_ms = extract_feats_and_logits(model, data_gpu, hook_box)
            seq = get_seq_name(dataset, idx)
            st = loso[seq]
            anc = st["anchor_state"]

            # Dilated GTs on GPU
            dil_gpu = {}
            orig_gpu = None
            for r in (4, 5, 6):
                gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=r, anomaly_label=20, ignore_label=255)
                dil_gpu[r] = (gt_d, added)
                if orig_gpu is None:
                    orig_gpu = gt_o

            # Closed-set SSC, OR, and OOD object volume / range strata
            y_pred_np = logits.argmax(dim=-1).cpu().numpy()
            y_true_np = target.cpu().numpy()
            orig_np = orig_gpu.cpu().numpy()
            ssc = compute_closed_set_ssc(y_pred_np, y_true_np, num_classes=19, tail_classes=SEMKITTI_TAIL_CLASSES)
            occ_rec = compute_occupancy_recall(y_pred_np, orig_np) * 100.0
            ood_coords = np.argwhere(orig_np == 1)
            ood_vol = int(len(ood_coords))
            ood_range_m = float(np.mean(ood_coords[:, 0]) * 0.2) if ood_vol > 0 else -1.0

            # 1. Main 10 methods
            ob = score_output_baselines(logits, sml_mean=st["sml_mean"], sml_std=st["sml_std"])
            s_fd = score_feature_density(feats, logits, st["feat_mean"], st["feat_var"], st["feat_valid"])
            s_echo = score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])
            fe_scorer = FrozenEchoScorer(anc, FrozenEchoConfig())
            s_fe, diag = fe_scorer.score_scene(feats, logits, return_diagnostics=True, compute_self_masking_diag=True)

            # Hardware profile once on scene 5 (after warmup)
            if args.rank == 0 and idx == args.start + 5 and profiler_res is None:
                profiler_res = {
                    "FrozenEcho": profile_scorer_overhead(lambda: fe_scorer.score_scene(feats, logits)[0]),
                    "EchoOOD_frz": profile_scorer_overhead(lambda: score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])),
                    "FeatureDensity": profile_scorer_overhead(lambda: score_feature_density(feats, logits, st["feat_mean"], st["feat_var"], st["feat_valid"])),
                    "anchor_storage_bytes": int(anc.storage_bytes),
                }

            # Accumulate Fig. 5 self-masking shift vs ||T_i||_2
            if diag is not None and diag.self_masking_shift is not None and diag.loo_resultant_norm is not None:
                d_np = diag.self_masking_shift.cpu().numpy()
                tn_np = diag.loo_resultant_norm.cpu().numpy()
                for b_i in range(len(t_edges) - 1):
                    bm = (tn_np >= t_edges[b_i]) & (tn_np < t_edges[b_i + 1])
                    if bm.any():
                        sm_sum[b_i] += float(d_np[bm].sum())
                        sm_cnt[b_i] += int(bm.sum())

            # Accumulate Fig. 6 per-class exceedance at delta=0.8 (on ID voxels)
            y_hat_flat = logits.argmax(dim=-1)
            for c_id in range(1, 20):
                cm = (y_hat_flat == c_id) & (orig_gpu == 0)
                n_cm = int(cm.sum().item())
                if n_cm > 0:
                    cls_tot_cnt[c_id - 1] += n_cm
                    cls_exc_cnt[c_id - 1] += int((s_fe[cm] > 0.8).sum().item())

            m_res = {
                "MSP": eval_score_gpu(ob["msp"], dil_gpu, orig_gpu),
                "MaxLogit": eval_score_gpu(ob["maxlogit"], dil_gpu, orig_gpu),
                "Entropy": eval_score_gpu(ob["entropy"], dil_gpu, orig_gpu),
                "Energy": eval_score_gpu(ob["energy"], dil_gpu, orig_gpu),
                "GEN": eval_score_gpu(ob["gen"], dil_gpu, orig_gpu),
                "SML": eval_score_gpu(ob["sml"], dil_gpu, orig_gpu),
                "FeatureDensity": eval_score_gpu(s_fd, dil_gpu, orig_gpu),
                "ASS": eval_score_gpu(ob["ass"], dil_gpu, orig_gpu),
                "EchoOOD_frz": eval_score_gpu(s_echo, dil_gpu, orig_gpu),
                "FrozenEcho": eval_score_gpu(s_fe, dil_gpu, orig_gpu),
            }

            # 2. Ablations (Tables VI-IX)
            for ab_name, ab_cfg in ablation_cfgs.items():
                s_ab, _ = FrozenEchoScorer(anc, ab_cfg).score_scene(feats, logits)
                m_res[ab_name] = eval_score_gpu(s_ab, dil_gpu, orig_gpu)

            # 3. Single-voxel outlier stress test (Table VIII): inject 1 extreme logit+feat outlier
            p_nz = torch.nonzero(y_hat_flat > 0, as_tuple=False)
            if p_nz.shape[0] > 0:
                ix, iy, iz = p_nz[0].tolist()
                l_out = logits.clone()
                l_out[ix, iy, iz] = l_out[ix, iy, iz] * 50.0 + 100.0
                s_out_rank, _ = FrozenEchoScorer(anc, FrozenEchoConfig(cue_norm="rank")).score_scene(feats, l_out)
                s_out_mm, _ = FrozenEchoScorer(anc, FrozenEchoConfig(cue_norm="minmax")).score_scene(feats, l_out)
                m_res["T8_outlier_rank"] = eval_score_gpu(s_out_rank, dil_gpu, orig_gpu)
                m_res["T8_outlier_minmax"] = eval_score_gpu(s_out_mm, dil_gpu, orig_gpu)

            # 4. Anchor budget beta_anc in {1%, 10%} over 10 seeds (Table IX)
            beta_auprc10 = {}
            for beta in (0.01, 0.10):
                vals_b = []
                for b_st in st["beta_states"][beta]:
                    sb_sc, _ = FrozenEchoScorer(b_st, FrozenEchoConfig()).score_scene(feats, logits)
                    gt_d, added = dil_gpu[5]
                    from frozenecho.gpu_metrics import compute_auprc_gpu
                    vals_b.append(compute_auprc_gpu(gt_d, sb_sc, added) * 100.0)
                beta_auprc10[str(beta)] = vals_b

            records.append({
                "idx": idx,
                "seq": seq,
                "host_latency_ms": lat_ms,
                "IoU": ssc["IoU"],
                "mIoU": ssc["mIoU"],
                "tail_mIoU": ssc["tail_mIoU"],
                "OR": occ_rec,
                "ood_vol": ood_vol,
                "ood_range_m": ood_range_m,
                "methods": m_res,
                "beta_auprc10": beta_auprc10,
            })

            if (idx - args.start + 1) % 25 == 0 or idx == end_idx - 1:
                done = idx - args.start + 1
                el = time.perf_counter() - t0
                fe10 = np.mean([r["methods"]["FrozenEcho"]["auprc_1.0"] for r in records])
                ec10 = np.mean([r["methods"]["EchoOOD_frz"]["auprc_1.0"] for r in records])
                print(f"[Eval Rank {args.rank}] {done}/{end_idx-args.start} ({el:.0f}s) | FrozenEcho={fe10:.2f} vs EchoOOD_frz={ec10:.2f}", flush=True)

    h.remove()
    payload = {
        "records": records,
        "self_masking_bins": {"edges": t_edges, "sum": sm_sum.tolist(), "cnt": sm_cnt.tolist()},
        "cls_exceedance": {"exc": cls_exc_cnt.tolist(), "tot": cls_tot_cnt.tolist()},
        "profiler": profiler_res,
    }
    with open(f"{OUT_DIR}/eval_shard_{args.rank}.json", "w") as f:
        json.dump(payload, f)
    print(f"[Eval Rank {args.rank}] DONE!", flush=True)


def phase_merge():
    recs = []
    sm_sum = None
    sm_cnt = None
    cls_exc = None
    cls_tot = None
    profiler = None
    for r in (0, 1):
        with open(f"{OUT_DIR}/eval_shard_{r}.json") as f:
            d = json.load(f)
        recs.extend(d["records"])
        s_s = np.array(d["self_masking_bins"]["sum"])
        s_c = np.array(d["self_masking_bins"]["cnt"])
        sm_sum = s_s if sm_sum is None else sm_sum + s_s
        sm_cnt = s_c if sm_cnt is None else sm_cnt + s_c
        ce = np.array(d["cls_exceedance"]["exc"])
        ct = np.array(d["cls_exceedance"]["tot"])
        cls_exc = ce if cls_exc is None else cls_exc + ce
        cls_tot = ct if cls_tot is None else cls_tot + ct
        if d.get("profiler"):
            profiler = d["profiler"]
    recs.sort(key=lambda x: x["idx"])

    print(f"=== MERGED Stage 1B: {len(recs)} VAA-KITTI scenes (Frozen SGN-S) ===")
    summary = {"n_scenes": len(recs), "methods": {}, "paired_vs_frozenecho": {}, "profiler": profiler}
    fe_vals_10 = [r["methods"]["FrozenEcho"]["auprc_1.0"] for r in recs]

    for m in recs[0]["methods"].keys():
        summary["methods"][m] = {}
        row = []
        for k in ("auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"):
            vals = [r["methods"][m][k] for r in recs]
            b = paired_scene_bootstrap(vals, n_resamples=1000, seed=42)
            summary["methods"][m][k] = b
            row.append(f"{k}={b['point']:.2f}±{b['half_width']:.2f}")
        if m != "FrozenEcho":
            pb = paired_scene_bootstrap(fe_vals_10, [r["methods"][m]["auprc_1.0"] for r in recs], n_resamples=1000, seed=42)
            summary["paired_vs_frozenecho"][m] = pb
        print(f"  {m:18s} | " + "  ".join(row))

    # Beta_anc summary (10 seeds)
    summary["beta_anc"] = {}
    for beta in ("0.01", "0.1"):
        seed_means = [float(np.mean([r["beta_auprc10"][beta][s] for r in recs])) for s in range(10)]
        summary["beta_anc"][beta] = {"mean": float(np.mean(seed_means)), "std": float(np.std(seed_means)), "seeds": seed_means}
        print(f"  beta_anc={beta:4s}      | AuPRC_1.0={np.mean(seed_means):.2f} ± {np.std(seed_means):.2f} (10 seeds)")

    # SSC, OR, Self-masking bins, Exceedance
    for k in ("IoU", "mIoU", "tail_mIoU", "OR", "host_latency_ms"):
        summary[k] = float(np.mean([r[k] for r in recs]))
    summary["self_masking_mean_delta"] = [float(sm_sum[i] / max(sm_cnt[i], 1)) for i in range(len(sm_sum))]
    summary["cls_exceedance_rate"] = [float(cls_exc[i] / max(cls_tot[i], 1)) for i in range(19)]
    print(f"  SSC & OR           | IoU={summary['IoU']:.2f} mIoU={summary['mIoU']:.2f} tail_mIoU={summary['tail_mIoU']:.2f} OR={summary['OR']:.2f} lat={summary['host_latency_ms']:.1f}ms")
    print(f"  Profiler           | {profiler}")

    with open(f"{OUT_DIR}/full_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_DIR}/full_results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["stream", "eval", "merge"], required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=500)
    args = p.parse_args()
    if args.phase == "stream":
        phase_stream(args)
    elif args.phase == "eval":
        phase_eval(args)
    else:
        phase_merge()
