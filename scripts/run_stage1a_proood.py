import os, sys, json, time, argparse, importlib, pkgutil
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
import projects.mmdet3d_plugin as plugin

for _, modname, _ in pkgutil.walk_packages(plugin.__path__, plugin.__name__ + "."):
    try:
        importlib.import_module(modname)
    except Exception:
        pass

from frozenecho.core import StreamingAnchorBuilder
from frozenecho.baselines import score_output_baselines
from frozenecho.metrics import (
    SEMKITTI_TAIL_CLASSES,
    dilate_ood_target,
    compute_auprc_vectorized,
    compute_auroc_and_fpr95,
    compute_occupancy_recall,
    compute_closed_set_ssc,
    paired_scene_bootstrap,
)

def strip_pretrain(obj):
    if isinstance(obj, dict):
        obj.pop("init_cfg", None)
        obj.pop("pretrained", None)
        for v in obj.values():
            strip_pretrain(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_pretrain(v)

def eval_one_score(score_np, dil_dict, orig_gt):
    # Evaluate AuPRC at r in {4 (0.8m), 5 (1.0m), 6 (1.2m)} and AuROC/FPR95 on original GT
    res = {}
    for r, tag in [(4, "auprc_0.8"), (5, "auprc_1.0"), (6, "auprc_1.2")]:
        gt_d, added = dil_dict[r]
        mask = (gt_d == 0) | (gt_d == 1)
        val, _ = compute_auprc_vectorized(gt_d[mask], score_np[mask], fix_count=added)
        res[tag] = float(val * 100.0)
    mask0 = (orig_gt == 0) | (orig_gt == 1)
    auroc, fpr95 = compute_auroc_and_fpr95(score_np[mask0], orig_gt[mask0])
    res["auroc"] = float(auroc * 100.0)
    res["fpr95"] = float(fpr95 * 100.0)
    return res

def run_worker(args):
    BASE = "/data/liwei/frozenecho_experiments"
    VAA = f"{BASE}/data/VAA-KITTI/VAA-KITTIv2"
    cfg = Config.fromfile(f"{BASE}/upstream/ProOOD/projects/configs/sgn/proood-ood-vaakitti.py")
    strip_pretrain(cfg.model)

    ds_cfg = cfg.data.test.copy()
    ds_cfg["data_root"] = VAA
    ds_cfg["preprocess_root"] = f"{VAA}/dataset"
    ds_cfg["test_mode"] = True
    dataset = build_dataset(ds_cfg)

    model = build_model(cfg.model)
    ckpt = torch.load(f"{BASE}/ckpts/proood/proood_sgn_sql_ood.pth", map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model = model.cuda().eval()

    hook_box = {}
    def _pre_hook(_mod, inp):
        hook_box["feat"] = inp[0].detach()
    handle = model.pts_bbox_head.ssc_header.register_forward_pre_hook(_pre_hook)

    from mmcv.parallel import collate
    n_total = len(dataset)
    start_idx = args.start
    end_idx = min(args.end, n_total)
    print(f"[Rank {args.rank}] Running scenes [{start_idx}, {end_idx}) / {n_total} on GPU", flush=True)

    seq_builders = {}
    scene_records = []
    t_all = time.perf_counter()

    with torch.no_grad():
        for idx in range(start_idx, end_idx):
            sample = dataset[idx]
            batch = collate([sample], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = model(return_loss=False, rescale=True, **data_gpu)
            ev1.record()
            torch.cuda.synchronize()
            lat_ms = float(ev0.elapsed_time(ev1))

            item = out[0] if isinstance(out, list) else out
            logits = item["output_voxels"][0].permute(1, 2, 3, 0).contiguous().float()  # [256,256,32,20]
            target = item["target_voxels"][0].long()                                     # [256,256,32]
            ood_pred = item["ood_pred"][0].float()                                       # [256,256,32]
            feats = hook_box["feat"][0].permute(1, 2, 3, 0).contiguous().float()         # [256,256,32,64]

            # Identify sequence name for strict Leave-One-Sequence-Out anchor streaming
            seq_name = "unknown"
            if hasattr(dataset, "scans") and idx < len(dataset.scans):
                sc = dataset.scans[idx]
                seq_name = str(sc.get("sequence", sc.get("seq", "unknown")))
            if seq_name not in seq_builders:
                seq_builders[seq_name] = StreamingAnchorBuilder(
                    num_classes=19, feat_dim=feats.shape[-1], device=torch.device("cuda:0"), track_baseline_stats=True
                )
            seq_builders[seq_name].update(feats, target, logits=logits, ignore_label=255)

            # Prepare dilated GTs once per scene
            dil_dict = {}
            orig_gt = None
            for r in (4, 5, 6):
                gt_d, gt_o, added = dilate_ood_target(target, dilation_radius=r, anomaly_label=20, ignore_label=255)
                dil_dict[r] = (gt_d, added)
                if orig_gt is None:
                    orig_gt = gt_o

            # Closed-set SSC & Occupancy Recall
            y_pred_np = logits.argmax(dim=-1).cpu().numpy()
            y_true_np = target.cpu().numpy()
            ssc = compute_closed_set_ssc(y_pred_np, y_true_np, num_classes=19, tail_classes=SEMKITTI_TAIL_CLASSES)
            occ_rec = compute_occupancy_recall(y_pred_np, orig_gt) * 100.0

            # Evaluate ProOOD native + output-space baselines + ASS
            ob = score_output_baselines(logits)
            methods = {
                "ProOOD_native": ood_pred.cpu().numpy(),
                "MSP": ob["msp"].cpu().numpy(),
                "MaxLogit": ob["maxlogit"].cpu().numpy(),
                "Entropy": ob["entropy"].cpu().numpy(),
                "Energy": ob["energy"].cpu().numpy(),
                "GEN": ob["gen"].cpu().numpy(),
                "ASS": ob["ass"].cpu().numpy(),
            }
            m_res = {m: eval_one_score(sc_np, dil_dict, orig_gt) for m, sc_np in methods.items()}

            scene_records.append({
                "idx": idx,
                "seq": seq_name,
                "host_latency_ms": lat_ms,
                "IoU": ssc["IoU"],
                "mIoU": ssc["mIoU"],
                "tail_mIoU": ssc["tail_mIoU"],
                "OR": occ_rec,
                "methods": m_res,
            })

            if (idx - start_idx + 1) % 25 == 0 or idx == end_idx - 1:
                done = idx - start_idx + 1
                el = time.perf_counter() - t_all
                p10 = np.mean([r["methods"]["ProOOD_native"]["auprc_1.0"] for r in scene_records])
                roc = np.mean([r["methods"]["ProOOD_native"]["auroc"] for r in scene_records])
                print(f"[Rank {args.rank}] {done}/{end_idx-start_idx} ({el:.0f}s) | running ProOOD AuPRC_1.0={p10:.2f} AuROC={roc:.2f}", flush=True)

    handle.remove()
    out_dir = f"{BASE}/results/stage1a_proood_vaakitti"
    with open(f"{out_dir}/shard_{args.rank}.json", "w") as f:
        json.dump(scene_records, f)

    # Save per-sequence anchor raw accumulators for strict LOSO
    anc_dump = {}
    for sname, b in seq_builders.items():
        anc_dump[sname] = {
            "u": b.u.cpu(), "counts": b.counts.cpu(), "num_scenes": b.num_scenes,
            "raw_feat_sum": b.raw_feat_sum.cpu(), "raw_feat_sq_sum": b.raw_feat_sq_sum.cpu(),
            "max_logit_sum": b.max_logit_sum.cpu(), "max_logit_sq_sum": b.max_logit_sq_sum.cpu(),
            "pred_counts": b.pred_counts.cpu(),
        }
    torch.save(anc_dump, f"{out_dir}/anchors_shard_{args.rank}.pt")
    print(f"[Rank {args.rank}] DONE! Saved {len(scene_records)} scenes.", flush=True)

def merge_shards():
    BASE = "/data/liwei/frozenecho_experiments"
    out_dir = f"{BASE}/results/stage1a_proood_vaakitti"
    recs = []
    for r in (0, 1):
        with open(f"{out_dir}/shard_{r}.json") as f:
            recs.extend(json.load(f))
    recs.sort(key=lambda x: x["idx"])
    print(f"=== MERGED Stage 1A: {len(recs)} VAA-KITTI scenes (ProOOD +SGN) ===")
    summary = {"n_scenes": len(recs), "methods": {}}
    for m in recs[0]["methods"].keys():
        summary["methods"][m] = {}
        row = []
        for k in ("auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"):
            vals = [r["methods"][m][k] for r in recs]
            b = paired_scene_bootstrap(vals, n_resamples=1000, seed=42)
            summary["methods"][m][k] = b
            row.append(f"{k}={b['point']:.2f}±{b['half_width']:.2f}")
        print(f"  {m:14s} | " + "  ".join(row))
    for k in ("IoU", "mIoU", "tail_mIoU", "OR", "host_latency_ms"):
        vals = [r[k] for r in recs]
        summary[k] = float(np.mean(vals))
    print(f"  SSC & OR       | IoU={summary['IoU']:.2f}  mIoU={summary['mIoU']:.2f}  tail_mIoU={summary['tail_mIoU']:.2f}  OR={summary['OR']:.2f}  lat={summary['host_latency_ms']:.1f}ms")
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=500)
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge_shards()
    else:
        run_worker(args)
