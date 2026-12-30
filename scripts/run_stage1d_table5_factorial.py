"""Stage 1D: Table V 2x2 factorial Retrained arm (ProOOD+SGN x {EchoOOD, FrozenEcho}) on VAA-KITTI (500 scenes)."""
import os, sys, json, time, argparse, importlib, pkgutil
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
import projects.mmdet3d_plugin as plugin

for _, modname, _ in pkgutil.walk_packages(plugin.__path__, plugin.__name__ + "."):
    try:
        importlib.import_module(modname)
    except Exception:
        pass

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, FrozenEchoScorer
from frozenecho.baselines import score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu, compute_auprc_gpu
from frozenecho.metrics import SEMKITTI_TAIL_CLASSES, paired_scene_bootstrap

BASE = "/data/liwei/frozenecho_experiments"
VAA = f"{BASE}/data/VAA-KITTI/VAA-KITTIv2"
ANC_DIR = f"{BASE}/results/stage1a_proood_vaakitti"
OUT_DIR = f"{BASE}/results/stage1d_table5_retrained"


def strip_pretrain(obj):
    if isinstance(obj, dict):
        obj.pop("init_cfg", None)
        obj.pop("pretrained", None)
        for v in obj.values():
            strip_pretrain(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_pretrain(v)


def assemble_proood_loso():
    seq_agg = {}
    for r in (0, 1):
        d = torch.load(f"{ANC_DIR}/anchors_shard_{r}.pt", map_location="cpu")
        for s, st in d.items():
            if s not in seq_agg:
                seq_agg[s] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            else:
                for k, v in st.items():
                    seq_agg[s][k] = seq_agg[s][k] + v
    seqs = sorted(seq_agg.keys())
    loso = {}
    for hold in seqs:
        others = [s for s in seqs if s != hold]
        u = sum(seq_agg[s]["u"] for s in others)
        cnt = sum(seq_agg[s]["counts"] for s in others)
        n_sc = sum(seq_agg[s]["num_scenes"] for s in others)
        rf_sum = sum(seq_agg[s]["raw_feat_sum"] for s in others)
        valid = cnt > 0
        un = u.norm(dim=-1)
        anchors = torch.zeros_like(u)
        conc = torch.zeros((19,), dtype=torch.float32)
        anchors[valid] = u[valid] / un[valid].clamp(min=1e-8).unsqueeze(-1)
        conc[valid] = (un[valid] / cnt[valid].float()).clamp(0.0, 1.0)
        c_safe = cnt.clamp(min=1).double().unsqueeze(-1)
        loso[hold] = {
            "anchor_state": OfflineAnchorState(anchors=anchors.cuda(), concentrations=conc.cuda(), valid=valid.cuda(), counts=cnt.cuda(), num_scenes=n_sc),
            "feat_mean": (rf_sum / c_safe).float().cuda(),
            "feat_valid": valid.cuda(),
        }
    return loso


def eval_support_subsets(score_f32, dil_gpu, y_hat, tail_mask_cls):
    """Evaluate AuPRC_1.0 on full, common-class predicted support, and tail-class predicted support."""
    gt_d5, added5 = dil_gpu[5]
    # Full
    full = compute_auprc_gpu(gt_d5, score_f32, added5) * 100.0
    # Common vs tail predicted non-empty voxels (keep all OOD GT positives + only common/tail negatives)
    is_tail_pred = tail_mask_cls[y_hat.clamp(0, 19)]
    is_comm_pred = (y_hat > 0) & (~is_tail_pred)

    def masked_auprc(keep_mask):
        gt_sub = torch.full_like(gt_d5, 255)
        pos_m = (gt_d5 == 1) & keep_mask
        neg_m = (gt_d5 == 0) & keep_mask
        if int(pos_m.sum().item()) == 0 or int(neg_m.sum().item()) == 0:
            return float("nan")
        gt_sub[pos_m] = 1
        gt_sub[neg_m] = 0
        return compute_auprc_gpu(gt_sub, score_f32, 0) * 100.0

    return {
        "full": full,
        "common": masked_auprc(is_comm_pred),
        "tail": masked_auprc(is_tail_pred),
    }


def run_worker(args):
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

    loso = assemble_proood_loso()
    hook_box = {}
    h = model.pts_bbox_head.ssc_header.register_forward_pre_hook(lambda _m, inp: hook_box.update(feat=inp[0].detach()))

    tail_mask_cls = torch.zeros(20, dtype=torch.bool, device="cuda:0")
    for c in SEMKITTI_TAIL_CLASSES:
        tail_mask_cls[c] = True

    end_idx = min(args.end, len(dataset))
    print(f"[Stage 1D Rank {args.rank}] [{args.start}, {end_idx}) / {len(dataset)}", flush=True)
    recs = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            batch = collate([dataset[idx]], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]
            out = model(return_loss=False, rescale=True, **data_gpu)
            item = out[0] if isinstance(out, list) else out
            logits = item["output_voxels"][0].permute(1, 2, 3, 0).contiguous().float()
            target = item["target_voxels"][0].long()
            ood_pred = item["ood_pred"][0].float()
            feats = hook_box["feat"][0].permute(1, 2, 3, 0).contiguous().float()

            seq = str(dataset.scans[idx].get("sequence", "unknown")) if hasattr(dataset, "scans") else "unknown"
            st = loso[seq]
            s_fe, _ = FrozenEchoScorer(st["anchor_state"], FrozenEchoConfig()).score_scene(feats, logits)
            s_echo = score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])

            dil_gpu = {}
            orig_gpu = None
            for r in (4, 5, 6):
                gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=r)
                dil_gpu[r] = (gt_d, added)
                if orig_gpu is None:
                    orig_gpu = gt_o

            y_hat = logits.argmax(dim=-1)
            recs.append({
                "idx": idx, "seq": seq,
                "ProOOD_native": eval_score_gpu(ood_pred, dil_gpu, orig_gpu),
                "Retrained_EchoOOD": eval_score_gpu(s_echo, dil_gpu, orig_gpu),
                "Retrained_FrozenEcho": eval_score_gpu(s_fe, dil_gpu, orig_gpu),
                "support_ProOOD_native": eval_support_subsets(ood_pred, dil_gpu, y_hat, tail_mask_cls),
                "support_Retrained_FrozenEcho": eval_support_subsets(s_fe, dil_gpu, y_hat, tail_mask_cls),
            })
            if (idx - args.start + 1) % 50 == 0 or idx == end_idx - 1:
                fe10 = np.nanmean([r["Retrained_FrozenEcho"]["auprc_1.0"] for r in recs])
                pr10 = np.nanmean([r["ProOOD_native"]["auprc_1.0"] for r in recs])
                print(f"[Stage 1D Rank {args.rank}] {idx-args.start+1}/{end_idx-args.start} ({time.perf_counter()-t0:.0f}s) | Retr+FrozenEcho={fe10:.2f} vs ProOOD_native={pr10:.2f}", flush=True)

    h.remove()
    with open(f"{OUT_DIR}/shard_{args.rank}.json", "w") as f:
        json.dump(recs, f)
    print(f"[Stage 1D Rank {args.rank}] DONE!", flush=True)


def merge():
    recs = []
    for r in (0, 1):
        with open(f"{OUT_DIR}/shard_{r}.json") as f:
            recs.extend(json.load(f))
    recs.sort(key=lambda x: x["idx"])
    print(f"=== MERGED Stage 1D (Table V Retrained Arm, {len(recs)} VAA-KITTI scenes) ===")
    summary = {"n_scenes": len(recs), "methods": {}, "support": {}}
    for m in ("ProOOD_native", "Retrained_EchoOOD", "Retrained_FrozenEcho"):
        summary["methods"][m] = {}
        row = []
        for k in ("auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"):
            b = paired_scene_bootstrap([r[m][k] for r in recs], n_resamples=1000, seed=42)
            summary["methods"][m][k] = b
            row.append(f"{k}={b['point']:.2f}±{b['half_width']:.2f}")
        print(f"  {m:22s} | " + "  ".join(row))
    for sk in ("support_ProOOD_native", "support_Retrained_FrozenEcho"):
        summary["support"][sk] = {}
        for sub in ("full", "common", "tail"):
            summary["support"][sk][sub] = paired_scene_bootstrap([r[sk][sub] for r in recs], n_resamples=1000, seed=42)
        print(f"  {sk:28s} | full={summary['support'][sk]['full']['point']:.2f}  common={summary['support'][sk]['common']['point']:.2f}  tail={summary['support'][sk]['tail']['point']:.2f}")
    with open(f"{OUT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=500)
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge()
    else:
        run_worker(args)
