"""Stage 2B: Frozen SGN-S on VAA-KITTI-360 (500 scenes, 19 classes, 5-fold contiguous block LOSO)."""
import os, sys, glob, json, time, argparse, importlib, importlib.util, pkgutil
import numpy as np
import torch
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

_vaa360_files = sorted(glob.glob("/data/liwei/frozenecho_experiments/upstream/ProOOD/projects/mmdet3d_plugin/datasets/*kitti360*ood*.py"))
assert _vaa360_files, "kitti360 ood dataset file not found in ProOOD"
_spec = importlib.util.spec_from_file_location("proood_vaa_kitti360_ood", _vaa360_files[0])
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, StreamingAnchorBuilder, FrozenEchoScorer
from frozenecho.baselines import score_output_baselines, score_feature_density, score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu
from frozenecho.metrics import compute_occupancy_recall, compute_closed_set_ssc, paired_scene_bootstrap

BASE = "/data/liwei/frozenecho_experiments"
VAA360 = f"{BASE}/data/VAA-KITTI360/"
OUT_DIR = f"{BASE}/results/stage2b_sgn_kitti360"
NUM_CLS = 19
N_FOLDS = 5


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
    model_cfg = Config.fromfile(f"{BASE}/upstream/SGN/projects/configs/sgn/sgn-S-one-stage-guidance-kitti360.py")
    strip_pretrain(model_cfg.model)
    ds_root_cfg = Config.fromfile(f"{BASE}/upstream/ProOOD/projects/configs/sgn/proood-ood-vaakitti360.py")
    ds_cfg = ds_root_cfg.data.test.copy()
    ds_cfg["data_root"] = VAA360
    ds_cfg["preprocess_root"] = VAA360
    dataset = build_dataset(ds_cfg)

    model = build_model(model_cfg.model, test_cfg=model_cfg.get("test_cfg"))
    ckpt = torch.load(f"{BASE}/ckpts/sgn/sgn_s_kitti360.pth", map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model = model.cuda().eval()
    return model, dataset


import torch.nn.functional as F


def extract_sgn(model, data_gpu, hook_box):
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = model(return_loss=False, rescale=True, **data_gpu)
    ev1.record()
    torch.cuda.synchronize()
    lat_ms = float(ev0.elapsed_time(ev1))

    item = out[0] if isinstance(out, list) else out
    logits_b = item["output_voxels"]
    target = item["target_voxels"][0].long()
    f_raw = hook_box["feat"]
    if tuple(f_raw.shape[2:]) != tuple(logits_b.shape[2:]):
        f_raw = F.interpolate(f_raw, size=logits_b.shape[2:], mode="trilinear", align_corners=True)
    logits = logits_b[0].permute(1, 2, 3, 0).contiguous().float()
    feats = f_raw[0].permute(1, 2, 3, 0).contiguous().float()
    return feats, logits, target, lat_ms


def run_stream(args):
    model, dataset = build_sgn_and_dataset()
    hook_box = {}
    model.pts_bbox_head.ssc_header.register_forward_pre_hook(lambda _m, inp: hook_box.update(feat=inp[0].detach()))

    end_idx = min(args.end, len(dataset))
    fold_builders = {}
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            fold = min(idx // (len(dataset) // N_FOLDS), N_FOLDS - 1)
            batch = collate([dataset[idx]], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]
            feats, logits, target, _ = extract_sgn(model, data_gpu, hook_box)

            if fold not in fold_builders:
                fold_builders[fold] = StreamingAnchorBuilder(
                    num_classes=NUM_CLS - 1,
                    feat_dim=feats.shape[-1],
                    device=torch.device("cuda:0"),
                    track_baseline_stats=True,
                )
            fold_builders[fold].update(feats, target, logits=logits, ignore_label=255)

            done = idx - args.start + 1
            if done % 50 == 0 or idx == end_idx - 1:
                print(f"[Stage 2B Stream Rank {args.rank}] {done}/{end_idx - args.start} ({time.perf_counter()-t0:.0f}s)", flush=True)

    payload = {}
    for fold, b in fold_builders.items():
        payload[fold] = {
            "u": b.u.cpu(),
            "counts": b.counts.cpu(),
            "num_scenes": int(b.num_scenes),
            "raw_feat_sum": b.raw_feat_sum.cpu(),
            "raw_feat_sq_sum": b.raw_feat_sq_sum.cpu(),
            "max_logit_sum": b.max_logit_sum.cpu(),
            "max_logit_sq_sum": b.max_logit_sq_sum.cpu(),
            "pred_counts": b.pred_counts.cpu(),
        }
    torch.save(payload, f"{OUT_DIR}/stream_shard_{args.rank}.pt")
    print(f"[Stage 2B Stream Rank {args.rank}] DONE", flush=True)


def assemble_loso():
    s0 = torch.load(f"{OUT_DIR}/stream_shard_0.pt", map_location="cpu")
    s1 = torch.load(f"{OUT_DIR}/stream_shard_1.pt", map_location="cpu")
    merged = {}
    for fold in range(N_FOLDS):
        parts = [p[fold] for p in (s0, s1) if fold in p]
        merged[fold] = {k: sum(p[k] for p in parts) for k in parts[0].keys()}
    loso = {}
    for hold in range(N_FOLDS):
        others = [merged[f] for f in range(N_FOLDS) if f != hold]
        u_sum = sum(o["u"] for o in others)
        cnt = sum(o["counts"] for o in others)
        n_sc = sum(o["num_scenes"] for o in others)
        valid = cnt > 0
        norms = u_sum.norm(dim=-1, keepdim=True)
        anchors = torch.where(valid.unsqueeze(-1), u_sum / norms.clamp(min=1e-8), torch.zeros_like(u_sum)).float()
        conc = torch.where(valid, (norms.squeeze(-1) / cnt.clamp(min=1).float()).clamp(0.0, 1.0), torch.zeros_like(norms.squeeze(-1))).float()

        r_sum = sum(o["raw_feat_sum"] for o in others)
        r_sq = sum(o["raw_feat_sq_sum"] for o in others)
        r_safe = cnt.clamp(min=1).unsqueeze(-1).double()
        r_mean = (r_sum / r_safe).float()
        r_var = (r_sq / r_safe - (r_sum / r_safe) ** 2).clamp(min=1e-4).float()

        l_sum = sum(o["max_logit_sum"] for o in others)
        l_sq = sum(o["max_logit_sq_sum"] for o in others)
        l_cnt = sum(o["pred_counts"] for o in others)
        l_safe = l_cnt.clamp(min=1).double()
        l_mean = (l_sum / l_safe).float()
        l_std = (l_sq / l_safe - (l_sum / l_safe) ** 2).clamp(min=1e-4).sqrt().float()

        loso[hold] = {
            "anchor_state": OfflineAnchorState(
                anchors=anchors.cuda(),
                concentrations=conc.cuda(),
                valid=valid.cuda(),
                counts=cnt.cuda(),
                num_scenes=n_sc,
            ),
            "feat_mean": r_mean.cuda(),
            "feat_var": r_var.cuda(),
            "feat_valid": valid.cuda(),
            "sml_mean": l_mean.cuda(),
            "sml_std": l_std.cuda(),
        }
    return loso


def run_eval(args):
    model, dataset = build_sgn_and_dataset()
    hook_box = {}
    model.pts_bbox_head.ssc_header.register_forward_pre_hook(lambda _m, inp: hook_box.update(feat=inp[0].detach()))
    loso = assemble_loso()

    end_idx = min(args.end, len(dataset))
    recs = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            fold = min(idx // (len(dataset) // N_FOLDS), N_FOLDS - 1)
            st = loso[fold]
            batch = collate([dataset[idx]], samples_per_gpu=1)
            data_gpu = scatter(batch, [0])[0]
            feats, logits, target, lat_ms = extract_sgn(model, data_gpu, hook_box)

            dil_gpu = {}
            orig_gpu = None
            for r in (4, 5, 6):
                gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=r)
                dil_gpu[r] = (gt_d, added)
                if orig_gpu is None:
                    orig_gpu = gt_o

            scores = score_output_baselines(logits, sml_mean=st["sml_mean"], sml_std=st["sml_std"])
            scores["FeatureDensity"] = score_feature_density(feats, logits, st["feat_mean"], st["feat_var"], feat_valid=st["feat_valid"])
            scores["EchoOOD_frz"] = score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])
            s_fe, _ = FrozenEchoScorer(st["anchor_state"], FrozenEchoConfig()).score_scene(feats, logits)
            scores["FrozenEcho"] = s_fe

            rec = {"idx": idx, "fold": fold, "lat_ms": lat_ms}
            for name, sc in scores.items():
                rec[name] = eval_score_gpu(sc, dil_gpu, orig_gpu)

            y_hat_np = logits.argmax(dim=-1).cpu().numpy()
            tgt_np = target.cpu().numpy()
            rec["or"] = compute_occupancy_recall(y_hat_np, tgt_np)
            valid = (tgt_np != 255) & (tgt_np != 20)
            yh_v, tg_v = y_hat_np[valid], tgt_np[valid]
            inter = [int(((yh_v == c) & (tg_v == c)).sum()) for c in range(NUM_CLS)]
            union = [int(((yh_v == c) | (tg_v == c)).sum()) for c in range(NUM_CLS)]
            p_occ, t_occ = (yh_v > 0), (tg_v > 0)
            rec["ssc"] = {
                "inter": inter, "union": union,
                "occ_tp": int((p_occ & t_occ).sum()),
                "occ_fp": int((p_occ & (~t_occ)).sum()),
                "occ_fn": int(((~p_occ) & t_occ).sum()),
            }
            recs.append(rec)

            done = idx - args.start + 1
            if done % 50 == 0 or idx == end_idx - 1:
                m_fe = np.mean([r["FrozenEcho"]["auprc_1.0"] for r in recs])
                m_ec = np.mean([r["EchoOOD_frz"]["auprc_1.0"] for r in recs])
                print(f"[Stage 2B Eval Rank {args.rank}] {done}/{end_idx - args.start} ({time.perf_counter()-t0:.0f}s) | FrozenEcho={m_fe:.2f} vs EchoOOD_frz={m_ec:.2f}", flush=True)

    with open(f"{OUT_DIR}/eval_shard_{args.rank}.json", "w") as f:
        json.dump(recs, f)
    print(f"[Stage 2B Eval Rank {args.rank}] DONE", flush=True)


def run_merge():
    rows = json.load(open(f"{OUT_DIR}/eval_shard_0.json")) + json.load(open(f"{OUT_DIR}/eval_shard_1.json"))
    rows.sort(key=lambda r: r["idx"])
    methods = ["MSP", "MaxLogit", "Entropy", "Energy", "GEN", "SML", "FeatureDensity", "ASS", "EchoOOD_frz", "FrozenEcho"]
    summary = {"n_scenes": len(rows), "methods": {}}
    print(f"=== MERGED Stage 2B: {len(rows)} VAA-KITTI-360 scenes (Frozen SGN-S, 5-fold block LOSO) ===")
    for m in methods:
        if m not in rows[0]:
            continue
        ms = {}
        for k in ["auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"]:
            vals = np.array([r[m][k] for r in rows], dtype=np.float64)
            rng = np.random.default_rng(42)
            b_idx = rng.integers(0, len(vals), size=(1000, len(vals)))
            b_means = vals[b_idx].mean(axis=1)
            lo, hi = np.percentile(b_means, [2.5, 97.5])
            ms[k] = {"mean": float(vals.mean()), "ci95": float(0.5 * (hi - lo))}
        summary["methods"][m] = ms
        print(f"  {m:16s} | auprc_0.8={ms['auprc_0.8']['mean']:.2f}±{ms['auprc_0.8']['ci95']:.2f}  "
              f"auprc_1.0={ms['auprc_1.0']['mean']:.2f}±{ms['auprc_1.0']['ci95']:.2f}  "
              f"auprc_1.2={ms['auprc_1.2']['mean']:.2f}±{ms['auprc_1.2']['ci95']:.2f}  "
              f"auroc={ms['auroc']['mean']:.2f}±{ms['auroc']['ci95']:.2f}  "
              f"fpr95={ms['fpr95']['mean']:.2f}±{ms['fpr95']['ci95']:.2f}")
    inter = np.sum([r["ssc"]["inter"] for r in rows], axis=0)
    union = np.sum([r["ssc"]["union"] for r in rows], axis=0)
    tp = sum(r["ssc"]["occ_tp"] for r in rows)
    fp = sum(r["ssc"]["occ_fp"] for r in rows)
    fn = sum(r["ssc"]["occ_fn"] for r in rows)
    iou = float(tp / max(tp + fp + fn, 1) * 100.0)
    cls_iou = [float(inter[c] / union[c] * 100.0) for c in range(1, NUM_CLS) if union[c] > 0]
    miou = float(np.mean(cls_iou))
    or_val = float(np.mean([r["or"] for r in rows]) * 100.0)
    lat = float(np.mean([r["lat_ms"] for r in rows]))
    summary["ssc"] = {"iou": iou, "miou": miou, "or": or_val, "lat_ms": lat}
    print(f"  SSC & OR         | IoU={iou:.2f} mIoU={miou:.2f} OR={or_val:.2f} lat={lat:.1f}ms")
    json.dump(summary, open(f"{OUT_DIR}/full_results.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["stream", "eval", "merge"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    args = ap.parse_args()
    if args.phase == "stream":
        run_stream(args)
    elif args.phase == "eval":
        run_eval(args)
    else:
        run_merge()
