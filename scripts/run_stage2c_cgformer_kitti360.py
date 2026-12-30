"""Stage 2C: Frozen CGFormer on VAA-KITTI-360 (500 scenes, 19 classes, 5-fold contiguous block LOSO)."""
import os, sys, glob, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
import mmdet3d_plugin
from mmdet3d.models import build_model
from mmdet3d_plugin.datasets.kitti360 import KITTI360Dataset

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, StreamingAnchorBuilder, FrozenEchoScorer
from frozenecho.baselines import score_output_baselines, score_feature_density, score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu
from frozenecho.metrics import compute_occupancy_recall

BASE = "/data/liwei/frozenecho_experiments"
VAA = f"{BASE}/data/VAA-KITTI360"
OUT_DIR = f"{BASE}/results/stage2c_cgformer_kitti360"
NUM_CLS = 19  # 0..18 (K_cls = 18 non-empty); OOD=20, ignore=255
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


class VAAKITTI360CGFormerDataset(KITTI360Dataset):
    def __init__(self, vaa_root, pipeline, camera_used, occ_size, pc_range):
        self.vaa_root = vaa_root
        super().__init__(
            data_root=vaa_root,
            stereo_depth_root=os.path.join(vaa_root, "sql_depth"),
            ann_file=os.path.join(vaa_root, "labels"),
            pipeline=pipeline,
            split="test",
            camera_used=camera_used,
            occ_size=occ_size,
            pc_range=pc_range,
            test_mode=True,
        )

    def load_annotations(self, ann_file=None):
        scans = []
        calib = self.read_calib()
        P2, P3, Tr = calib["P2"], calib["P3"], calib["Tr"]
        proj2, proj3 = P2 @ Tr, P3 @ Tr
        seq = "2013_05_28_drive_0009_sync"
        label_files = sorted(glob.glob(os.path.join(self.ann_file, seq, "*_1_1.npy")))
        for lf in label_files:
            fname = os.path.basename(lf)
            stem = fname[:-len("_1_1.npy")]
            img_path = os.path.join(self.data_root, "data_2d_raw", seq, "image", stem + ".png")
            if not os.path.exists(img_path):
                img_path = os.path.join(self.data_root, "data_2d_raw", seq, "image", stem + ".jpg")
            depth_path = os.path.join(self.stereo_depth_root, "sequences", seq, stem + "_disp.npy")
            scans.append({
                "img_2_path": img_path,
                "img_3_path": img_path,
                "sequence": seq,
                "frame_id": stem,
                "P2": P2,
                "P3": P3,
                "T_velo_2_cam": Tr,
                "proj_matrix_2": proj2,
                "proj_matrix_3": proj3,
                "voxel_path": lf,
                "stereo_depth_path": depth_path,
            })
        return scans


def to_device_batch(sample, device):
    img_inputs = [t.unsqueeze(0).to(device) if torch.is_tensor(t) else t for t in sample["img_inputs"]]
    gt_occ = sample["gt_occ"]
    if isinstance(gt_occ, np.ndarray):
        gt_occ = torch.from_numpy(gt_occ)
    gt_occ = gt_occ.unsqueeze(0).to(device)
    meta = {}
    for k, v in sample["img_metas"].items():
        if torch.is_tensor(v):
            meta[k] = v.unsqueeze(0).to(device)
        elif isinstance(v, np.ndarray):
            meta[k] = torch.from_numpy(v).unsqueeze(0).to(device)
        else:
            meta[k] = [v]
    return {"img_inputs": img_inputs, "img_metas": meta, "gt_occ": gt_occ}


def build_dataset_only():
    cg_root = f"{BASE}/upstream/CGFormer"
    cfg = Config.fromfile(f"{cg_root}/configs/CGFormer-Efficient-Swin-KITTI360.py")
    pipe = []
    for step in cfg.test_pipeline:
        if step["type"] == "CreateDepthFromLiDAR":
            continue
        s = dict(step)
        if s["type"] == "CollectData":
            s["meta_keys"] = [k for k in s["meta_keys"] if k != "gt_depths"]
        pipe.append(s)
    dataset = VAAKITTI360CGFormerDataset(
        vaa_root=VAA,
        pipeline=pipe,
        camera_used=cfg.data.test.camera_used,
        occ_size=cfg.data.test.occ_size,
        pc_range=cfg.data.test.pc_range,
    )
    return cfg, dataset


def build_cgformer_and_dataset():
    cfg, dataset = build_dataset_only()
    strip_pretrain(cfg.model)
    model = build_model(cfg.model)
    ckpt = torch.load(f"{BASE}/ckpts/cgformer/CGFormer-Efficient-Swin-KITTI360.ckpt", map_location="cpu")
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in ckpt["state_dict"].items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0, f"Key mismatch: miss={len(miss)} unexp={len(unexp)}"
    model = model.cuda().eval()
    return model, dataset


def forward_cgformer(model, sample):
    batch = to_device_batch(sample, torch.device("cuda:0"))
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    img_voxel_feats, _ = model.extract_img_feat(batch["img_inputs"], batch["img_metas"])
    voxel_feats_enc = model.occ_encoder(img_voxel_feats)
    if len(voxel_feats_enc) > 1:
        voxel_feats_enc = [voxel_feats_enc[0]]
    if type(voxel_feats_enc) is not list:
        voxel_feats_enc = [voxel_feats_enc]
    out = model.pts_bbox_head(
        voxel_feats=voxel_feats_enc,
        img_metas=batch["img_metas"],
        img_feats=None,
        gt_occ=batch["gt_occ"],
    )
    ev1.record()
    torch.cuda.synchronize()
    lat_ms = float(ev0.elapsed_time(ev1))

    logits_b = out["output_voxels"]
    target = batch["gt_occ"][0].long()
    vf = voxel_feats_enc[0]
    if tuple(vf.shape[2:]) != tuple(logits_b.shape[2:]):
        vf = F.interpolate(vf, size=logits_b.shape[2:], mode="trilinear", align_corners=True)
    logits = logits_b[0].permute(1, 2, 3, 0).contiguous().float()
    feats = vf[0].permute(1, 2, 3, 0).contiguous().float()
    return feats, logits, target, lat_ms


def run_stream(args):
    model, dataset = build_cgformer_and_dataset()
    end_idx = min(args.end, len(dataset))
    fold_builders = {}
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            fold = min(idx // (len(dataset) // N_FOLDS), N_FOLDS - 1)
            feats, logits, target, _ = forward_cgformer(model, dataset[idx])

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
                print(f"[Stage 2C Stream Rank {args.rank}] {done}/{end_idx - args.start} ({time.perf_counter()-t0:.0f}s)", flush=True)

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
    print(f"[Stage 2C Stream Rank {args.rank}] DONE", flush=True)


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
    model, dataset = build_cgformer_and_dataset()
    loso = assemble_loso()
    end_idx = min(args.end, len(dataset))
    recs = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            fold = min(idx // (len(dataset) // N_FOLDS), N_FOLDS - 1)
            st = loso[fold]
            feats, logits, target, lat_ms = forward_cgformer(model, dataset[idx])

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
                print(f"[Stage 2C Eval Rank {args.rank}] {done}/{end_idx - args.start} ({time.perf_counter()-t0:.0f}s) | FrozenEcho={m_fe:.2f} vs EchoOOD_frz={m_ec:.2f}", flush=True)

    with open(f"{OUT_DIR}/eval_shard_{args.rank}.json", "w") as f:
        json.dump(recs, f)
    print(f"[Stage 2C Eval Rank {args.rank}] DONE", flush=True)


def run_merge():
    recs = []
    for r in (0, 1):
        with open(f"{OUT_DIR}/eval_shard_{r}.json") as f:
            recs.extend(json.load(f))
    recs.sort(key=lambda x: x["idx"])
    methods = ["msp", "maxlogit", "entropy", "energy", "gen", "sml", "ass", "FeatureDensity", "EchoOOD_frz", "FrozenEcho"]
    metrics = ["auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"]
    summary = {"n_scenes": len(recs), "methods": {}}
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(recs), size=(1000, len(recs)))
    print(f"=== MERGED Stage 2C: {len(recs)} VAA-KITTI-360 scenes (Frozen CGFormer, 5-fold LOSO) ===")
    for m in methods:
        summary["methods"][m] = {}
        parts = []
        for k in metrics:
            vals = np.array([r[m][k] for r in recs], dtype=np.float64)
            mean = float(vals.mean())
            bmeans = vals[idx_boot].mean(axis=1)
            lo, hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
            half = 0.5 * (hi - lo)
            summary["methods"][m][k] = {"mean": mean, "ci95_lo": lo, "ci95_hi": hi, "half": half}
            parts.append(f"{k}={mean:.2f}±{half:.2f}")
        print(f"  {m:16s} | " + "  ".join(parts))

    inter = np.sum([r["ssc"]["inter"] for r in recs], axis=0)
    union = np.sum([r["ssc"]["union"] for r in recs], axis=0)
    tp = sum(r["ssc"]["occ_tp"] for r in recs)
    fp = sum(r["ssc"]["occ_fp"] for r in recs)
    fn = sum(r["ssc"]["occ_fn"] for r in recs)
    iou = 100.0 * tp / max(tp + fp + fn, 1)
    cls_iou = [100.0 * inter[c] / max(union[c], 1) for c in range(1, NUM_CLS)]
    miou = float(np.mean(cls_iou))
    or_mean = float(np.mean([r["or"] for r in recs]))
    lat_mean = float(np.mean([r["lat_ms"] for r in recs]))
    summary["ssc"] = {"IoU": iou, "mIoU": miou, "OR": or_mean, "lat_ms": lat_mean, "per_class_iou": cls_iou}
    print(f"  {'SSC & OR':16s} | IoU={iou:.2f} mIoU={miou:.2f} OR={or_mean:.2f} lat={lat_mean:.1f}ms")
    with open(f"{OUT_DIR}/full_results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["check", "stream", "eval", "merge"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=250)
    args = ap.parse_args()
    if args.phase == "check":
        _, ds = build_dataset_only()
        s0 = ds[0]
        print(f"Stage 2C Dataset Check OK: len={len(ds)}, keys={list(s0.keys())}, gt_occ={np.asarray(s0['gt_occ']).shape}")
    elif args.phase == "stream":
        run_stream(args)
    elif args.phase == "eval":
        run_eval(args)
    else:
        run_merge()
