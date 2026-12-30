"""Stage 1C: Frozen CGFormer on VAA-KITTI (500 scenes) — All 9 baselines + FrozenEcho + SSC/OR/Profiler."""
import os, sys, glob, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
import mmdet3d_plugin
from mmdet3d.models import build_model
from mmdet3d_plugin.datasets.semantic_kitti import SemanticKITTIDataset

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
OUT_DIR = f"{BASE}/results/stage1c_cgformer_vaakitti"


def strip_pretrain(obj):
    if isinstance(obj, dict):
        obj.pop("init_cfg", None)
        obj.pop("pretrained", None)
        for v in obj.values():
            strip_pretrain(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_pretrain(v)


class VAAKITTICGFormerDataset(SemanticKITTIDataset):
    def __init__(self, vaa_root, pipeline, camera_used, occ_size, pc_range):
        self.vaa_root = vaa_root
        self.vaa_seqs = ["07_VAA", "09_VAA", "10_VAA"]
        super().__init__(
            data_root=os.path.join(vaa_root, "dataset"),
            stereo_depth_root=os.path.join(vaa_root, "sequences_sql_depth"),
            ann_file=os.path.join(vaa_root, "labels"),
            pipeline=pipeline,
            split="val",
            camera_used=camera_used,
            occ_size=occ_size,
            pc_range=pc_range,
            test_mode=True,
        )

    def load_annotations(self, ann_file=None):
        scans = []
        for seq in self.vaa_seqs:
            calib = self.read_calib(os.path.join(self.data_root, "sequences", seq, "calib.txt"))
            P2, P3, Tr = calib["P2"], calib["P3"], calib["Tr"]
            proj2, proj3 = P2 @ Tr, P3 @ Tr
            label_files = sorted(glob.glob(os.path.join(self.ann_file, seq, "*_1_1.npy")))
            for lf in label_files:
                fname = os.path.basename(lf)
                stem = fname[:-len("_1_1.npy")]
                img_path = os.path.join(self.data_root, "sequences", seq, "image", stem + ".png")
                if not os.path.exists(img_path):
                    img_path = os.path.join(self.data_root, "sequences", seq, "image", stem + ".jpg")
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
    """Wrap a single CGFormer dataset sample into batch-size-1 GPU data_dict."""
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


def build_cgformer_and_dataset():
    cg_root = f"{BASE}/upstream/CGFormer"
    cfg = Config.fromfile(f"{cg_root}/configs/CGFormer-Efficient-Swin-SemanticKITTI.py")
    strip_pretrain(cfg.model)

    # Filter test_pipeline: omit CreateDepthFromLiDAR & gt_depths (not needed at inference)
    pipe = []
    for step in cfg.test_pipeline:
        if step["type"] == "CreateDepthFromLiDAR":
            continue
        s = dict(step)
        if s["type"] == "CollectData":
            s["meta_keys"] = [k for k in s["meta_keys"] if k != "gt_depths"]
        pipe.append(s)

    dataset = VAAKITTICGFormerDataset(
        vaa_root=VAA,
        pipeline=pipe,
        camera_used=cfg.data.test.camera_used,
        occ_size=cfg.data.test.occ_size,
        pc_range=cfg.data.test.pc_range,
    )
    model = build_model(cfg.model)
    ckpt = torch.load(f"{BASE}/ckpts/cgformer/CGFormer-Efficient-Swin-SemanticKITTI.ckpt", map_location="cpu")
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in ckpt["state_dict"].items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert len(miss) == 0 and len(unexp) == 0, f"Key mismatch: miss={len(miss)} unexp={len(unexp)}"
    model = model.cuda().eval()
    return model, dataset


def forward_cgformer(model, sample, hook_box=None):
    batch = to_device_batch(sample, torch.device("cuda:0"))
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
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

    logits_b = out["output_voxels"]  # [1, 20, 256, 256, 32]
    target = batch["gt_occ"][0].long()  # [256, 256, 32]
    vf = voxel_feats_enc[0]
    if tuple(vf.shape[2:]) != tuple(logits_b.shape[2:]):
        vf = F.interpolate(vf, size=logits_b.shape[2:], mode="trilinear", align_corners=True)
    logits = logits_b[0].permute(1, 2, 3, 0).contiguous().float()
    feats = vf[0].permute(1, 2, 3, 0).contiguous().float()
    return feats, logits, target, lat_ms


def phase_stream(args):
    model, dataset = build_cgformer_and_dataset()
    hook_box = {}
    def _pre_hook(_m, inp, kw=None):
        if kw and "voxel_feats" in kw:
            hook_box["feat"] = kw["voxel_feats"]
        elif inp:
            hook_box["feat"] = inp[0]
    # PyTorch 1.10 forward_pre_hook takes (module, input); wrap occ_encoder output hook instead!

    end_idx = min(args.end, len(dataset))
    print(f"[CGFormer Stream Rank {args.rank}] [{args.start}, {end_idx}) / {len(dataset)}", flush=True)
    seq_builders = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx in range(args.start, end_idx):
            sample = dataset[idx]
            feats, logits, target, _ = forward_cgformer(model, sample, hook_box)
            seq = dataset.data_infos[idx]["sequence"]
            if seq not in seq_builders:
                seq_builders[seq] = StreamingAnchorBuilder(
                    num_classes=19, feat_dim=feats.shape[-1], device=torch.device("cuda:0"), track_baseline_stats=True
                )
            seq_builders[seq].update(feats, target, logits=logits, ignore_label=255)
            if (idx - args.start + 1) % 50 == 0 or idx == end_idx - 1:
                print(f"[CGFormer Stream Rank {args.rank}] {idx-args.start+1}/{end_idx-args.start} ({time.perf_counter()-t0:.0f}s)", flush=True)
    seq_dump = {
        s: {
            "u": b.u.cpu(), "counts": b.counts.cpu(), "num_scenes": b.num_scenes,
            "raw_feat_sum": b.raw_feat_sum.cpu(), "raw_feat_sq_sum": b.raw_feat_sq_sum.cpu(),
            "max_logit_sum": b.max_logit_sum.cpu(), "max_logit_sq_sum": b.max_logit_sq_sum.cpu(),
            "pred_counts": b.pred_counts.cpu(),
        }
        for s, b in seq_builders.items()
    }
    torch.save(seq_dump, f"{OUT_DIR}/stream_shard_{args.rank}.pt")
    print(f"[CGFormer Stream Rank {args.rank}] DONE!", flush=True)


def assemble_loso():
    seq_agg = {}
    for r in (0, 1):
        d = torch.load(f"{OUT_DIR}/stream_shard_{r}.pt", map_location="cpu")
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
        c_safe = cnt.clamp(min=1).double().unsqueeze(-1)
        p_safe = p_cnt.clamp(min=1).double()
        loso[hold] = {
            "anchor_state": OfflineAnchorState(anchors=anchors.cuda(), concentrations=conc.cuda(), valid=valid.cuda(), counts=cnt.cuda(), num_scenes=n_sc),
            "feat_mean": (rf_sum / c_safe).float().cuda(),
            "feat_var": ((rf_sq / c_safe) - (rf_sum / c_safe) ** 2).clamp(min=1e-4).float().cuda(),
            "feat_valid": valid.cuda(),
            "sml_mean": (ml_sum / p_safe).float().cuda(),
            "sml_std": ((ml_sq / p_safe) - (ml_sum / p_safe) ** 2).clamp(min=1e-4).sqrt().float().cuda(),
        }
    return loso


def phase_eval(args):
    model, dataset = build_cgformer_and_dataset()
    loso = assemble_loso()
    hook_box = {}

    end_idx = min(args.end, len(dataset))
    print(f"[CGFormer Eval Rank {args.rank}] [{args.start}, {end_idx}) / {len(dataset)}", flush=True)
    records = []
    profiler_res = None
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx in range(args.start, end_idx):
            sample = dataset[idx]
            feats, logits, target, lat_ms = forward_cgformer(model, sample, hook_box)
            seq = dataset.data_infos[idx]["sequence"]
            st = loso[seq]
            anc = st["anchor_state"]

            dil_gpu = {}
            orig_gpu = None
            for r in (4, 5, 6):
                gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=r, anomaly_label=20, ignore_label=255)
                dil_gpu[r] = (gt_d, added)
                if orig_gpu is None:
                    orig_gpu = gt_o

            y_pred_np = logits.argmax(dim=-1).cpu().numpy()
            y_true_np = target.cpu().numpy()
            orig_np = orig_gpu.cpu().numpy()
            ssc = compute_closed_set_ssc(y_pred_np, y_true_np, num_classes=19, tail_classes=SEMKITTI_TAIL_CLASSES)
            occ_rec = compute_occupancy_recall(y_pred_np, orig_np) * 100.0

            ob = score_output_baselines(logits, sml_mean=st["sml_mean"], sml_std=st["sml_std"])
            s_fd = score_feature_density(feats, logits, st["feat_mean"], st["feat_var"], st["feat_valid"])
            s_echo = score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])
            fe_scorer = FrozenEchoScorer(anc, FrozenEchoConfig())
            s_fe, _ = fe_scorer.score_scene(feats, logits)

            if args.rank == 0 and idx == args.start + 5 and profiler_res is None:
                profiler_res = {
                    "FrozenEcho": profile_scorer_overhead(lambda: fe_scorer.score_scene(feats, logits)[0]),
                    "anchor_storage_bytes": int(anc.storage_bytes),
                }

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
            records.append({
                "idx": idx, "seq": seq, "host_latency_ms": lat_ms,
                "IoU": ssc["IoU"], "mIoU": ssc["mIoU"], "tail_mIoU": ssc["tail_mIoU"], "OR": occ_rec,
                "methods": m_res,
            })
            if (idx - args.start + 1) % 25 == 0 or idx == end_idx - 1:
                fe10 = np.mean([r["methods"]["FrozenEcho"]["auprc_1.0"] for r in records])
                ec10 = np.mean([r["methods"]["EchoOOD_frz"]["auprc_1.0"] for r in records])
                print(f"[CGFormer Eval Rank {args.rank}] {idx-args.start+1}/{end_idx-args.start} ({time.perf_counter()-t0:.0f}s) | FrozenEcho={fe10:.2f} vs EchoOOD_frz={ec10:.2f}", flush=True)

    with open(f"{OUT_DIR}/eval_shard_{args.rank}.json", "w") as f:
        json.dump({"records": records, "profiler": profiler_res}, f)
    print(f"[CGFormer Eval Rank {args.rank}] DONE!", flush=True)


def phase_merge():
    recs, profiler = [], None
    for r in (0, 1):
        with open(f"{OUT_DIR}/eval_shard_{r}.json") as f:
            d = json.load(f)
        recs.extend(d["records"])
        if d.get("profiler"):
            profiler = d["profiler"]
    recs.sort(key=lambda x: x["idx"])
    print(f"=== MERGED Stage 1C: {len(recs)} VAA-KITTI scenes (Frozen CGFormer) ===")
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
            summary["paired_vs_frozenecho"][m] = paired_scene_bootstrap(fe_vals_10, [r["methods"][m]["auprc_1.0"] for r in recs], n_resamples=1000, seed=42)
        print(f"  {m:16s} | " + "  ".join(row))
    for k in ("IoU", "mIoU", "tail_mIoU", "OR", "host_latency_ms"):
        summary[k] = float(np.mean([r[k] for r in recs]))
    print(f"  SSC & OR         | IoU={summary['IoU']:.2f} mIoU={summary['mIoU']:.2f} tail_mIoU={summary['tail_mIoU']:.2f} OR={summary['OR']:.2f} lat={summary['host_latency_ms']:.1f}ms")
    with open(f"{OUT_DIR}/full_results.json", "w") as f:
        json.dump(summary, f, indent=2)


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
