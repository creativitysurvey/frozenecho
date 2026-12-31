"""Stage 2D: Frozen OccOoD-S (Vision-RWKV) third host on VAA-KITTI (500 scenes, strict LOSO)."""
import os, sys, json, time, argparse, importlib, importlib.util, pkgutil
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmdet3d.models import build_model
import projects.mmdet3d_plugin as occ_plugin

for _, modname, _ in pkgutil.walk_packages(occ_plugin.__path__, occ_plugin.__name__ + "."):
    try:
        importlib.import_module(modname)
    except Exception:
        pass

_vaa_path = "/data/liwei/frozenecho_experiments/upstream/ProOOD/projects/mmdet3d_plugin/datasets/vaa_kitti_dataset_ood.py"
_spec = importlib.util.spec_from_file_location("proood_vaa_kitti_ood", _vaa_path)
_mod = importlib.util.module_from_spec(_spec)
from mmdet.datasets import DATASETS
DATASETS._module_dict.pop("VAA_Kitti_OoD_Dataset", None)
_spec.loader.exec_module(_mod)
ProOODVAAKitti = _mod.VAA_Kitti_OoD_Dataset

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, FrozenEchoScorer
from frozenecho.baselines import score_output_baselines, score_feature_density, score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu
from frozenecho.metrics import SEMKITTI_TAIL_CLASSES, compute_occupancy_recall
from frozenecho.host_adapters import profile_scorer_overhead

BASE = "/data/liwei/frozenecho_experiments"
VAA = f"{BASE}/data/VAA-KITTI/VAA-KITTIv2"
OUT_DIR = f"{BASE}/results/stage2d_occood_vaakitti"
NUM_CLS = 19  # non-empty semantic classes 1..19
FEAT_DIM = 64


def build_occood_and_dataset():
    cfg = Config.fromfile(f"{BASE}/upstream/OccOoD/projects/configs/occood/occood_test_ood.py")
    cfg.model.pop("pretrained", None)
    ds = ProOODVAAKitti(
        split="val",
        test_mode=True,
        data_root=VAA,
        preprocess_root=f"{VAA}/dataset",
        eval_range=51.2,
        depthmodel="sql",
        temporal=[],
        labels_tag="labels",
    )
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    ckpt = torch.load(f"{BASE}/ckpts/occood/7sq_OccOoD-S-spldepth_13.79.pth", map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model.pts_bbox_head.save_ood_pred = lambda *a, **kw: None
    model.pts_bbox_head.save_pred = lambda *a, **kw: None
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ds


@torch.no_grad()
def extract_occood(model, sample):
    buf = {}
    def hook(mod, inp, out):
        buf["in"] = inp[0].detach()
        buf["out"] = out["ssc_logit"].detach()
    h = model.pts_bbox_head.ssc_header.register_forward_hook(hook)
    data = scatter(collate([sample], samples_per_gpu=1), [0])[0]
    t0 = time.perf_counter()
    _ = model(return_loss=False, rescale=True, **data)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    h.remove()
    feats = F.interpolate(buf["in"].float(), size=(256, 256, 32), mode="trilinear", align_corners=False)[0]
    feats = feats.permute(1, 2, 3, 0).contiguous()                    # (256,256,32,64)
    logits = buf["out"][0].float().permute(1, 2, 3, 0).contiguous()   # (256,256,32,20)
    target = data["target"][0].long()                                 # (256,256,32)
    return feats, logits, target, lat_ms


def run_pass2(rank, world):
    model, ds = build_occood_and_dataset()
    N = len(ds)
    # Load Pass 1 shards (slice classes 1..19 -> shape (N, 19, 64))
    u_all = torch.zeros(N, NUM_CLS, FEAT_DIM, dtype=torch.float64)
    n_all = torch.zeros(N, NUM_CLS, dtype=torch.int64)
    fsum_all = torch.zeros(N, NUM_CLS, FEAT_DIM, dtype=torch.float64)
    fsq_all = torch.zeros(N, NUM_CLS, FEAT_DIM, dtype=torch.float64)
    for r in range(world):
        sh = torch.load(f"{OUT_DIR}/anchor_shard_{r}.pt", map_location="cpu")
        for j, idx in enumerate(sh["idx"]):
            u_all[idx] = sh["u"][j, 1:]
            n_all[idx] = sh["n"][j, 1:]
            fsum_all[idx] = sh["fsum"][j, 1:]
            fsq_all[idx] = sh["fsq"][j, 1:]
    u_tot = u_all.sum(0)
    n_tot = n_all.sum(0)
    fsum_tot = fsum_all.sum(0)
    fsq_tot = fsq_all.sum(0)

    indices = list(range(rank, N, world))
    recs = []
    profiler_res = None
    t0 = time.time()
    for step, idx in enumerate(indices):
        feats, logits, target, lat_ms = extract_occood(model, ds[idx])

        # Strict LOSO anchor & Gaussian stats
        u_lo = u_tot - u_all[idx]
        n_lo = n_tot - n_all[idx]
        valid_lo = (n_lo > 0)
        norms = u_lo.norm(dim=-1)
        anchors = torch.zeros((NUM_CLS, FEAT_DIM), dtype=torch.float32)
        conc = torch.zeros((NUM_CLS,), dtype=torch.float32)
        anchors[valid_lo] = (u_lo[valid_lo] / norms[valid_lo].clamp(min=1e-8).unsqueeze(-1)).float()
        conc[valid_lo] = (norms[valid_lo] / n_lo[valid_lo].double()).clamp(0.0, 1.0).float()
        anc = OfflineAnchorState(
            anchors=anchors.cuda(), concentrations=conc.cuda(), valid=valid_lo.cuda(),
            counts=n_lo.cuda(), num_scenes=N - 1, beta_anc=1.0, seed=0
        )

        fs_lo = fsum_tot - fsum_all[idx]
        fq_lo = fsq_tot - fsq_all[idx]
        cnt_f = n_lo.clamp(min=1).double().unsqueeze(-1)
        feat_mean = (fs_lo / cnt_f).float().cuda()
        feat_var = ((fq_lo / cnt_f) - (fs_lo / cnt_f) ** 2).clamp(min=1e-4).float().cuda()
        feat_valid = valid_lo.cuda()

        # Dilated GTs on GPU
        dil_gpu = {}
        orig_gpu = None
        for rad in (4, 5, 6):
            gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=rad, anomaly_label=20, ignore_label=255)
            dil_gpu[rad] = (gt_d, added)
            if orig_gpu is None:
                orig_gpu = gt_o

        # Score all methods
        ob = score_output_baselines(logits)
        s_fd = score_feature_density(feats, logits, feat_mean, feat_var, feat_valid)
        s_echo = score_echoood_transplanted(feats, logits, feat_mean, global_valid=feat_valid)
        fe_scorer = FrozenEchoScorer(anc, FrozenEchoConfig())
        s_fe, _ = fe_scorer.score_scene(feats, logits)

        if rank == 0 and step == 5 and profiler_res is None:
            profiler_res = {
                "FrozenEcho": profile_scorer_overhead(lambda: fe_scorer.score_scene(feats, logits)[0]),
                "EchoOOD_frz": profile_scorer_overhead(lambda: score_echoood_transplanted(feats, logits, feat_mean, global_valid=feat_valid)),
                "FeatureDensity": profile_scorer_overhead(lambda: score_feature_density(feats, logits, feat_mean, feat_var, feat_valid)),
                "anchor_storage_bytes": int(anc.storage_bytes),
            }

        rec = {"idx": idx, "host_lat_ms": float(lat_ms)}
        for k_ob in ("msp", "maxlogit", "entropy", "energy", "gen", "ass"):
            if k_ob in ob:
                rec[k_ob] = eval_score_gpu(ob[k_ob], dil_gpu, orig_gpu)
        rec["FeatureDensity"] = eval_score_gpu(s_fd, dil_gpu, orig_gpu)
        rec["EchoOOD_frz"] = eval_score_gpu(s_echo, dil_gpu, orig_gpu)
        rec["FrozenEcho"] = eval_score_gpu(s_fe, dil_gpu, orig_gpu)

        # Closed-set SSC & OR
        y_pred_np = logits.argmax(dim=-1).cpu().numpy()
        y_true_np = target.cpu().numpy()
        orig_np = orig_gpu.cpu().numpy()
        rec["or"] = float(compute_occupancy_recall(y_pred_np, orig_np) * 100.0)
        valid_c = (y_true_np != 255) & (y_true_np != 20)
        rec["geo_inter"] = int(((y_pred_np > 0) & (y_true_np > 0) & valid_c).sum())
        rec["geo_union"] = int((((y_pred_np > 0) | (y_true_np > 0)) & valid_c).sum())
        rec["cls_inter"] = [int(((y_pred_np == c) & (y_true_np == c) & valid_c).sum()) for c in range(1, NUM_CLS + 1)]
        rec["cls_union"] = [int((((y_pred_np == c) | (y_true_np == c)) & valid_c).sum()) for c in range(1, NUM_CLS + 1)]
        recs.append(rec)

        if (step + 1) % 50 == 0 or step + 1 == len(indices):
            fe10 = np.mean([r["FrozenEcho"]["auprc_1.0"] for r in recs])
            eo10 = np.mean([r["EchoOOD_frz"]["auprc_1.0"] for r in recs])
            fd10 = np.mean([r["FeatureDensity"]["auprc_1.0"] for r in recs])
            print(f"  [Pass2 r={rank}] {step+1}/{len(indices)} | FE={fe10:.2f} EO={eo10:.2f} FD={fd10:.2f} ({time.time()-t0:.1f}s)", flush=True)

    with open(f"{OUT_DIR}/eval_shard_{rank}.json", "w") as f:
        json.dump({"records": recs, "profiler": profiler_res}, f)


def merge(world):
    recs = []
    profiler_res = None
    for r in range(world):
        with open(f"{OUT_DIR}/eval_shard_{r}.json") as f:
            d = json.load(f)
            recs.extend(d["records"])
            if d.get("profiler") is not None:
                profiler_res = d["profiler"]
    recs.sort(key=lambda x: x["idx"])
    methods = [m for m in ["msp", "maxlogit", "entropy", "energy", "gen", "ass", "FeatureDensity", "EchoOOD_frz", "FrozenEcho"] if m in recs[0]]
    metrics = ["auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"]
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(recs), size=(1000, len(recs)))
    summary = {"n_scenes": len(recs), "host": "OccOoD-S", "benchmark": "VAA-KITTI", "methods": {}, "profiler": profiler_res}
    print(f"\n=== MERGED Stage 2D (Frozen OccOoD-S @ VAA-KITTI): {len(recs)} scenes ===")
    for m in methods:
        summary["methods"][m] = {}
        parts = []
        for k in metrics:
            vals = np.array([r[m][k] for r in recs], dtype=np.float64)
            mean = float(vals.mean())
            bmeans = vals[idx_boot].mean(axis=1)
            ci95 = float(0.5 * (np.percentile(bmeans, 97.5) - np.percentile(bmeans, 2.5)))
            summary["methods"][m][k] = {"mean": mean, "ci95": ci95}
            parts.append(f"{k}={mean:.2f}+/-{ci95:.2f}")
        print(f"  {m:15s}: " + " | ".join(parts))

    geo_i = sum(r["geo_inter"] for r in recs)
    geo_u = sum(r["geo_union"] for r in recs)
    cls_i = np.sum([r["cls_inter"] for r in recs], axis=0)
    cls_u = np.sum([r["cls_union"] for r in recs], axis=0)
    ious = [100.0 * cls_i[c] / max(cls_u[c], 1) for c in range(NUM_CLS)]
    tail_ious = [100.0 * cls_i[c - 1] / max(cls_u[c - 1], 1) for c in SEMKITTI_TAIL_CLASSES]
    summary["closed_set"] = {
        "IoU": 100.0 * geo_i / max(geo_u, 1),
        "mIoU": float(np.mean(ious)),
        "tail_mIoU": float(np.mean(tail_ious)),
        "OR": float(np.mean([r["or"] for r in recs])),
        "host_lat_ms": float(np.median([r["host_lat_ms"] for r in recs])),
    }
    print(f"  Closed-set SSC: IoU={summary['closed_set']['IoU']:.2f} mIoU={summary['closed_set']['mIoU']:.2f} tail_mIoU={summary['closed_set']['tail_mIoU']:.2f} OR={summary['closed_set']['OR']:.2f} host_lat={summary['closed_set']['host_lat_ms']:.1f}ms")
    if profiler_res:
        print("  Profiler:", json.dumps(profiler_res))
    with open(f"{OUT_DIR}/full_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_DIR}/full_results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pass2", "merge"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    args = ap.parse_args()
    if args.stage == "pass2":
        run_pass2(args.rank, args.world)
    else:
        merge(args.world)
