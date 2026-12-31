"""Stage 2E: Zero-shot Frozen SGN-S on real-world VAA-STU (578 scenes) using KITTI offline anchors."""
import os, sys, json, time, argparse, importlib, importlib.util, pkgutil
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmdet3d.models import build_model
import projects.mmdet3d_plugin as sgn_plugin

for _, modname, _ in pkgutil.walk_packages(sgn_plugin.__path__, sgn_plugin.__name__ + "."):
    try:
        importlib.import_module(modname)
    except Exception:
        pass

_stu_path = "/data/liwei/frozenecho_experiments/upstream/ProOOD/projects/mmdet3d_plugin/datasets/stu_dataset.py"
_spec = importlib.util.spec_from_file_location("proood_stu_dataset", _stu_path)
_mod = importlib.util.module_from_spec(_spec)
from mmdet.datasets import DATASETS
DATASETS._module_dict.pop("stu_Dataset", None)
_spec.loader.exec_module(_mod)
ProOODStuDataset = _mod.stu_Dataset

from frozenecho.core import FrozenEchoConfig, OfflineAnchorState, FrozenEchoScorer
from frozenecho.baselines import score_output_baselines, score_feature_density, score_echoood_transplanted
from frozenecho.gpu_metrics import dilate_ood_target_gpu, eval_score_gpu
from frozenecho.metrics import SEMKITTI_TAIL_CLASSES, compute_occupancy_recall

BASE = "/data/liwei/frozenecho_experiments"
STU = f"{BASE}/data/stu_dataset"
OUT_DIR = f"{BASE}/results/stage2e_sgn_vaastu"
KITTI_ANCHOR_DIR = f"{BASE}/results/stage1b_sgn_vaakitti"
NUM_CLS = 19


def strip_pretrain(obj):
    if isinstance(obj, dict):
        obj.pop("init_cfg", None)
        obj.pop("pretrained", None)
        for v in obj.values():
            strip_pretrain(v)
    elif isinstance(obj, list):
        for v in obj:
            strip_pretrain(v)


def build_sgn_and_stu():
    cfg = Config.fromfile(f"{BASE}/upstream/SGN/projects/configs/sgn/sgn-S-one-stage-guidance.py")
    strip_pretrain(cfg.model)
    ds = ProOODStuDataset(
        split="val",
        test_mode=True,
        data_root=STU + "/",
        preprocess_root=STU + "/",
        eval_range=51.2,
        depthmodel="sql",
        temporal=[],
        labels_tag="labels",
    )
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    ckpt = torch.load(f"{BASE}/ckpts/sgn/sgn_s_semkitti.pth", map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ds


def load_kitti_zero_shot_stats():
    """Assemble full KITTI-domain offline anchors & baseline stats (ZERO STU data touched)."""
    seq_agg = {}
    for r in (0, 1):
        d = torch.load(f"{KITTI_ANCHOR_DIR}/stream_shard_{r}.pt", map_location="cpu")
        for s, st in d["seq_builders"].items():
            if s not in seq_agg:
                seq_agg[s] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            else:
                for k, v in st.items():
                    seq_agg[s][k] = seq_agg[s][k] + v

    seqs = sorted(seq_agg.keys())
    u = sum(seq_agg[s]["u"] for s in seqs)
    cnt = sum(seq_agg[s]["counts"] for s in seqs)
    n_sc = sum(seq_agg[s]["num_scenes"] for s in seqs)
    rf_sum = sum(seq_agg[s]["raw_feat_sum"] for s in seqs)
    rf_sq = sum(seq_agg[s]["raw_feat_sq_sum"] for s in seqs)
    ml_sum = sum(seq_agg[s]["max_logit_sum"] for s in seqs)
    ml_sq = sum(seq_agg[s]["max_logit_sq_sum"] for s in seqs)
    p_cnt = sum(seq_agg[s]["pred_counts"] for s in seqs)

    valid = cnt > 0
    un = u.norm(dim=-1)
    anchors = torch.zeros_like(u)
    conc = torch.zeros((NUM_CLS,), dtype=torch.float32)
    anchors[valid] = u[valid] / un[valid].clamp(min=1e-8).unsqueeze(-1)
    conc[valid] = (un[valid] / cnt[valid].float()).clamp(0.0, 1.0)
    anc = OfflineAnchorState(
        anchors=anchors.cuda(), concentrations=conc.cuda(), valid=valid.cuda(),
        counts=cnt.cuda(), num_scenes=n_sc, beta_anc=1.0, seed=0
    )
    c_safe = cnt.clamp(min=1).double().unsqueeze(-1)
    feat_mean = (rf_sum / c_safe).float().cuda()
    feat_var = ((rf_sq / c_safe) - (rf_sum / c_safe) ** 2).clamp(min=1e-4).float().cuda()
    p_safe = p_cnt.clamp(min=1).double()
    sml_mean = (ml_sum / p_safe).float().cuda()
    sml_std = ((ml_sq / p_safe) - (ml_sum / p_safe) ** 2).clamp(min=1e-4).sqrt().float().cuda()
    return {
        "anc": anc,
        "feat_mean": feat_mean,
        "feat_var": feat_var,
        "feat_valid": valid.cuda(),
        "sml_mean": sml_mean,
        "sml_std": sml_std,
    }


@torch.no_grad()
def extract_sgn(model, sample, hook_box):
    data = scatter(collate([sample], samples_per_gpu=1), [0])[0]
    t0 = time.perf_counter()
    res = model(return_loss=False, rescale=True, **data)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    raw_f = hook_box["feat"].float()  # (1, C, 128, 128, 16)
    feats = F.interpolate(raw_f, size=(256, 256, 32), mode="trilinear", align_corners=False)[0]
    feats = feats.permute(1, 2, 3, 0).contiguous()
    out_v = res["output_voxels"][0] if "output_voxels" in res else res["ssc_logit"][0]
    if not torch.is_tensor(out_v):
        out_v = torch.from_numpy(out_v).cuda()
    logits = out_v.float().permute(1, 2, 3, 0).contiguous()
    tg = data["target"][0].long()
    return feats, logits, tg, lat_ms


def run_eval(rank, world):
    os.makedirs(OUT_DIR, exist_ok=True)
    model, ds = build_sgn_and_stu()
    st = load_kitti_zero_shot_stats()
    fe_scorer = FrozenEchoScorer(st["anc"], FrozenEchoConfig())
    hook_box = {}
    h = model.pts_bbox_head.ssc_header.register_forward_pre_hook(
        lambda _m, inp: hook_box.update(feat=inp[0].detach())
    )

    N = len(ds)
    indices = list(range(rank, N, world))
    print(f"[STU Eval rank={rank}] N={N}, shard={len(indices)}", flush=True)
    recs = []
    t0 = time.time()
    for step, idx in enumerate(indices):
        feats, logits, target, lat_ms = extract_sgn(model, ds[idx], hook_box)
        if int((target == 20).sum().item()) == 0:
            continue

        dil_gpu = {}
        orig_gpu = None
        for rad in (4, 5, 6):
            gt_d, gt_o, added = dilate_ood_target_gpu(target, dilation_radius=rad, anomaly_label=20, ignore_label=255)
            dil_gpu[rad] = (gt_d, added)
            if orig_gpu is None:
                orig_gpu = gt_o

        ob = score_output_baselines(logits, sml_mean=st["sml_mean"], sml_std=st["sml_std"])
        s_fd = score_feature_density(feats, logits, st["feat_mean"], st["feat_var"], st["feat_valid"])
        s_echo = score_echoood_transplanted(feats, logits, st["feat_mean"], global_valid=st["feat_valid"])
        s_fe, _ = fe_scorer.score_scene(feats, logits)

        rec = {"idx": idx, "host_lat_ms": float(lat_ms)}
        for k_ob in ("msp", "maxlogit", "entropy", "energy", "gen", "sml", "ass"):
            if k_ob in ob:
                rec[k_ob] = eval_score_gpu(ob[k_ob], dil_gpu, orig_gpu)
        rec["FeatureDensity"] = eval_score_gpu(s_fd, dil_gpu, orig_gpu)
        rec["EchoOOD_frz"] = eval_score_gpu(s_echo, dil_gpu, orig_gpu)
        rec["FrozenEcho"] = eval_score_gpu(s_fe, dil_gpu, orig_gpu)

        y_pred_np = logits.argmax(dim=-1).cpu().numpy()
        y_true_np = target.cpu().numpy()
        orig_np = orig_gpu.cpu().numpy()
        rec["or"] = float(compute_occupancy_recall(y_pred_np, orig_np) * 100.0)
        valid_c = (y_true_np != 255) & (y_true_np != 20)
        rec["geo_inter"] = int(((y_pred_np > 0) & (y_true_np > 0) & valid_c).sum())
        rec["geo_union"] = int((((y_pred_np > 0) | (y_true_np > 0)) & valid_c).sum())
        recs.append(rec)

        if (step + 1) % 50 == 0 or step + 1 == len(indices):
            fe10 = np.mean([r["FrozenEcho"]["auprc_1.0"] for r in recs])
            eo10 = np.mean([r["EchoOOD_frz"]["auprc_1.0"] for r in recs])
            fd10 = np.mean([r["FeatureDensity"]["auprc_1.0"] for r in recs])
            or_m = np.mean([r["or"] for r in recs])
            print(f"  [STU r={rank}] {step+1}/{len(indices)} (valid={len(recs)}) | FE={fe10:.2f} EO={eo10:.2f} FD={fd10:.2f} OR={or_m:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    h.remove()
    with open(f"{OUT_DIR}/eval_shard_{rank}.json", "w") as f:
        json.dump(recs, f)


def merge(world):
    recs = []
    for r in range(world):
        with open(f"{OUT_DIR}/eval_shard_{r}.json") as f:
            recs.extend(json.load(f))
    recs.sort(key=lambda x: x["idx"])
    methods = [m for m in ["msp", "maxlogit", "entropy", "energy", "gen", "sml", "ass", "FeatureDensity", "EchoOOD_frz", "FrozenEcho"] if m in recs[0]]
    metrics = ["auprc_0.8", "auprc_1.0", "auprc_1.2", "auroc", "fpr95"]
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(recs), size=(1000, len(recs)))
    summary = {"n_scenes": len(recs), "host": "SGN-S (Zero-Shot)", "benchmark": "VAA-STU", "methods": {}}
    print(f"\n=== MERGED Stage 2E (Zero-Shot Frozen SGN-S @ VAA-STU): {len(recs)} OOD scenes ===")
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
    summary["closed_set"] = {
        "IoU": 100.0 * geo_i / max(geo_u, 1),
        "OR": float(np.mean([r["or"] for r in recs])),
        "host_lat_ms": float(np.median([r["host_lat_ms"] for r in recs])),
    }
    print(f"  Closed-set SSC: IoU={summary['closed_set']['IoU']:.2f} OR={summary['closed_set']['OR']:.2f} host_lat={summary['closed_set']['host_lat_ms']:.1f}ms")
    with open(f"{OUT_DIR}/full_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_DIR}/full_results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["eval", "merge"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    args = ap.parse_args()
    if args.stage == "eval":
        run_eval(args.rank, args.world)
    else:
        merge(args.world)
