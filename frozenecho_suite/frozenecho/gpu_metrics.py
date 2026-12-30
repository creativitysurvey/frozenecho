"""Ultra-fast GPU-exact OOD metrics (AuPRC_r, AuROC, FPR95) exploiting constant-floor empty voxels."""
import torch
from typing import Dict, Tuple


@torch.no_grad()
def dilate_ood_target_gpu(
    target_voxels: torch.Tensor,
    dilation_radius: int,
    anomaly_label: int = 20,
    ignore_label: int = 255,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    t = target_voxels
    if t.dim() == 3:
        t = t.unsqueeze(0)
    orig = torch.full_like(t, ignore_label, dtype=torch.uint8)
    orig[t < anomaly_label] = 0
    orig[(t >= anomaly_label) & (t < ignore_label)] = 1

    label_anom = t == anomaly_label
    ks = 2 * dilation_radius + 1
    kernel = torch.ones((1, 1, ks, ks, ks), dtype=torch.float32, device=t.device)
    expanded = torch.nn.functional.conv3d(label_anom.float().unsqueeze(1), kernel, padding=dilation_radius).squeeze(1) > 0
    valid_region = (t == 0) | (t == ignore_label)
    expanded = expanded & valid_region
    added = int(expanded.sum().item() - label_anom.sum().item())

    dil = orig.clone()
    dil[expanded] = 1
    return dil.squeeze(0), orig.squeeze(0), added


@torch.no_grad()
def _sort_above_floor(y_valid: torch.Tensor, s_valid: torch.Tensor):
    """Sort only elements strictly above s_min; all floor ties are summarized in O(1)."""
    s_min = s_valid.min()
    above = s_valid > s_min
    n_floor = int((~above).sum().item())
    if n_floor > 0 and n_floor < s_valid.numel():
        s_ab = s_valid[above]
        y_ab = (y_valid[above] == 1)
        order = torch.argsort(s_ab, descending=True)
        s_sorted = s_ab[order]
        y_sorted = y_ab[order]
        pos_floor = int((y_valid[~above] == 1).sum().item())
        return s_sorted, y_sorted, n_floor, pos_floor
    else:
        order = torch.argsort(s_valid, descending=True)
        return s_valid[order], (y_valid[order] == 1), 0, 0


@torch.no_grad()
def compute_auprc_gpu(labels_u8: torch.Tensor, scores_f32: torch.Tensor, fix_count: int) -> float:
    mask = (labels_u8 == 0) | (labels_u8 == 1)
    y = labels_u8[mask]
    s = scores_f32[mask].float()
    _, y_sorted, n_floor, pos_floor = _sort_above_floor(y, s)

    total_pos_raw = int(y_sorted.sum().item()) + pos_floor
    num_pos = total_pos_raw - int(fix_count)
    if num_pos <= 0:
        return 0.0

    n_ab = y_sorted.numel()
    if n_ab > 0:
        tp = torch.cumsum(y_sorted, dim=0, dtype=torch.float64)
        denom = torch.arange(1, n_ab + 1, device=s.device, dtype=torch.float64)
        prec = tp / denom
        rec = tp / float(num_pos)
        area = float(torch.trapz(prec, rec).item())
        last_tp = float(tp[-1].item())
        last_prec = float(prec[-1].item())
        last_rec = float(rec[-1].item())
    else:
        area, last_tp, last_prec, last_rec = 0.0, 0.0, 0.0, 0.0

    # Exact closed-form integral over the constant-score floor block:
    # int_0^{n_f} ((a + r*k)/(b + k)) * (r / P) dk = (r/P) * (r*n_f + (a - r*b)*ln((b+n_f)/b))
    if n_floor > 0 and pos_floor > 0:
        import math
        r = float(pos_floor) / float(n_floor)
        a = last_tp
        b = max(float(n_ab), 1.0)
        area += (r / float(num_pos)) * (r * float(n_floor) + (a - r * b) * math.log((b + float(n_floor)) / b))
    return area


@torch.no_grad()
def compute_auroc_fpr95_gpu(labels_u8: torch.Tensor, scores_f32: torch.Tensor) -> Tuple[float, float]:
    mask = (labels_u8 == 0) | (labels_u8 == 1)
    y = labels_u8[mask]
    s = scores_f32[mask].float()
    s_sorted, y_sorted, n_floor, pos_floor = _sort_above_floor(y, s)

    n_ab = y_sorted.numel()
    n_pos = int(y_sorted.sum().item()) + pos_floor
    n_neg = (n_ab + n_floor) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5, 1.0

    zero = torch.zeros(1, device=s.device, dtype=torch.float64)
    one = torch.ones(1, device=s.device, dtype=torch.float64)
    if n_ab > 0:
        distinct = torch.ones_like(y_sorted, dtype=torch.bool)
        distinct[:-1] = s_sorted[:-1] != s_sorted[1:]
        tp = torch.cumsum(y_sorted, dim=0, dtype=torch.float64)[distinct]
        idx = torch.nonzero(distinct, as_tuple=False).squeeze(-1).to(torch.float64) + 1.0
        fp = idx - tp
        tpr_ab = tp / float(n_pos)
        fpr_ab = fp / float(n_neg)
        if n_floor > 0:
            tpr = torch.cat([zero, tpr_ab, one])
            fpr = torch.cat([zero, fpr_ab, one])
        else:
            tpr = torch.cat([zero, tpr_ab])
            fpr = torch.cat([zero, fpr_ab])
    else:
        tpr = torch.cat([zero, one])
        fpr = torch.cat([zero, one])

    auroc = float(torch.trapz(tpr, fpr).item())
    pos95 = torch.searchsorted(tpr, torch.tensor(0.95, device=s.device, dtype=torch.float64), right=False)
    fpr95 = float(fpr[min(int(pos95.item()), fpr.numel() - 1)].item())
    return auroc, fpr95


@torch.no_grad()
def eval_score_gpu(
    scores_f32: torch.Tensor,
    dil_dict_gpu: Dict[int, Tuple[torch.Tensor, int]],
    orig_gt_gpu: torch.Tensor,
) -> Dict[str, float]:
    res = {}
    for r, tag in ((4, "auprc_0.8"), (5, "auprc_1.0"), (6, "auprc_1.2")):
        gt_d, added = dil_dict_gpu[r]
        res[tag] = compute_auprc_gpu(gt_d, scores_f32, added) * 100.0
    auroc, fpr95 = compute_auroc_fpr95_gpu(orig_gt_gpu, scores_f32)
    res["auroc"] = auroc * 100.0
    res["fpr95"] = fpr95 * 100.0
    return res
