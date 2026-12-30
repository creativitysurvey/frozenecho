"""Non-intrusive read-only forward-hook adapters for SGN, ProOOD, CGFormer, and VoxDet.

Guarantees Definition III.1:
  - Frozen host parameters theta are never modified (eval mode, requires_grad=False).
  - Forward hook only stores a detached reference to the pre-classifier voxel tensor.
  - Nearest-neighbour upsampling to V=[256,256,32] adds zero parameters when tap is coarser.
  - Host logits and semantic predictions y_hat are bit-identical.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SceneOutputs:
    """Standardised per-scene tensors tapped from any frozen occupancy host."""

    scene_id: str
    features: torch.Tensor       # [256, 256, 32, C] float32 on device
    logits: torch.Tensor         # [256, 256, 32, K_cls+1] float32 on device
    target: Optional[torch.Tensor]  # [256, 256, 32] long on device (or None)
    host_latency_ms: float       # Pure host forward pass time (CUDA-synced)
    native_ood_pred: Optional[torch.Tensor] = None  # ProOOD native EchoOOD score if available


class PreClassifierFeatureTap:
    """Read-only PyTorch forward hook capturing pre-classifier voxel features."""

    def __init__(self, target_module: nn.Module, capture_input: bool = True) -> None:
        self._feat: Optional[torch.Tensor] = None
        self._capture_input = capture_input
        self._handle = target_module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        tensor = inputs[0] if self._capture_input else output
        if isinstance(tensor, (tuple, list)):
            tensor = tensor[0]
        self._feat = tensor.detach()

    def pop(self, target_grid: Tuple[int, int, int] = (256, 256, 32)) -> torch.Tensor:
        if self._feat is None:
            raise RuntimeError("Forward hook did not capture any feature tensor.")
        feat = self._feat
        self._feat = None
        # Expect [B, C, H, W, Z] -> upsample if coarser -> [H, W, Z, C]
        if feat.dim() == 5:
            if tuple(feat.shape[2:]) != target_grid:
                feat = F.interpolate(feat.float(), size=target_grid, mode="nearest")
            feat = feat[0].permute(1, 2, 3, 0).contiguous()
        elif feat.dim() == 4:
            feat = feat.permute(1, 2, 3, 0).contiguous()
        return feat.float()

    def remove(self) -> None:
        self._handle.remove()


def _freeze_model(model: nn.Module) -> None:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def _find_classifier_module(model: nn.Module, host_type: str) -> Tuple[nn.Module, bool]:
    """Locate the final voxel classifier module so we tap its input tensor [B, C, H, W, Z]."""
    candidates = []
    if host_type in ("sgn", "proood"):
        candidates = [
            "pts_bbox_head.header.conv_out",
            "pts_bbox_head.header",
            "pts_bbox_head.final_conv",
        ]
    elif host_type == "cgformer":
        candidates = [
            "occ_head.final_conv",
            "pts_bbox_head.final_conv",
            "head.final_conv",
        ]
    elif host_type == "voxdet":
        candidates = [
            "pts_bbox_head.cls_head",
            "occ_head.cls_head",
            "head.cls_head",
            "pts_bbox_head.final_conv",
        ]

    for path in candidates:
        obj = model
        ok = True
        for attr in path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.Module):
            return obj, True

    # Fallback: find last Conv3d whose out_channels in {19, 20}
    last_conv = None
    for _, m in model.named_modules():
        if isinstance(m, nn.Conv3d) and m.out_channels in (19, 20):
            last_conv = m
    if last_conv is not None:
        return last_conv, True
    raise RuntimeError(f"Could not locate final 3D voxel classifier for host_type={host_type}.")


def build_mmdet3d_host_and_loader(
    repo_root: str,
    config_path: str,
    checkpoint_path: str,
    data_root: str,
    host_type: str = "proood",
    split: str = "test",
    device: str = "cuda:0",
    cfg_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, Any, PreClassifierFeatureTap]:
    """Load an mmdet3d-based host (SGN or ProOOD) and its dataloader with read-only hook."""
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import importlib
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(config_path)
    if cfg_overrides:
        cfg.merge_from_dict(cfg_overrides)

    # Override dataset root cleanly
    ds_cfg = cfg.data.train if split == "train" else cfg.data.test
    ds_cfg.data_root = data_root
    if "preprocess_root" in ds_cfg:
        ds_cfg.preprocess_root = os.path.join(data_root, "dataset") if os.path.isdir(os.path.join(data_root, "dataset")) else data_root
    ds_cfg.test_mode = split != "train"

    if hasattr(cfg, "plugin") and cfg.plugin:
        plugin_dir = getattr(cfg, "plugin_dir", "projects/mmdet3d_plugin/")
        mod_path = ".".join(os.path.dirname(plugin_dir).split("/"))
        importlib.import_module(mod_path)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, checkpoint_path, map_location="cpu", strict=False)
    model = model.to(device)
    _freeze_model(model)

    target_mod, capture_input = _find_classifier_module(model, host_type)
    tap = PreClassifierFeatureTap(target_mod, capture_input=capture_input)

    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=4,
        dist=False,
        shuffle=False,
        nonshuffler_sampler=cfg.data.get("nonshuffler_sampler", None),
    )
    return model, loader, tap


@torch.no_grad()
def iter_mmdet3d_scenes(
    model: nn.Module,
    loader: Any,
    tap: PreClassifierFeatureTap,
    device: str = "cuda:0",
    max_scenes: Optional[int] = None,
) -> Iterator[SceneOutputs]:
    """Yield standardised SceneOutputs for each scene with accurate CUDA event timing."""
    from mmcv.parallel import scatter

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev_idx = int(device.split(":")[1]) if ":" in device else 0

    for idx, data in enumerate(loader):
        if max_scenes is not None and idx >= max_scenes:
            break

        if use_cuda:
            scattered = scatter(data, [dev_idx])[0]
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            result = model(return_loss=False, rescale=True, **scattered)
            end_ev.record()
            torch.cuda.synchronize()
            lat_ms = float(start_ev.elapsed_time(end_ev))
        else:
            t0 = time.perf_counter()
            result = model(return_loss=False, rescale=True, **data)
            lat_ms = (time.perf_counter() - t0) * 1000.0

        logits = result["output_voxels"][0].permute(1, 2, 3, 0).contiguous().float()
        grid = tuple(logits.shape[:3])
        feats = tap.pop(target_grid=grid)
        target = result.get("target_voxels", None)
        if target is not None:
            target = target[0].long()
        native_ood = result.get("ood_pred", None)
        if native_ood is not None:
            native_ood = native_ood[0].float()

        yield SceneOutputs(
            scene_id=f"scene_{idx:05d}",
            features=feats,
            logits=logits,
            target=target,
            host_latency_ms=lat_ms,
            native_ood_pred=native_ood,
        )


def profile_scorer_overhead(
    scorer_fn: Callable[[], torch.Tensor],
    device: str = "cuda:0",
    n_warmup: int = 3,
    n_runs: int = 10,
) -> Dict[str, float]:
    """Measure exact CUDA-synchronized scorer latency (ms) and peak extra GPU memory (MB)."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    for _ in range(n_warmup):
        _ = scorer_fn()
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()

    times = []
    for _ in range(n_runs):
        if use_cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _ = scorer_fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        else:
            t0 = time.perf_counter()
            _ = scorer_fn()
            times.append((time.perf_counter() - t0) * 1000.0)

    peak_extra_mb = 0.0
    if use_cuda:
        peak_extra_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0))

    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "peak_extra_mb": float(peak_extra_mb),
    }
