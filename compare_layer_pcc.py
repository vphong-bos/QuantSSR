import argparse
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

py_deps = os.environ.get("PY_DEPS_DIR")
if py_deps:
    if py_deps in sys.path:
        sys.path.remove(py_deps)
    sys.path.insert(0, py_deps)

sys.path.append("")

import numpy as np
import torch
import warnings

from mmcv.runner import get_dist_info

from mmdet.models.losses.focal_loss import FocalLoss
from mmdet.models.losses.smooth_l1_loss import L1Loss
from mmdet.models.losses.iou_loss import GIoULoss
from mmcv.cnn.bricks.drop import Dropout

from aimet_torch.v2.nn import QuantizationMixin

QuantizationMixin.ignore(FocalLoss)
QuantizationMixin.ignore(L1Loss)
QuantizationMixin.ignore(GIoULoss)
QuantizationMixin.ignore(Dropout)

from quantization.registered_ops import QuantizedLinear  # noqa: F401

from evaluation.eval_dataset import build_eval_loader, extract_data
from evaluation.eval_metrics import move_data_to_device
from ssr.projects.mmdet3d_plugin.SSR.model import load_default_model
from quantization.quantize_function import load_quantized_model

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare per-layer PCC between FP32 and quantized SSR models")
    parser.add_argument("--config", required=True, help="Config file for model creation")
    parser.add_argument("--fp32_weights", required=True, help="FP32 checkpoint path")
    parser.add_argument("--quant_weights", required=True, help="Quantized checkpoint path")
    parser.add_argument("--encoding_path", default=None, help="AIMET encodings JSON for torch quantized model")
    parser.add_argument("--config_path", default=None, help="AIMET quantsim config file")
    parser.add_argument("--fuse-conv-bn", action="store_true", help="Apply mmcv fuse_conv_bn during load")
    parser.add_argument("--enable_bn_fold", action="store_true", help="Apply AIMET BN fold during quant load")
    parser.add_argument("--graph_optimization_level", choices=["disable_all", "basic", "extended", "all"], default="disable_all")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--provider", choices=["CPUExecutionProvider", "CUDAExecutionProvider"], default="CPUExecutionProvider")
    parser.add_argument("--max_samples", type=int, default=10, help="Maximum eval batches/samples to compare")
    parser.add_argument("--top_k", type=int, default=30, help="Number of worst layers to print")
    parser.add_argument("--min_pcc", type=float, default=0.98, help="Highlight layers below this PCC")
    parser.add_argument("--include", default=None, help="Only compare layer names containing this substring")
    parser.add_argument("--exclude", action="append", default=[], help="Exclude layer names containing this substring; can be passed multiple times")
    parser.add_argument("--debug_layer_names", action="store_true", help="Print FP32/quant layer name samples and overlap diagnostics")
    parser.add_argument("--debug_limit", type=int, default=80, help="Maximum number of layer names to print per debug section")
    parser.add_argument(
        "--focus_upstream_encoder",
        action="store_true",
        help="Also print a focused PCC report for upstream encoder cross-attention modules",
    )
    return parser.parse_args()


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().float().numpy()


def _iter_tensors(obj: Any):
    if torch.is_tensor(obj):
        yield obj
        return
    if isinstance(obj, dict):
        for key in sorted(obj.keys()):
            yield from _iter_tensors(obj[key])
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)


def _flatten_module_output(obj: Any) -> Optional[np.ndarray]:
    arrays = []
    for tensor in _iter_tensors(obj):
        arrays.append(_to_numpy(tensor).reshape(-1))
    if not arrays:
        return None
    return np.concatenate(arrays).astype(np.float64, copy=False)


def pearson_corrcoef_np(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> Optional[float]:
    n = min(x.size, y.size)
    if n == 0:
        return None
    x = x[:n]
    y = y[:n]
    x = x - x.mean()
    y = y - y.mean()
    x_norm = np.sqrt(np.dot(x, x))
    y_norm = np.sqrt(np.dot(y, y))
    if x_norm < eps or y_norm < eps:
        return None
    return float(np.dot(x, y) / (x_norm * y_norm + eps))


@dataclass
class LayerStats:
    count: int = 0
    pcc_sum: float = 0.0
    min_pcc: float = 1.0
    max_pcc: float = -1.0
    numel_sum: int = 0
    skipped: int = 0

    def update(self, pcc: Optional[float], numel: int) -> None:
        if pcc is None:
            self.skipped += 1
            return
        self.count += 1
        self.pcc_sum += pcc
        self.min_pcc = min(self.min_pcc, pcc)
        self.max_pcc = max(self.max_pcc, pcc)
        self.numel_sum += numel

    @property
    def avg_pcc(self) -> Optional[float]:
        if self.count == 0:
            return None
        return self.pcc_sum / self.count


class HookCollector:
    def __init__(self, model: torch.nn.Module, layer_names: Sequence[str]):
        self.records: Dict[str, List[np.ndarray]] = defaultdict(list)
        self.handles = []
        module_map = dict(model.named_modules())

        for name in layer_names:
            module = module_map[name]
            self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            flat = _flatten_module_output(output)
            if flat is not None:
                self.records[name].append(flat)
        return hook

    def clear(self) -> None:
        self.records.clear()

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def normalize_layer_name(name: str) -> str:
    if name.startswith("model."):
        return name[len("model."):]
    return name


def is_leaf_module(module: torch.nn.Module) -> bool:
    return len(list(module.children())) == 0


def should_compare_layer(name: str, fp32_module: torch.nn.Module, quant_module: torch.nn.Module, include: Optional[str], exclude: Sequence[str]) -> bool:
    if not name:
        return False
    if include and include not in name:
        return False
    if any(pattern in name for pattern in exclude):
        return False
    if not is_leaf_module(fp32_module) or not is_leaf_module(quant_module):
        return False
    ignored_fragments = (
        "param_quantizers",
        "input_quantizers",
        "output_quantizers",
        "encoding_analyzer",
    )
    if any(fragment in name for fragment in ignored_fragments):
        return False
    return True


def get_common_layer_names(fp32_model: torch.nn.Module, quant_model: torch.nn.Module, include: Optional[str], exclude: Sequence[str]) -> List[str]:
    fp32_modules = dict(fp32_model.named_modules())
    quant_modules = dict(quant_model.named_modules())
    fp32_by_normalized = {normalize_layer_name(name): name for name in fp32_modules.keys()}
    quant_by_normalized = {normalize_layer_name(name): name for name in quant_modules.keys()}

    common = []
    for normalized_name in sorted(set(fp32_by_normalized.keys()) & set(quant_by_normalized.keys())):
        fp32_name = fp32_by_normalized[normalized_name]
        quant_name = quant_by_normalized[normalized_name]
        if should_compare_layer(normalized_name, fp32_modules[fp32_name], quant_modules[quant_name], include, exclude):
            common.append(normalized_name)
    return common


def summarize_layer_names(
    fp32_model: torch.nn.Module,
    quant_model: torch.nn.Module,
    include: Optional[str],
    exclude: Sequence[str],
    debug_limit: int,
) -> None:
    fp32_modules = dict(fp32_model.named_modules())
    quant_modules = dict(quant_model.named_modules())

    fp32_names = sorted(fp32_modules.keys())
    quant_names = sorted(quant_modules.keys())
    fp32_by_normalized = {normalize_layer_name(name): name for name in fp32_names}
    quant_by_normalized = {normalize_layer_name(name): name for name in quant_names}
    shared_names = sorted(set(fp32_names) & set(quant_names))
    shared_normalized = sorted(set(fp32_by_normalized.keys()) & set(quant_by_normalized.keys()))

    filtered_shared = []
    for normalized_name in shared_normalized:
        fp32_name = fp32_by_normalized[normalized_name]
        quant_name = quant_by_normalized[normalized_name]
        if should_compare_layer(normalized_name, fp32_modules[fp32_name], quant_modules[quant_name], include, exclude):
            filtered_shared.append(normalized_name)

    print("=" * 110)
    print(f"FP32 named_modules:  {len(fp32_names)}")
    print(f"Quant named_modules: {len(quant_names)}")
    print(f"Shared names:        {len(shared_names)}")
    print(f"Shared normalized:   {len(shared_normalized)}")
    print(f"Comparable shared:   {len(filtered_shared)}")
    print("=" * 110)

    def _print_section(title: str, names: Sequence[str]) -> None:
        print(title)
        if not names:
            print("  <none>")
            return
        for name in names[:debug_limit]:
            print(f"  {name}")
        if len(names) > debug_limit:
            print(f"  ... ({len(names) - debug_limit} more)")

    _print_section("FP32 layer name sample:", fp32_names)
    _print_section("Quant layer name sample:", quant_names)
    _print_section("Shared layer name sample:", shared_names)
    _print_section("Shared normalized layer name sample:", shared_normalized)

    fp32_only = sorted(set(fp32_names) - set(quant_names))
    quant_only = sorted(set(quant_names) - set(fp32_names))
    _print_section("FP32-only layer name sample:", fp32_only)
    _print_section("Quant-only layer name sample:", quant_only)

    if not filtered_shared:
        leaf_shared = [
            normalized_name for normalized_name in shared_normalized
            if is_leaf_module(fp32_modules[fp32_by_normalized[normalized_name]])
            and is_leaf_module(quant_modules[quant_by_normalized[normalized_name]])
        ]
        _print_section("Leaf shared layer name sample (before filter rules):", leaf_shared)

        quantized_helper_names = [
            name for name in quant_names
            if any(token in name for token in ("model.", "param_quantizers", "input_quantizers", "output_quantizers"))
        ]
        _print_section("Quant helper/prefixed layer name sample:", quantized_helper_names)


def compare_layers(
    fp32_model: torch.nn.Module,
    quant_model: torch.nn.Module,
    data_loader,
    device: str,
    layer_names: Sequence[str],
    max_samples: Optional[int],
) -> Dict[str, LayerStats]:
    fp32_model.to(device).eval()
    quant_model.to(device).eval()

    fp32_modules = dict(fp32_model.named_modules())
    quant_modules = dict(quant_model.named_modules())
    fp32_name_map = {normalized: name for normalized, name in ((normalize_layer_name(name), name) for name in fp32_modules.keys())}
    quant_name_map = {normalized: name for normalized, name in ((normalize_layer_name(name), name) for name in quant_modules.keys())}

    fp32_hooks = HookCollector(fp32_model, [fp32_name_map[name] for name in layer_names])
    quant_hooks = HookCollector(quant_model, [quant_name_map[name] for name in layer_names])
    stats: Dict[str, LayerStats] = {name: LayerStats() for name in layer_names}

    try:
        for i, data in enumerate(data_loader):
            if max_samples is not None and i >= max_samples:
                break

            data = extract_data(data)
            data = move_data_to_device(data, device)

            fp32_hooks.clear()
            quant_hooks.clear()

            with torch.no_grad():
                _ = fp32_model(return_loss=False, rescale=True, **data)
                if hasattr(quant_model, "set_batch"):
                    quant_model.set_batch(data)
                    quant_img = data["img"]
                    if isinstance(quant_img, list):
                        if len(quant_img) != 1:
                            raise ValueError(f"Expected quant batch img list len=1, got {len(quant_img)}")
                        quant_img = quant_img[0]
                    if not torch.is_tensor(quant_img):
                        raise TypeError(f"Expected quant batch img tensor, got {type(quant_img)}")
                    _ = quant_model(quant_img)
                else:
                    _ = quant_model(return_loss=False, rescale=True, **data)

            for name in layer_names:
                fp32_outs = fp32_hooks.records.get(fp32_name_map[name], [])
                quant_outs = quant_hooks.records.get(quant_name_map[name], [])
                if len(fp32_outs) != len(quant_outs):
                    stats[name].skipped += 1
                    continue

                for fp32_arr, quant_arr in zip(fp32_outs, quant_outs):
                    pcc = pearson_corrcoef_np(fp32_arr, quant_arr)
                    stats[name].update(pcc, min(fp32_arr.size, quant_arr.size))
    finally:
        fp32_hooks.remove()
        quant_hooks.remove()

    return stats


def format_pcc(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6f}"


UPSTREAM_ENCODER_PATTERNS = (
    ".attentions.1.output_proj",
    ".attentions.1.deformable_attention.value_proj",
    ".attentions.1.deformable_attention.sampling_offsets",
    ".attentions.1.deformable_attention.attention_weights",
    ".attentions.1.deformable_attention.output_proj",
)


def is_upstream_encoder_layer(name: str) -> bool:
    if "pts_bbox_head.transformer.encoder.layers." not in name:
        return False
    return any(pattern in name for pattern in UPSTREAM_ENCODER_PATTERNS)


def main():
    args = parse_args()

    quant_ext = os.path.splitext(args.quant_weights)[1].lower()
    if args.encoding_path is not None and quant_ext in {".encodings", ".json"}:
        raise ValueError(
            "When --encoding_path is provided, --quant_weights must point to a torch checkpoint "
            "(.pth), not the encodings JSON. For your export folder, use:\n"
            "  --quant_weights /workspace/quant_pipeline/QuantizedSSR/quantized_export/"
            "vad_detector_int8/vad_detector_int8.pth\n"
            "  --encoding_path /workspace/quant_pipeline/QuantizedSSR/quantized_export/"
            "vad_detector_int8/vad_detector_int8_torch.encodings"
        )

    cfg, dataset, data_loader = build_eval_loader(args.config)

    fp32_model, _ = load_default_model(
        cfg=cfg,
        checkpoint_path=args.fp32_weights,
        dataset=dataset,
        fuse_conv_bn=args.fuse_conv_bn,
        map_location=args.device,
    )
    fp32_model.eval()

    quant_obj = load_quantized_model(
        quant_weights=args.quant_weights,
        device=args.device,
        graph_optimization_level=args.graph_optimization_level,
        provider=args.provider,
        encoding_path=args.encoding_path,
        config=args.config,
        fuse_conv_bn=args.fuse_conv_bn,
        config_path=args.config_path,
        enable_bn_fold=args.enable_bn_fold,
    )

    if quant_obj["backend"] != "torch":
        raise ValueError("Layer-wise PCC comparison currently supports only torch/AIMET quantized models, not ONNX backends.")

    quant_model = quant_obj["model"]
    layer_names = get_common_layer_names(fp32_model, quant_model, args.include, args.exclude)

    if args.debug_layer_names:
        summarize_layer_names(
            fp32_model=fp32_model,
            quant_model=quant_model,
            include=args.include,
            exclude=args.exclude,
            debug_limit=args.debug_limit,
        )

    if not layer_names:
        raise RuntimeError("No common comparable layers found between FP32 and quantized models.")

    rank, _ = get_dist_info()
    if rank == 0:
        print(f"Comparing {len(layer_names)} shared leaf layers")

    stats = compare_layers(
        fp32_model=fp32_model,
        quant_model=quant_model,
        data_loader=data_loader,
        device=args.device,
        layer_names=layer_names,
        max_samples=args.max_samples,
    )

    rows = []
    for name, stat in stats.items():
        avg = stat.avg_pcc
        rows.append((name, avg if avg is not None else float("inf"), stat))

    rows.sort(key=lambda item: item[1])

    if rank == 0:
        print("=" * 110)
        print(f"{'Layer':70} {'avg_pcc':>10} {'min_pcc':>10} {'calls':>8} {'skipped':>8} {'numel':>12}")
        print("=" * 110)
        for name, _sort_key, stat in rows[: args.top_k]:
            avg = stat.avg_pcc
            marker = "LOW" if avg is not None and avg < args.min_pcc else ""
            print(
                f"{name:70} "
                f"{format_pcc(avg):>10} "
                f"{format_pcc(stat.min_pcc if stat.count else None):>10} "
                f"{stat.count:8d} "
                f"{stat.skipped:8d} "
                f"{stat.numel_sum:12d} {marker}"
            )

        low_count = sum(1 for _name, _sort_key, stat in rows if stat.avg_pcc is not None and stat.avg_pcc < args.min_pcc)
        print("=" * 110)
        print(f"Layers below PCC {args.min_pcc:.4f}: {low_count}")

        if args.focus_upstream_encoder:
            upstream_rows = [
                (name, sort_key, stat)
                for name, sort_key, stat in rows
                if is_upstream_encoder_layer(name)
            ]
            print("=" * 110)
            print("Focused upstream encoder cross-attention report:")
            if not upstream_rows:
                print("  <none>")
            else:
                print(f"{'Layer':70} {'avg_pcc':>10} {'min_pcc':>10} {'calls':>8} {'skipped':>8} {'numel':>12}")
                for name, _sort_key, stat in upstream_rows:
                    avg = stat.avg_pcc
                    marker = "LOW" if avg is not None and avg < args.min_pcc else ""
                    print(
                        f"{name:70} "
                        f"{format_pcc(avg):>10} "
                        f"{format_pcc(stat.min_pcc if stat.count else None):>10} "
                        f"{stat.count:8d} "
                        f"{stat.skipped:8d} "
                        f"{stat.numel_sum:12d} {marker}"
                    )
            print("=" * 110)


if __name__ == "__main__":
    main()
