import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


TensorEncoding = Dict[str, object]
ActivationEncodings = Dict[str, Dict[str, Dict[str, TensorEncoding]]]


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

py_deps = os.environ.get("PY_DEPS_DIR")
if py_deps:
    if py_deps in sys.path:
        sys.path.remove(py_deps)
    sys.path.insert(0, py_deps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract qparams for deformable attention tensors from an AIMET "
            ".encodings export."
        )
    )
    parser.add_argument(
        "--encoding_path",
        required=True,
        help="Path to AIMET torch .encodings JSON.",
    )
    parser.add_argument(
        "--module_filter",
        default=None,
        help=(
            "Only keep discovered deformable attention blocks whose name "
            "contains this substring."
        ),
    )
    parser.add_argument(
        "--kind",
        choices=["all", "spatial", "temporal"],
        default="all",
        help="Limit extraction to spatial cross-attention or temporal self-attention blocks.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the extracted report as JSON.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print full JSON to stdout in addition to the summary table.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Model config path. Required only when runtime shape extraction is requested.",
    )
    parser.add_argument(
        "--quant_weights",
        default=None,
        help="Quantized checkpoint path. Required only when runtime shape extraction is requested.",
    )
    parser.add_argument(
        "--config_path",
        default=None,
        help="Optional AIMET quantsim config path for runtime shape extraction.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for runtime shape extraction.",
    )
    parser.add_argument(
        "--shape_from_runtime",
        action="store_true",
        help="Run one real sample through the quantized model and attach tensor shapes.",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=0,
        help="Eval dataloader sample index to use for runtime shape extraction.",
    )
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Pass through to quantized model loader during runtime shape extraction.",
    )
    parser.add_argument(
        "--enable_bn_fold",
        action="store_true",
        help="Pass through to quantized model loader during runtime shape extraction.",
    )
    return parser.parse_args()


def _convert_onnx_encoding(item: Dict[str, object]) -> TensorEncoding:
    scale = item.get("scale")
    offset = item.get("offset")
    return {
        "bitwidth": item.get("bw"),
        "dtype": str(item.get("dtype", "")).lower(),
        "is_symmetric": str(item.get("is_sym")),
        "offset": offset[0] if isinstance(offset, list) and offset else offset,
        "scale": scale[0] if isinstance(scale, list) and scale else scale,
        "name": item.get("name"),
    }


def load_activation_encodings(path: Path) -> ActivationEncodings:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    activation_encodings = payload.get("activation_encodings")
    if isinstance(activation_encodings, dict):
        return activation_encodings

    if isinstance(activation_encodings, list):
        converted: ActivationEncodings = {}
        for item in activation_encodings:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            module_name = normalize_onnx_activation_name(str(item["name"]))
            if module_name is None:
                continue
            converted[module_name] = {"output": {"0": _convert_onnx_encoding(item)}}
        return converted

    raise ValueError(f"{path} does not contain a valid activation_encodings section")


def normalize_module_name(name: str) -> str:
    if name.startswith("model."):
        return name[len("model."):]
    return name


def normalize_onnx_activation_name(name: str) -> Optional[str]:
    normalized = name.strip("/").replace("/", ".")
    normalized = normalized.replace("layers.layers.", "layers.")
    normalized = normalized.replace("attentions.attentions.", "attentions.")

    suffix_map = {
        ".value_proj#1.end.Add_output_0": ".value_proj",
        ".attention_weights#1.end.Add_output_0": ".attention_weights",
        ".softmax.Softmax_output_0": ".softmax",
        ".output_fake_quant.Add_output_0": ".output_fake_quant",
        ".bilinear_weights_fake_quant.Add_output_0": ".bilinear_weights_fake_quant",
        ".sampling_locations_fake_quant.Add_output_0": ".sampling_locations_fake_quant",
    }
    for suffix, replacement in suffix_map.items():
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)] + replacement
    return None


def detect_block_kind(base_name: str) -> str:
    if ".deformable_attention" in base_name:
        return "spatial"
    return "temporal"


def build_module_label(base_name: str, block_kind: str) -> str:
    normalized = normalize_module_name(base_name)
    parts = normalized.split(".")

    layer_idx = "?"
    attention_idx = "?"

    if "layers" in parts:
        idx = parts.index("layers")
        if idx + 1 < len(parts):
            layer_idx = parts[idx + 1]

    if "attentions" in parts:
        idx = parts.index("attentions")
        if idx + 1 < len(parts):
            attention_idx = parts[idx + 1]

    if block_kind == "spatial":
        attention_name = "spatial_cross_attention"
    else:
        attention_name = "temporal_self_attention"

    return f"encoder_layer_{layer_idx}.{attention_name}_{attention_idx}"


def discover_blocks(
    activation_encodings: ActivationEncodings,
    module_filter: Optional[str],
    kind: str,
) -> List[Tuple[str, str]]:
    suffixes = (
        ".bilinear_weights_fake_quant",
        ".sampling_locations_fake_quant",
        ".output_fake_quant",
        ".value_proj",
        ".softmax",
        ".attention_weights",
    )
    grouped: Dict[str, set] = {}

    for module_name in sorted(activation_encodings.keys()):
        base_name = None
        matched_suffix = None
        for suffix in suffixes:
            if module_name.endswith(suffix):
                base_name = module_name[: -len(suffix)]
                matched_suffix = suffix
                break
        if base_name is None or matched_suffix is None:
            continue
        if ".transformer.encoder." not in base_name or ".attentions." not in base_name:
            continue
        grouped.setdefault(base_name, set()).add(matched_suffix)

    discovered: Dict[str, str] = {}
    for base_name, matched_suffixes in grouped.items():
        if not ({".value_proj", ".output_fake_quant"} & matched_suffixes):
            continue
        block_kind = detect_block_kind(base_name)
        if kind != "all" and block_kind != kind:
            continue
        if module_filter and module_filter not in base_name:
            continue
        discovered[base_name] = block_kind

    return sorted(discovered.items())


def get_tensor_encoding(
    activation_encodings: ActivationEncodings,
    module_name: str,
    io_kind: str = "output",
    index: str = "0",
) -> Optional[TensorEncoding]:
    module_entry = activation_encodings.get(module_name)
    if not isinstance(module_entry, dict):
        return None

    io_entry = module_entry.get(io_kind)
    if not isinstance(io_entry, dict):
        return None

    encoding = io_entry.get(index)
    if not isinstance(encoding, dict):
        return None

    return encoding


def find_first_available(
    activation_encodings: ActivationEncodings,
    candidates: List[Tuple[str, str]],
) -> Tuple[Optional[str], Optional[TensorEncoding]]:
    for module_name, io_kind in candidates:
        encoding = get_tensor_encoding(activation_encodings, module_name, io_kind=io_kind)
        if encoding is not None:
            return module_name, encoding
    return None, None


def build_block_report(
    activation_encodings: ActivationEncodings,
    base_name: str,
    block_kind: str,
) -> Dict[str, object]:
    tensor_candidates = {
        "value": [(f"{base_name}.value_proj", "output")],
        "bilinear_weight": [
            (f"{base_name}.bilinear_weights_fake_quant", "output"),
            (f"{base_name}.sampling_locations_fake_quant", "output"),
        ],
        "attention_weights": [
            (f"{base_name}.softmax", "output"),
            (f"{base_name}.attention_weights", "output"),
        ],
        "output": [(f"{base_name}.output_fake_quant", "output")],
    }

    tensors: Dict[str, object] = {}
    missing: List[str] = []

    for tensor_name, candidates in tensor_candidates.items():
        source_module, encoding = find_first_available(activation_encodings, candidates)
        if encoding is None:
            missing.append(tensor_name)
            tensors[tensor_name] = {
                "source_module": candidates[0][0] if candidates else None,
                "encoding": None,
                "shape": None,
            }
            continue

        tensors[tensor_name] = {
            "source_module": source_module,
            "encoding": encoding,
            "shape": None,
        }

    return {
        "module": base_name,
        "normalized_module": normalize_module_name(base_name),
        "module_label": build_module_label(base_name, block_kind),
        "kind": block_kind,
        "tensors": tensors,
        "missing": missing,
    }


def build_report(
    activation_encodings: ActivationEncodings,
    module_filter: Optional[str],
    kind: str,
) -> Dict[str, object]:
    blocks = discover_blocks(activation_encodings, module_filter=module_filter, kind=kind)
    entries = [
        build_block_report(activation_encodings, base_name=base_name, block_kind=block_kind)
        for base_name, block_kind in blocks
    ]

    return {
        "num_blocks": len(entries),
        "blocks": entries,
    }


def _first_tensor_shape(obj: Any) -> Optional[List[int]]:
    if hasattr(obj, "tensor"):
        obj = obj.tensor
    if isinstance(obj, dict):
        for key in sorted(obj.keys()):
            shape = _first_tensor_shape(obj[key])
            if shape is not None:
                return shape
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            shape = _first_tensor_shape(item)
            if shape is not None:
                return shape
        return None
    try:
        import torch
        if torch.is_tensor(obj):
            return list(obj.shape)
    except Exception:
        return None
    return None


def _extract_checkpoint_state_dict(checkpoint: Any) -> Dict[str, Any]:
    if hasattr(checkpoint, "model") and hasattr(checkpoint.model, "state_dict"):
        state_dict = checkpoint.model.state_dict()
    elif isinstance(checkpoint, dict):
        state_dict = None
        for key in ("state_dict", "model_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                state_dict = value
                break
        if state_dict is None and checkpoint and all(isinstance(k, str) for k in checkpoint.keys()):
            state_dict = checkpoint
        if state_dict is None:
            raise RuntimeError("Unable to extract a state_dict from the provided checkpoint")
    else:
        raise RuntimeError("Unable to extract a state_dict from the provided checkpoint")

    cleaned: Dict[str, Any] = {}
    skip_tokens = (
        ".param_quantizers",
        ".input_quantizers",
        ".output_quantizers",
        ".encoding_analyzer",
        ".min_max_ranges",
    )
    for key, value in state_dict.items():
        if any(token in key for token in skip_tokens):
            continue
        cleaned_key = key[len("model."):] if key.startswith("model.") else key
        cleaned[cleaned_key] = value
    return cleaned


def attach_runtime_shapes(report: Dict[str, object], args: argparse.Namespace) -> None:
    if not args.shape_from_runtime:
        return
    if not args.config or not args.quant_weights:
        raise ValueError(
            "--shape_from_runtime requires both --config and --quant_weights"
        )

    try:
        import torch
        from evaluation.eval_dataset import build_eval_loader
        from quantization.quantize_function import AimetTraceWrapper, run_model_on_batch
        from ssr.projects.mmdet3d_plugin.SSR.utils.builder import build_model
    except ImportError as exc:
        raise RuntimeError(
            "Runtime shape extraction needs the full SSR runtime environment "
            "available in Python, including mmdet/mmcv and the SSR packages. "
            "Use qparam-only mode without --shape_from_runtime, or run this "
            "script inside the same environment you use for SSR evaluation."
        ) from exc

    device = torch.device(args.device)
    cfg, dataset, data_loader = build_eval_loader(args.config)

    batch = None
    for sample_idx, candidate in enumerate(data_loader):
        if sample_idx == args.sample_index:
            batch = candidate
            break
    if batch is None:
        raise IndexError(
            f"sample_index {args.sample_index} is out of range for the eval dataloader"
        )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))

    checkpoint = torch.load(args.quant_weights, map_location="cpu", weights_only=False)
    state_dict = _extract_checkpoint_state_dict(checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[shape] Missing keys while loading checkpoint: {len(missing)}")
    if unexpected:
        print(f"[shape] Unexpected keys while loading checkpoint: {len(unexpected)}")

    if args.fuse_conv_bn:
        from mmcv.cnn import fuse_conv_bn as fuse_conv_bn_model
        model = fuse_conv_bn_model(model)

    if isinstance(checkpoint, dict):
        meta = checkpoint.get("meta", {})
        if isinstance(meta, dict) and "CLASSES" in meta:
            model.CLASSES = meta["CLASSES"]
        if isinstance(meta, dict) and "PALETTE" in meta:
            model.PALETTE = meta["PALETTE"]
        elif dataset is not None and hasattr(dataset, "PALETTE"):
            model.PALETTE = dataset.PALETTE

    model = model.to(device).eval()
    wrapped_model = AimetTraceWrapper(model).to(device).eval()

    module_map = dict(wrapped_model.named_modules())
    captured_shapes: Dict[str, Optional[List[int]]] = {}
    handles = []

    source_modules = sorted(
        {
            tensor_info["source_module"]
            for block in report["blocks"]
            for tensor_info in block["tensors"].values()
            if tensor_info["source_module"]
        }
    )

    def make_hook(module_name: str):
        def hook(_module, _inputs, output):
            if module_name not in captured_shapes:
                captured_shapes[module_name] = _first_tensor_shape(output)
        return hook

    for module_name in source_modules:
        module = module_map.get(module_name)
        if module is None:
            captured_shapes[module_name] = None
            continue
        handles.append(module.register_forward_hook(make_hook(module_name)))

    try:
        with torch.no_grad():
            run_model_on_batch(wrapped_model, batch, device)
    finally:
        for handle in handles:
            handle.remove()

    for block in report["blocks"]:
        for tensor_info in block["tensors"].values():
            source_module = tensor_info["source_module"]
            tensor_info["shape"] = captured_shapes.get(source_module)


def format_qparams(encoding: Optional[TensorEncoding]) -> str:
    if not encoding:
        return "missing"

    scale = encoding.get("scale")
    offset = encoding.get("offset")
    bitwidth = encoding.get("bitwidth")
    min_value = encoding.get("min")
    max_value = encoding.get("max")
    return (
        f"bw={bitwidth} scale={scale} offset={offset} "
        f"min={min_value} max={max_value}"
    )


def format_shape(shape: Optional[List[int]]) -> str:
    if shape is None:
        return "missing"
    return str(tuple(shape))


def print_summary(report: Dict[str, object]) -> None:
    blocks = report["blocks"]
    print(f"Found {report['num_blocks']} deformable attention block(s)")
    print("")

    for block in blocks:
        print(f"[{block['kind']}] {block['module_label']}")
        print(f"  {'module':18} {block['normalized_module']}")
        tensors = block["tensors"]
        for tensor_name in ("value", "bilinear_weight", "attention_weights", "output"):
            tensor_info = tensors[tensor_name]
            source_module = tensor_info["source_module"]
            encoding = tensor_info["encoding"]
            shape = tensor_info.get("shape")
            print(f"  {tensor_name:18} {format_qparams(encoding)}")
            print(f"  {'shape':18} {format_shape(shape)}")
            print(f"  {'source':18} {source_module}")
        if block["missing"]:
            print(f"  missing            {', '.join(block['missing'])}")
        print("")


def main() -> None:
    args = parse_args()
    activation_encodings = load_activation_encodings(Path(args.encoding_path))
    report = build_report(
        activation_encodings,
        module_filter=args.module_filter,
        kind=args.kind,
    )

    attach_runtime_shapes(report, args)
    print_summary(report)

    if args.pretty:
        print(json.dumps(report, indent=2, sort_keys=False))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
