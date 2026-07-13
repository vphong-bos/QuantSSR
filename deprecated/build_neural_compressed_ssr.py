#!/usr/bin/env python3
import argparse
import inspect
import shutil
import os
import os.path as osp
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from contextlib import contextmanager

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mmcv import DictAction
from onnx_neural_compressor import data_reader
from onnx_neural_compressor.quantization import config, quantize
from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process

from evaluation.eval_dataset import build_eval_loader, extract_data
from evaluation.eval_metrics import evaluate_model
from QuantizedSSR.deprecated.custom_gs_onnx import patch_onnx_file
from quantization.quantize_function import AimetTraceWrapper, move_to_device
from ssr.projects.mmdet3d_plugin.SSR.model import load_default_model


_REGISTERED_CUSTOM_OP_SESSION_OPTIONS: set[int] = set()
DEFAULT_CUDA_EP_OPTIONS: Dict[str, str] = {
    "device_id": "0",
    "arena_extend_strategy": "kNextPowerOfTwo",
    "cudnn_conv_algo_search": "EXHAUSTIVE",
    "do_copy_in_default_stream": "1",
    "cudnn_conv_use_max_workspace": "1",
}


def resolve_supported_opset(requested_opset: Optional[int]) -> int:
    max_supported = None

    try:
        from torch.onnx import _constants as torch_onnx_constants

        max_supported = getattr(torch_onnx_constants, "ONNX_MAX_OPSET", None)
    except Exception:
        max_supported = None

    preferred_default = 17

    if requested_opset is None:
        if max_supported is not None:
            return min(preferred_default, max_supported)
        return preferred_default

    if max_supported is None:
        return requested_opset

    if requested_opset > max_supported:
        print(
            f"[WARN] Requested opset {requested_opset} is not supported by this "
            f"PyTorch build. Falling back to opset {max_supported}."
        )
        return max_supported

    return requested_opset


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and quantize SSR with ONNX Neural Compressor."
    )
    parser.add_argument("--config", type=str, required=True, help="SSR config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="SSR checkpoint path")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--work_dir", type=str, default="quantized_export_inc")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--fuse_conv_bn", action="store_true")
    parser.add_argument(
        "--enable_forward_trace",
        dest="enable_forward_trace",
        action="store_true",
        help="use model.forward_trace() inside AimetTraceWrapper for a simpler export/tracing path",
    )
    parser.add_argument(
        "--disable_forward_trace",
        dest="enable_forward_trace",
        action="store_false",
        help="use the full model forward path inside AimetTraceWrapper",
    )
    parser.set_defaults(enable_forward_trace=True)

    parser.add_argument("--fp32_name", type=str, default="ssr_fp32.onnx")
    parser.add_argument("--preprocessed_name", type=str, default="ssr_fp32.preprocessed.onnx")
    parser.add_argument("--quant_name", type=str, default="ssr_int8.onnx")
    parser.add_argument(
        "--opset_version",
        type=int,
        default=None,
        help="ONNX opset to export with; omit to use the preferred safe opset for this exporter",
    )
    parser.add_argument("--skip_onnx_preprocess", action="store_true")
    parser.add_argument("--skip_preprocess_optimization", action="store_true")
    parser.add_argument("--skip_symbolic_shape_inference", action="store_true")
    parser.add_argument("--disable_auto_merge", action="store_true")
    parser.add_argument(
        "--enable_custom_gridsample",
        dest="enable_custom_gridsample",
        action="store_true",
        help="Rewrite ONNX GridSample nodes to the repo custom op before preprocessing and quantization",
    )
    parser.add_argument(
        "--disable_custom_gridsample",
        dest="enable_custom_gridsample",
        action="store_false",
        help="Keep exported ONNX GridSample nodes unchanged",
    )
    parser.set_defaults(enable_custom_gridsample=True)

    parser.add_argument("--per_channel", action="store_true")
    parser.add_argument("--disable_per_channel", action="store_true")
    parser.add_argument("--quant_format", choices=["QOperator", "QDQ"], default="QOperator")
    parser.add_argument(
        "--activation_symmetric",
        dest="activation_symmetric",
        action="store_true",
        help="use symmetric activation quantization for INC/ORT",
    )
    parser.add_argument(
        "--disable_activation_symmetric",
        dest="activation_symmetric",
        action="store_false",
        help="use asymmetric activation quantization for INC/ORT",
    )
    parser.add_argument(
        "--weight_symmetric",
        dest="weight_symmetric",
        action="store_true",
        help="use symmetric weight quantization for INC/ORT",
    )
    parser.add_argument(
        "--disable_weight_symmetric",
        dest="weight_symmetric",
        action="store_false",
        help="use asymmetric weight quantization for INC/ORT",
    )
    parser.set_defaults(activation_symmetric=True, weight_symmetric=True)
    parser.add_argument(
        "--op_types_to_quantize",
        nargs="+",
        default=None,
        help="ONNX op types to quantize; omit to let INC quantize all supported op types",
    )

    parser.add_argument(
        "--num_calib_samples",
        type=int,
        default=32,
        help="Maximum number of calibration samples to consume from the SSR validation loader",
    )
    parser.add_argument(
        "--eval_max_samples",
        type=int,
        default=81,
        help="Maximum number of samples for optional FP32/INT8 evaluation",
    )
    parser.add_argument("--skip_fp32_eval", action="store_true")
    parser.add_argument("--skip_int8_eval", action="store_true")

    parser.add_argument("--exclude_nodes", nargs="*", default=[])
    parser.add_argument("--exclude_nodes_file", type=str, default=None)
    parser.add_argument("--auto_exclude_last_conv_count", type=int, default=0)

    return parser.parse_args(argv)


def set_random_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_torch_device(requested_device: str) -> torch.device:
    if not requested_device.startswith("cuda"):
        return torch.device(requested_device)

    if not torch.cuda.is_available():
        print(
            f"[WARN] Requested torch device '{requested_device}' but CUDA is not available. "
            "Falling back to CPU for PyTorch stages."
        )
        return torch.device("cpu")

    try:
        probe = torch.zeros(1, device=requested_device)
        _ = probe + 1
        return torch.device(requested_device)
    except Exception as exc:
        print(
            f"[WARN] PyTorch cannot execute on '{requested_device}' in this environment: {exc}"
        )
        print("[WARN] Falling back to CPU for PyTorch stages. ONNX Runtime eval may still use CUDA.")
        return torch.device("cpu")


def normalize_trace_input(img: torch.Tensor) -> torch.Tensor:
    if isinstance(img, list):
        if len(img) != 1:
            raise ValueError(f"Unexpected img list length: {len(img)}")
        img = img[0]

    if not torch.is_tensor(img):
        raise TypeError(f"Expected img tensor, got {type(img)}")

    if img.ndim == 6:
        if img.shape[1] != 1:
            raise ValueError(f"Unexpected 6D img shape: {tuple(img.shape)}")
        img = img[:, 0]

    if img.ndim == 5:
        if img.shape[0] != 1:
            raise ValueError(
                f"Expected first dimension 1 before tracing/export, got {tuple(img.shape)}"
            )
        img = img[0]

    if img.ndim != 4:
        raise ValueError(f"Expected rank-4 trace input, got shape {tuple(img.shape)}")

    return img.contiguous()


def prepare_ssr_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return move_to_device(extract_data(batch), device)


def get_dummy_input_from_batch(batch: Dict[str, Any]) -> torch.Tensor:
    return normalize_trace_input(batch["img"])


def reset_temporal_state_if_present(model: torch.nn.Module) -> None:
    if hasattr(model, "prev_frame_info") and isinstance(model.prev_frame_info, dict):
        model.prev_frame_info["disable_temporal_trace"] = True
        model.prev_frame_info.update(
            {
                "prev_bev": None,
                "scene_token": None,
                "prev_pos": 0,
                "prev_angle": 0,
            }
        )


def evaluate_ssr_backend(
    backend: str,
    data_loader,
    dataset,
    device: str,
    max_samples: Optional[int],
    model: Optional[torch.nn.Module] = None,
    session: Optional[ort.InferenceSession] = None,
) -> Dict[str, Any]:
    model_obj = {
        "backend": backend,
        "model": model,
        "session": session,
        "input_name": None if session is None else session.get_inputs()[0].name,
        "output_names": None if session is None else [o.name for o in session.get_outputs()],
        "device": device,
    }
    results = evaluate_model(
        model_obj=model_obj,
        data_loader=data_loader,
        max_samples=max_samples,
        device=device,
    )
    return dataset.evaluate(results, metric=["bbox"])


def load_excluded_node_names(path: Optional[str]) -> list[str]:
    if not path:
        return []
    if not osp.isfile(path):
        raise FileNotFoundError(f"exclude_nodes_file not found: {path}")

    names = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.append(line)
    return names


def get_last_conv_node_names(model_path: str, count: int) -> list[str]:
    if count <= 0:
        return []

    model = onnx.load(model_path)
    conv_nodes = [node for node in model.graph.node if node.op_type == "Conv"]
    selected = conv_nodes[-count:] if count < len(conv_nodes) else conv_nodes

    names = []
    unnamed_idx = 0
    for node in selected:
        if node.name:
            names.append(node.name)
        else:
            print(
                "[WARN] Found Conv node without a stable name; "
                f"cannot auto-exclude it reliably: outputs={list(node.output)}"
            )
            names.append(f"__unnamed_conv_{unnamed_idx}")
            unnamed_idx += 1
    return names


def collect_onnx_op_counts(model_path: str) -> Dict[str, int]:
    model = onnx.load(model_path)
    op_counts: Dict[str, int] = {}
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    print(f"[INFO] ONNX stats for: {model_path}")
    for op_name in [
        "Conv",
        "MatMul",
        "QuantizeLinear",
        "DequantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
    ]:
        print(f"  {op_name:<16}: {op_counts.get(op_name, 0)}")
    return op_counts


def export_fp32_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: str,
    opset_version: int,
) -> None:
    os.makedirs(osp.dirname(output_path), exist_ok=True)
    resolved_opset = resolve_supported_opset(opset_version)
    print(f"[INFO] Exporting FP32 ONNX to: {output_path}")
    print(f"[INFO] Using ONNX opset: {resolved_opset}")

    with torch.no_grad():
        sample_outputs = model(dummy_input)

    if torch.is_tensor(sample_outputs):
        num_outputs = 1
    elif isinstance(sample_outputs, (list, tuple)):
        num_outputs = len(sample_outputs)
    else:
        raise TypeError(
            f"Expected tensor/tuple/list outputs from export model, got {type(sample_outputs)}"
        )

    default_output_names = ["ego_fut_preds", "ego_fut_cmd", "metric_tensor"]
    output_names = []
    for idx in range(num_outputs):
        if idx < len(default_output_names):
            output_names.append(default_output_names[idx])
        else:
            output_names.append(f"output_{idx}")

    print(f"[INFO] Export output names: {output_names}")

    def _run_export(target_opset: int) -> None:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=["input"],
            output_names=output_names,
            opset_version=target_opset,
            do_constant_folding=True,
            # dynamo=False,
        )

    try:
        _run_export(resolved_opset)
    except Exception as exc:
        error_text = str(exc)
        reduce_mean_axes_error = (
            "Unrecognized attribute: axes for operator ReduceMean" in error_text
        )
        if reduce_mean_axes_error and resolved_opset > 17:
            print(
                f"[WARN] Export failed at opset {resolved_opset} because this PyTorch "
                "export path emitted a ReduceMean schema that is incompatible with the "
                "selected opset. Retrying with opset 17."
            )
            _run_export(17)
        else:
            raise

    fp32_stats = collect_onnx_op_counts(output_path)
    if fp32_stats.get("QuantizeLinear", 0) > 0 or fp32_stats.get("DequantizeLinear", 0) > 0:
        raise RuntimeError("FP32 export unexpectedly contains quantize/dequantize nodes.")


def rewrite_gridsample_for_build(src_path: str) -> str:
    src = osp.abspath(src_path)
    root, ext = osp.splitext(src)
    dst = f"{root}_custom_gs{ext}"
    replaced = patch_onnx_file(
        Path(src),
        Path(dst),
        explicit_targets=None,
        rewrite_all=True,
    )
    print(
        f"[INFO] Rewrote {replaced} GridSample node(s) for build flow: "
        f"{src} -> {dst}"
    )
    return dst


def run_onnx_preprocessing(
    input_onnx_path: str,
    output_onnx_path: str,
    skip_optimization: bool,
    skip_symbolic_shape: bool,
    auto_merge: bool,
) -> str:
    os.makedirs(osp.dirname(output_onnx_path), exist_ok=True)
    print("[INFO] Running ONNX Runtime quantization pre-processing...")

    def _run_preprocess(local_skip_optimization: bool, local_skip_symbolic_shape: bool) -> None:
        quant_pre_process(
            input_model_path=input_onnx_path,
            output_model_path=output_onnx_path,
            skip_optimization=local_skip_optimization,
            skip_symbolic_shape=local_skip_symbolic_shape,
            auto_merge=auto_merge,
        )

    def _use_original_model(reason: str) -> str:
        print(f"[WARN] {reason}")
        print("[WARN] Falling back to the original exported FP32 ONNX without ORT preprocessing.")
        shutil.copyfile(input_onnx_path, output_onnx_path)
        return input_onnx_path

    try:
        _run_preprocess(skip_optimization, skip_symbolic_shape)
    except Exception as exc:
        error_text = str(exc)
        is_gridsample_ort_gap = "Could not find an implementation for GridSample" in error_text
        optimized_proto_missing = "Unable to open proto file" in error_text

        if (is_gridsample_ort_gap or optimized_proto_missing) and not skip_optimization:
            print(
                "[WARN] ONNX Runtime preprocessing hit a GridSample CPU-kernel limitation. "
                "Retrying with optimization disabled."
            )
            try:
                _run_preprocess(True, skip_symbolic_shape)
            except Exception as retry_exc:
                retry_text = str(retry_exc)
                if (
                    (
                        "Could not find an implementation for GridSample" in retry_text
                        or "Unable to open proto file" in retry_text
                    )
                    and not skip_symbolic_shape
                ):
                    print(
                        "[WARN] Optimization-free preprocessing still hit GridSample handling. "
                        "Retrying with both optimization and symbolic shape inference disabled."
                    )
                    try:
                        _run_preprocess(True, True)
                    except Exception as final_exc:
                        return _use_original_model(
                            "ORT preprocessing still failed after all retries: "
                            f"{final_exc}"
                        )
                else:
                    return _use_original_model(
                        "ORT preprocessing failed after retry with optimization disabled: "
                        f"{retry_exc}"
                    )
        else:
            return _use_original_model(f"ORT preprocessing failed: {exc}")

    collect_onnx_op_counts(output_onnx_path)
    return output_onnx_path


def to_numpy_image(batch: Any) -> np.ndarray:
    if isinstance(batch, dict):
        batch = extract_data(batch)
        img = batch["img"]
    else:
        img = batch

    img = normalize_trace_input(img)
    image = img.detach().cpu().float().numpy()
    return image.astype(np.float32, copy=False)


def create_custom_ort_session_options() -> ort.SessionOptions:
    session_options = ort.SessionOptions()
    register_custom_ops_library_once(session_options)
    return session_options


def register_custom_ops_library_once(session_options: ort.SessionOptions) -> None:
    session_options_id = id(session_options)
    if session_options_id in _REGISTERED_CUSTOM_OP_SESSION_OPTIONS:
        return

    try:
        # Import for side effects so @onnx_op registration runs in this process
        # before ORT tries to resolve ai.onnx.contrib::GridSampleBilinearZerosAC0.
        import quantization.quantize_function  # noqa: F401

        from onnxruntime_extensions import enable_py_op, get_library_path

        enable_py_op(True)
        session_options.register_custom_ops_library(get_library_path())
        _REGISTERED_CUSTOM_OP_SESSION_OPTIONS.add(session_options_id)
    except Exception as exc:
        print(f"[WARN] Could not register ONNX Runtime Extensions custom ops: {exc}")


@contextmanager
def patched_ort_inference_session_for_custom_ops():
    original_inference_session = ort.InferenceSession

    def _patched_inference_session(*args, **kwargs):
        sess_options = kwargs.get("sess_options", None)

        if sess_options is None and len(args) >= 2 and isinstance(args[1], ort.SessionOptions):
            sess_options = args[1]

        if sess_options is None:
            sess_options = create_custom_ort_session_options()
            kwargs["sess_options"] = sess_options

        if len(args) >= 2 and isinstance(args[1], ort.SessionOptions):
            args = list(args)
            args[1] = sess_options
            args = tuple(args)

        return original_inference_session(*args, **kwargs)

    ort.InferenceSession = _patched_inference_session
    try:
        yield
    finally:
        ort.InferenceSession = original_inference_session


class SSRCalibrationDataReader(data_reader.CalibrationDataReader):
    def __init__(self, model_path: str, loader: Iterable[Any], max_samples: int = -1):
        self.loader = loader
        self.max_samples = max_samples
        self._iter = None
        self._count = 0

        session = ort.InferenceSession(
            model_path,
            sess_options=create_custom_ort_session_options(),
            providers=["CPUExecutionProvider"],
        )
        input_names = [x.name for x in session.get_inputs()]
        if len(input_names) != 1:
            raise ValueError(f"Expected exactly 1 ONNX input, got {input_names}")
        self.input_name = input_names[0]
        self.rewind()

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self.max_samples >= 0 and self._count >= self.max_samples:
            return None

        try:
            batch = next(self._iter)
        except StopIteration:
            return None

        image = to_numpy_image(batch)
        batch_count = int(image.shape[0]) if image.ndim > 0 else 1
        self._count += batch_count
        if self._count % 50 == 0:
            print(f"[INFO] Calibration data reader: yielded {self._count} samples so far...")
        return {self.input_name: image}

    def rewind(self) -> None:
        self._iter = iter(self.loader)
        self._count = 0


class SSRStaticQuantConfig(config.StaticQuantConfig):
    def __init__(
        self,
        calibration_data_reader,
        nodes_to_exclude: Optional[list[str]] = None,
        op_types_to_quantize: Optional[list[str]] = None,
        per_channel: bool = True,
        activation_symmetric: bool = True,
        weight_symmetric: bool = True,
        execution_provider: str = "CPUExecutionProvider",
        reduce_range: bool = True,
        quant_format: QuantFormat = QuantFormat.QOperator,
    ):
        super().__init__(
            calibration_data_reader=calibration_data_reader,
            quant_format=quant_format,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            execution_provider=execution_provider,
            per_channel=per_channel,
            reduce_range=reduce_range,
            op_types_to_quantize=op_types_to_quantize,
            nodes_to_exclude=nodes_to_exclude or [],
            extra_options={
                "ActivationSymmetric": activation_symmetric,
                "WeightSymmetric": weight_symmetric,
            },
        )


def export_quantized_onnx_with_inc(
    fp32_onnx_path: str,
    output_path: str,
    calib_loader,
    max_calib_samples: int,
    per_channel: bool,
    activation_symmetric: bool,
    weight_symmetric: bool,
    nodes_to_exclude: Optional[list[str]],
    op_types_to_quantize: Optional[list[str]],
    quant_format: QuantFormat,
) -> None:
    os.makedirs(osp.dirname(output_path), exist_ok=True)
    nodes_to_exclude = nodes_to_exclude or []

    if nodes_to_exclude:
        print("[INFO] Excluding ONNX nodes from quantization:")
        for name in nodes_to_exclude:
            print(f"  - {name}")

    data_reader_obj = SSRCalibrationDataReader(
        model_path=fp32_onnx_path,
        loader=calib_loader,
        max_samples=max_calib_samples,
    )
    quant_cfg = SSRStaticQuantConfig(
        calibration_data_reader=data_reader_obj,
        nodes_to_exclude=nodes_to_exclude,
        op_types_to_quantize=op_types_to_quantize,
        per_channel=per_channel,
        activation_symmetric=activation_symmetric,
        weight_symmetric=weight_symmetric,
        execution_provider="CPUExecutionProvider",
        reduce_range=True,
        quant_format=quant_format,
    )

    print("[INFO] INC quantization config summary:")
    print(f"[INFO]   quant_format      : {quant_format}")
    print(f"[INFO]   activation_type   : {QuantType.QInt8}")
    print(f"[INFO]   weight_type       : {QuantType.QInt8}")
    print(f"[INFO]   activation_sym    : {activation_symmetric}")
    print(f"[INFO]   weight_sym        : {weight_symmetric}")
    print("[INFO]   reduce_range      : True")
    print(f"[INFO]   per_channel       : {per_channel}")
    print(f"[INFO]   op_types_to_quant : {op_types_to_quantize}")

    with patched_ort_inference_session_for_custom_ops():
        quantize(
            model_input=fp32_onnx_path,
            model_output=output_path,
            quant_config=quant_cfg,
            optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        )

    print(f"[INFO] Saved quantized ONNX to: {output_path}")
    quant_stats = collect_onnx_op_counts(output_path)
    qlinear_conv = quant_stats.get("QLinearConv", 0)
    qlinear_matmul = quant_stats.get("QLinearMatMul", 0)
    q_nodes = quant_stats.get("QuantizeLinear", 0)
    dq_nodes = quant_stats.get("DequantizeLinear", 0)

    if quant_format == QuantFormat.QOperator:
        if qlinear_conv == 0 and qlinear_matmul == 0:
            raise RuntimeError(
                "Requested QOperator export, but the output model does not contain "
                "QLinearConv or QLinearMatMul nodes."
            )
        print(
            f"[INFO] Verified QOperator export: "
            f"QLinearConv={qlinear_conv}, QLinearMatMul={qlinear_matmul}"
        )
    else:
        if q_nodes == 0 or dq_nodes == 0:
            raise RuntimeError(
                "Requested QDQ export, but the output model does not contain "
                "QuantizeLinear/DequantizeLinear nodes."
            )
        print(
            f"[INFO] Verified QDQ export: "
            f"QuantizeLinear={q_nodes}, DequantizeLinear={dq_nodes}"
        )


def create_ort_session(
    model_path: str,
    device: str,
) -> ort.InferenceSession:
    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda"):
        cuda_provider = ("CUDAExecutionProvider", dict(DEFAULT_CUDA_EP_OPTIONS))
        providers = [cuda_provider, "CPUExecutionProvider"]

    return ort.InferenceSession(
        model_path,
        sess_options=create_custom_ort_session_options(),
        providers=providers,
    )


def to_quant_format(fmt: str) -> QuantFormat:
    if fmt == "QDQ":
        return QuantFormat.QDQ
    return QuantFormat.QOperator


def main(args: argparse.Namespace) -> None:
    os.makedirs(args.work_dir, exist_ok=True)
    set_random_seed(args.seed, deterministic=args.deterministic)
    device = resolve_torch_device(args.device)

    print("[INFO] Building SSR dataset / dataloader...")
    cfg, dataset, data_loader = build_eval_loader(
        args.config,
        cfg_options=args.cfg_options,
        is_calib=True,
    )

    print("[INFO] Loading SSR FP32 model...")
    model, _ = load_default_model(
        cfg,
        args.checkpoint,
        dataset,
        args.fuse_conv_bn,
        str(device),
    )
    model = model.to(device).eval()
    reset_temporal_state_if_present(model)

    first_batch = next(iter(data_loader))
    prepared_batch = prepare_ssr_batch(first_batch, device)
    dummy_input = get_dummy_input_from_batch(prepared_batch)

    wrapper_kwargs = {"model": model}
    if "use_forward_trace" in inspect.signature(AimetTraceWrapper.__init__).parameters:
        wrapper_kwargs["use_forward_trace"] = args.enable_forward_trace

    wrapped_model = AimetTraceWrapper(**wrapper_kwargs).to(device).eval()
    wrapped_model.set_batch(prepared_batch)

    fp32_onnx_path = osp.join(args.work_dir, args.fp32_name)
    preprocessed_onnx_path = osp.join(args.work_dir, args.preprocessed_name)
    quant_onnx_path = osp.join(args.work_dir, args.quant_name)

    if not args.skip_fp32_eval:
        print("[INFO] Evaluating FP32 torch model...")
        reset_temporal_state_if_present(model)
        fp32_metrics = evaluate_ssr_backend(
            backend="torch",
            data_loader=data_loader,
            dataset=dataset,
            device=str(device),
            max_samples=args.eval_max_samples,
            model=model,
        )
        print(f"[INFO] FP32 metrics: {fp32_metrics}")

    reset_temporal_state_if_present(model)
    export_fp32_onnx(
        model=wrapped_model,
        dummy_input=dummy_input,
        output_path=fp32_onnx_path,
        opset_version=args.opset_version,
    )

    quant_input_path = fp32_onnx_path
    if args.enable_custom_gridsample:
        quant_input_path = rewrite_gridsample_for_build(quant_input_path)

    if args.skip_onnx_preprocess:
        print("[INFO] Skipping ONNX Runtime quantization pre-processing.")
    else:
        quant_input_path = run_onnx_preprocessing(
            input_onnx_path=quant_input_path,
            output_onnx_path=preprocessed_onnx_path,
            skip_optimization=args.skip_preprocess_optimization,
            skip_symbolic_shape=args.skip_symbolic_shape_inference,
            auto_merge=not args.disable_auto_merge,
        )

    file_excluded_nodes = load_excluded_node_names(args.exclude_nodes_file)
    auto_excluded_nodes = get_last_conv_node_names(
        quant_input_path,
        args.auto_exclude_last_conv_count,
    )

    nodes_to_exclude = []
    nodes_to_exclude.extend(args.exclude_nodes)
    nodes_to_exclude.extend(file_excluded_nodes)
    nodes_to_exclude.extend(auto_excluded_nodes)
    seen = set()
    nodes_to_exclude = [name for name in nodes_to_exclude if not (name in seen or seen.add(name))]

    per_channel = False if args.disable_per_channel else args.per_channel
    quant_format = to_quant_format(args.quant_format)

    export_quantized_onnx_with_inc(
        fp32_onnx_path=quant_input_path,
        output_path=quant_onnx_path,
        calib_loader=data_loader,
        max_calib_samples=args.num_calib_samples,
        per_channel=per_channel,
        activation_symmetric=args.activation_symmetric,
        weight_symmetric=args.weight_symmetric,
        nodes_to_exclude=nodes_to_exclude,
        op_types_to_quantize=args.op_types_to_quantize,
        quant_format=quant_format,
    )

    if not args.skip_int8_eval:
        print("[INFO] Evaluating quantized ONNX model...")
        reset_temporal_state_if_present(model)
        if args.device.startswith("cuda"):
            print(f"[INFO] CUDAExecutionProvider options: {DEFAULT_CUDA_EP_OPTIONS}")
        int8_session = create_ort_session(quant_onnx_path, args.device)
        int8_metrics = evaluate_ssr_backend(
            backend="onnx",
            data_loader=data_loader,
            dataset=dataset,
            device=args.device,
            max_samples=args.eval_max_samples,
            session=int8_session,
        )
        print(f"[INFO] INT8 metrics: {int8_metrics}")

    print("[INFO] Done.")


if __name__ == "__main__":
    main(parse_args())
