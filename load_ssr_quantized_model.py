import argparse
import os
import os.path as osp
import sys
import time
from typing import Any, Dict


def _configure_python_path() -> None:
    py_deps = os.environ.get("PY_DEPS_DIR")
    if py_deps:
        if py_deps in sys.path:
            sys.path.remove(py_deps)
        sys.path.insert(0, py_deps)

    sys.path.append("")

    print("PY_DEPS_DIR =", py_deps)
    print("sys.path[:6] =", sys.path[:6])


_configure_python_path()

import torch
import mmcv
from mmcv.cnn.bricks.drop import Dropout

from aimet_torch.nn import QuantizationMixin
from aimet_torch.v2.nn import QuantizationMixin as QuantizationMixinV2

from mmdet.models.losses.focal_loss import FocalLoss
from mmdet.models.losses.iou_loss import GIoULoss
from mmdet.models.losses.smooth_l1_loss import L1Loss

from quantization.quantize_function import load_quantized_model
from quantization.registered_ops import QuantizedLinear  # noqa: F401
from ssr.projects.mmdet3d_plugin.SSR.modules.temporal_self_attention import DummyQuant


print("mmcv loaded from:", mmcv.__file__)

QuantizationMixinV2.ignore(FocalLoss)
QuantizationMixinV2.ignore(L1Loss)
QuantizationMixinV2.ignore(GIoULoss)
QuantizationMixinV2.ignore(Dropout)


@QuantizationMixin.implements(DummyQuant)
class QuantizedDummyQuant(QuantizationMixin, DummyQuant):
    def __quant_init__(self):
        super().__quant_init__()
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])

    def forward(self, x):
        if self.input_quantizers[0]:
            x = self.input_quantizers[0](x)

        with self._patch_quantized_parameters():
            ret = super().forward(x)

        if self.output_quantizers[0]:
            ret = self.output_quantizers[0](ret)

        return ret


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load the SSR quantized model using the same branching logic as run_eval.py"
    )
    parser.add_argument("--config", required=True, help="SSR config file used by the loader")
    parser.add_argument("--quant_weights", required=True, help="Quantized checkpoint or ONNX file")
    parser.add_argument("--encoding_path", default=None, help="Optional AIMET encoding file")
    parser.add_argument("--config_path", default=None, help="QuantSim config file")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device used for torch-based quantized model loading",
    )
    parser.add_argument(
        "--provider",
        choices=["CPUExecutionProvider", "CUDAExecutionProvider"],
        default="CPUExecutionProvider",
        help="ONNX Runtime provider used when quant_weights is an ONNX file",
    )
    parser.add_argument(
        "--graph_optimization_level",
        choices=["disable_all", "basic", "extended", "all"],
        default="disable_all",
        help="ONNX Runtime graph optimization level",
    )
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Apply MMCV fuse_conv_bn before rebuilding a torch quantized model",
    )
    parser.add_argument(
        "--enable_bn_fold",
        action="store_true",
        help="Enable AIMET BN fold on the rebuild-with-encodings path",
    )
    parser.add_argument(
        "--export_dir",
        default="exported_models",
        help="Directory used to write the loaded model structure txt",
    )
    return parser.parse_args()


def export_loaded_model(quant_obj: Dict[str, Any], export_dir: str) -> str:
    os.makedirs(export_dir, exist_ok=True)
    export_path = osp.join(export_dir, f"loaded_quantized_model_{int(time.time())}.txt")

    model = quant_obj.get("model")
    backend = quant_obj.get("backend")

    if model is None:
        exported_text = (
            f"backend: {backend}\n"
            "model: None\n"
            "note: ONNX loading path returns a runtime session instead of a torch module.\n"
        )
    else:
        exported_text = str(model)

    with open(export_path, "w") as handle:
        handle.write(exported_text)

    return export_path


def main() -> None:
    args = parse_args()

    quant_obj = load_quantized_model(
        quant_weights=args.quant_weights,
        device=args.device,
        provider=args.provider,
        graph_optimization_level=args.graph_optimization_level,
        encoding_path=args.encoding_path,
        config=args.config,
        fuse_conv_bn=args.fuse_conv_bn,
        config_path=args.config_path,
        enable_bn_fold=args.enable_bn_fold,
    )

    print("Loaded quantized object backend:", quant_obj.get("backend"))
    print("Loaded quantized object model:", quant_obj.get("model"))
    print("Loaded quantized object session:", quant_obj.get("session"))

    export_path = export_loaded_model(quant_obj, args.export_dir)
    print("Exported loaded model structure to:", export_path)


if __name__ == "__main__":
    main()
