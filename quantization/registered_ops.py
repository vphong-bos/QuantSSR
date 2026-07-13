from mmcv.cnn.bricks.wrappers import Linear
from aimet_torch.v2.nn import QuantizationMixin
from aimet_torch import onnx_utils as aimet_onnx_utils
import torch

@QuantizationMixin.implements(Linear)
class QuantizedLinear(QuantizationMixin, Linear):

    def __quant_init__(self):
        super().__quant_init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)


def _register_aimet_linear_param_mappings() -> None:
    """
    Teach AIMET's ONNX export utilities to treat MMCV Linear wrappers and our
    QuantizedLinear subclass the same way as torch.nn.Linear when renaming
    initializer tensors back to PyTorch parameter names.
    """
    base_mapping = aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name[
        torch.nn.Linear
    ]
    base_index_mapping = (
        aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name_index_based[
            torch.nn.Linear
        ]
    )

    aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name[Linear] = dict(
        base_mapping
    )
    aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name_index_based[
        Linear
    ] = dict(base_index_mapping)

    aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name[
        QuantizedLinear
    ] = dict(base_mapping)
    aimet_onnx_utils.onnx_subgraph_op_to_pytorch_module_param_name_index_based[
        QuantizedLinear
    ] = dict(base_index_mapping)


_register_aimet_linear_param_mappings()
