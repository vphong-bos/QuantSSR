#!/usr/bin/env python3
"""Top-level entrypoint for SSR ONNX Neural Compressor quantization.

This mirrors the role of build_quantized_model.py for the AIMET flow, but
drives the ONNX Runtime + Neural Compressor export/quantization path instead.
"""

from QuantizedSSR.deprecated.build_neural_compressed_ssr import main, parse_args


if __name__ == "__main__":
    main(parse_args())
