#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import Iterable, Optional

import onnx
from onnx import TensorProto, helper

DEFAULT_SEARCH_ROOTS = [
    "/workspace/quant_pipeline/QuantizedSSR/quantized_export",
    "/workspace/quant_pipeline/QuantizedSSR/quantized_export_inc",
]


def _normalize_target_name(name: str) -> str:
    if not name:
        return name
    if name.startswith("/model/"):
        return name[len("/model") :]
    return name


def should_replace_node(node, explicit_targets: Optional[set[str]], rewrite_all: bool) -> bool:
    if node.op_type != "GridSample":
        return False
    if rewrite_all:
        return True
    if not explicit_targets:
        return False
    return _normalize_target_name(node.name) in explicit_targets


def rewrite_gridsample_nodes(
    model: onnx.ModelProto,
    explicit_targets: Optional[set[str]] = None,
    rewrite_all: bool = True,
) -> int:
    replaced = 0
    new_nodes = []

    for node in model.graph.node:
        if should_replace_node(node, explicit_targets, rewrite_all):
            x_in = node.input[0]
            grid_in = node.input[1]
            y_out = node.output[0]

            cast_grid_out = grid_in + "_cast_float_for_custom_gs"
            cast_node = helper.make_node(
                "Cast",
                inputs=[grid_in],
                outputs=[cast_grid_out],
                name=node.name + "_CastGridToFloat",
                to=TensorProto.FLOAT,
            )

            custom_node = helper.make_node(
                "GridSampleBilinearZerosAC0",
                inputs=[x_in, cast_grid_out],
                outputs=[y_out],
                name=node.name,
                domain="ai.onnx.contrib",
            )

            new_nodes.append(cast_node)
            new_nodes.append(custom_node)
            replaced += 1
        else:
            new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    has_contrib = any(op.domain == "ai.onnx.contrib" for op in model.opset_import)
    if not has_contrib:
        opset = model.opset_import.add()
        opset.domain = "ai.onnx.contrib"
        opset.version = 1

    return replaced


def patch_onnx_file(
    src_path: Path,
    dst_path: Path,
    explicit_targets: Optional[set[str]] = None,
    rewrite_all: bool = True,
) -> int:
    model = onnx.load(str(src_path))
    replaced = rewrite_gridsample_nodes(
        model,
        explicit_targets=explicit_targets,
        rewrite_all=rewrite_all,
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return replaced


def iter_onnx_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.suffix.lower() == ".onnx":
            yield path
        return
    for child in sorted(path.rglob("*.onnx")):
        if child.is_file():
            yield child


def build_output_path(src_path: Path, output_root: Optional[Path], suffix: str) -> Path:
    if output_root is None:
        return src_path.with_name(src_path.stem + suffix + src_path.suffix)

    output_root.mkdir(parents=True, exist_ok=True)
    return output_root / (src_path.stem + suffix + src_path.suffix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rewrite ONNX GridSample nodes to the repo's ai.onnx.contrib custom op."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input ONNX file(s) or directory/directories. Defaults to quantized_export and quantized_export_inc.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional flat output directory. If omitted, writes sibling '*_custom_gs.onnx' files.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_custom_gs",
        help="Suffix for rewritten ONNX filenames when --output-dir is omitted.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Specific GridSample node name to rewrite. Can be passed multiple times.",
    )
    parser.add_argument(
        "--no-rewrite-all",
        action="store_true",
        help="Only rewrite explicitly named --target nodes.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Rewrite ONNX files in place.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_paths = [Path(p) for p in args.inputs] if args.inputs else [Path(p) for p in DEFAULT_SEARCH_ROOTS]
    explicit_targets = {_normalize_target_name(name) for name in args.target}
    rewrite_all = not args.no_rewrite_all
    output_root = None if args.output_dir is None else Path(args.output_dir)

    total_files = 0
    total_replaced = 0

    for input_path in input_paths:
        if not input_path.exists():
            print(f"[WARN] Skipping missing path: {input_path}")
            continue

        for src_path in iter_onnx_files(input_path):
            total_files += 1
            if args.in_place:
                dst_path = src_path
            else:
                dst_path = build_output_path(src_path, output_root, args.suffix)

            replaced = patch_onnx_file(
                src_path,
                dst_path,
                explicit_targets=explicit_targets if explicit_targets else None,
                rewrite_all=rewrite_all,
            )
            total_replaced += replaced
            print(
                f"[INFO] Patched {replaced} GridSample node(s): "
                f"{src_path} -> {dst_path}"
            )

    print(
        f"[INFO] Completed GridSample rewrite across {total_files} file(s); "
        f"replaced {total_replaced} node(s) in total."
    )


if __name__ == "__main__":
    main()
