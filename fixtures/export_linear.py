#!/usr/bin/env python3
"""Turns weights that oracle.Train saved into a linear ONNX model: X [1, inputs] to Y [1, outputs]."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def load_weights(path: Path) -> tuple[int, int, np.ndarray, np.ndarray]:
    lines = path.read_text().strip().splitlines()
    if len(lines) < 2:
        raise ValueError(f"weights file too short: {path}")
    input_dim, output_dim = (int(x) for x in lines[0].split())
    expected = 1 + input_dim + 1
    if len(lines) != expected:
        raise ValueError(
            f"expected {expected} lines (header + {input_dim} weight rows + bias), got {len(lines)}"
        )
    weights = []
    for i in range(input_dim):
        row = [float(x) for x in lines[1 + i].split()]
        if len(row) != output_dim:
            raise ValueError(f"weight row {i}: expected {output_dim} cols, got {len(row)}")
        weights.append(row)
    bias = [float(x) for x in lines[1 + input_dim].split()]
    if len(bias) != output_dim:
        raise ValueError(f"bias: expected {output_dim} values, got {len(bias)}")
    w = np.array(weights, dtype=np.float32)  # [input_dim, output_dim]
    b = np.array(bias, dtype=np.float32)  # [output_dim]
    return input_dim, output_dim, w, b


def export_linear(
    input_dim: int,
    output_dim: int,
    weights: np.ndarray,
    bias: np.ndarray,
    out_path: Path,
) -> None:
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, input_dim])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, output_dim])

    w_init = numpy_helper.from_array(weights, name="W")
    b_init = numpy_helper.from_array(bias.reshape(1, output_dim), name="B")

    matmul = helper.make_node("MatMul", inputs=["X", "W"], outputs=["Mm"])
    add = helper.make_node("Add", inputs=["Mm", "B"], outputs=["Y"])

    graph = helper.make_graph(
        [matmul, add],
        "linear_classifier",
        [x],
        [y],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    out_path.write_bytes(model.SerializeToString())
    print(f"wrote {out_path} ({input_dim} -> {output_dim})")


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {Path(sys.argv[0]).name} weights.txt output.onnx", file=sys.stderr)
        raise SystemExit(2)
    weights_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    input_dim, output_dim, w, b = load_weights(weights_path)
    export_linear(input_dim, output_dim, w, b, out_path)


if __name__ == "__main__":
    main()
