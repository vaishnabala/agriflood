"""ONNX export, dynamic INT8 quantisation, CPU latency and accuracy comparison."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

Arr = npt.NDArray[Any]


def export_onnx(model: nn.Module, channels: int, path: Path, size: int = 256) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.eval().cpu(), (torch.zeros(1, channels, size, size),), str(path),
        input_names=["x"], output_names=["logits"], opset_version=17,
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
    )  # fmt: skip
    return path


def quantise(fp32: Path, int8: Path) -> Path:
    """Dynamic quantisation: weights stored as INT8, activations quantised at run time."""
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    return int8


def session(path: Path, threads: int = 4) -> Callable[[Arr], Arr]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def run(x: Arr) -> Arr:
        out: Arr = sess.run(None, {"x": x.astype(np.float32)})[0]
        return out

    return run


def latency_ms(run: Callable[[Arr], Arr], x: Arr, repeats: int = 20) -> float:
    """Median of ``repeats`` single-chip runs after one warm-up."""
    run(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(x)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))
