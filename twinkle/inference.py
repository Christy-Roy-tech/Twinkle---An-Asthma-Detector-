"""
Twinkle 1D-CNN ONNX Inference Engine.

Primary runtime: `onnxruntime.InferenceSession` (for Qualcomm QRB2210 Debian Linux).
Fallback runtime: Direct ONNX protobuf weight extractor + pure-Python 1D-CNN
forward pass reading the exact same `models/twinkle_cnn.onnx` binary when
`onnxruntime` is not installed in the host environment.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Tensor Extractor (for zero-dependency fallback)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_pb_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_tensor_proto(raw: bytes) -> Tuple[str, List[int], List[float]]:
    dims: List[int] = []
    name = ""
    values: List[float] = []
    for fnum, wtype, val in _iter_pb_fields(raw):
        if fnum == 1 and wtype == 0:
            dims.append(int(val))
        elif fnum == 1 and wtype == 2:
            sub_pos = 0
            while sub_pos < len(val):
                d, sub_pos = _read_varint(val, sub_pos)
                dims.append(int(d))
        elif fnum == 9 and wtype == 2:
            name = val.decode("utf-8")
        elif fnum == 13 and wtype == 2:
            count = len(val) // 4
            values = list(struct.unpack(f"<{count}f", val))
        elif fnum == 4 and wtype == 2:
            count = len(val) // 4
            values.extend(struct.unpack(f"<{count}f", val))
    return name, dims, values


def load_onnx_initializers(onnx_path: Path) -> Dict[str, Tuple[List[int], List[float]]]:
    """Extract all GraphProto initializer tensors directly from an .onnx file."""
    model_bytes = onnx_path.read_bytes()
    graph_bytes = b""
    for fnum, wtype, val in _iter_pb_fields(model_bytes):
        if fnum == 7 and wtype == 2:  # ModelProto.graph
            graph_bytes = val
            break
    if not graph_bytes:
        raise ValueError(f"Invalid ONNX model (missing GraphProto): {onnx_path}")

    tensors: Dict[str, Tuple[List[int], List[float]]] = {}
    for fnum, wtype, val in _iter_pb_fields(graph_bytes):
        if fnum == 5 and wtype == 2:  # GraphProto.initializer
            name, dims, values = _parse_tensor_proto(val)
            if name:
                tensors[name] = (dims, values)
    return tensors


# ---------------------------------------------------------------------------
# Inference Wrapper
# ---------------------------------------------------------------------------
class BronchospasmCNNInference:
    """Runs 1D-CNN inference over a [1, 7, 30] normalized feature window."""

    def __init__(self, onnx_path: Path, meta_path: Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path)
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

        self.feature_names: List[str] = list(self.meta["feature_names"])
        self.norm_mean: List[float] = [float(v) for v in self.meta["norm_mean"]]
        self.norm_scale: List[float] = [float(v) for v in self.meta["norm_scale"]]
        self.window_len: int = int(self.meta["input_shape"][2])
        self.input_name: str = str(self.meta["input_name"])
        self.output_name: str = str(self.meta["output_name"])

        self._ort_session = None
        self._np = None
        self._weights: Dict[str, Tuple[List[int], List[float]]] = {}
        self.backend_name = "onnx-pure-fallback"

        try:
            import numpy as np  # type: ignore
            import onnxruntime as ort  # type: ignore

            self._np = np
            self._ort_session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self.backend_name = "onnxruntime"
        except Exception:
            self._weights = load_onnx_initializers(self.onnx_path)
            self.backend_name = "onnx-pure-fallback"

    def normalize_sample(self, raw_7: Sequence[float]) -> List[float]:
        return [
            (float(raw_7[i]) - self.norm_mean[i]) / self.norm_scale[i]
            for i in range(len(self.feature_names))
        ]

    def predict_window(self, normalized_channels: Sequence[Sequence[float]]) -> float:
        """
        Predict bronchospasm risk probability in [0.0, 1.0].
        `normalized_channels` has shape (7, 30).
        """
        if self._ort_session is not None and self._np is not None:
            arr = self._np.asarray(normalized_channels, dtype=self._np.float32).reshape(
                1, len(self.feature_names), self.window_len
            )
            outputs = self._ort_session.run([self.output_name], {self.input_name: arr})
            return float(outputs[0][0][0])

        return self._predict_pure_python(normalized_channels)

    @staticmethod
    def _conv1d_relu(
        x: List[List[float]],
        w_dims: List[int],
        w_vals: List[float],
        b_vals: List[float],
    ) -> List[List[float]]:
        out_c, in_c, k = w_dims
        length = len(x[0])
        out = [[0.0] * length for _ in range(out_c)]
        for oc in range(out_c):
            bias = b_vals[oc]
            oc_off = oc * in_c * k
            for t in range(length):
                acc = bias
                for ic in range(in_c):
                    w_base = oc_off + ic * k
                    x_ic = x[ic]
                    if t > 0:
                        acc += x_ic[t - 1] * w_vals[w_base]
                    acc += x_ic[t] * w_vals[w_base + 1]
                    if t + 1 < length:
                        acc += x_ic[t + 1] * w_vals[w_base + 2]
                out[oc][t] = acc if acc > 0.0 else 0.0
        return out

    def _predict_pure_python(self, x: Sequence[Sequence[float]]) -> float:
        x_list = [list(ch) for ch in x]
        c1_w_dims, c1_w = self._weights["conv1.weight"]
        _, c1_b = self._weights["conv1.bias"]
        a1 = self._conv1d_relu(x_list, c1_w_dims, c1_w, c1_b)

        c2_w_dims, c2_w = self._weights["conv2.weight"]
        _, c2_b = self._weights["conv2.bias"]
        a2 = self._conv1d_relu(a1, c2_w_dims, c2_w, c2_b)

        length = len(a2[0])
        gap = [sum(ch) / length for ch in a2]

        fc1_dims, fc1_w = self._weights["fc1.weight"]
        _, fc1_b = self._weights["fc1.bias"]
        fc1_out, fc1_in = fc1_dims
        a3 = []
        for o in range(fc1_out):
            row = o * fc1_in
            v = fc1_b[o] + sum(gap[i] * fc1_w[row + i] for i in range(fc1_in))
            a3.append(v if v > 0.0 else 0.0)

        fc2_dims, fc2_w = self._weights["fc2.weight"]
        _, fc2_b = self._weights["fc2.bias"]
        _, fc2_in = fc2_dims
        logit = fc2_b[0] + sum(a3[i] * fc2_w[i] for i in range(fc2_in))
        logit = max(-20.0, min(20.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))
