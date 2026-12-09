"""
Twinkle 1D-CNN Trainer & ONNX Opset-13 Exporter
-----------------------------------------------
Trains a compact 1D-CNN for early pediatric bronchospasm risk detection
(children aged 1+) on 15-second (30-sample @ 2 Hz) fused physiological +
outdoor environmental windows, and exports a standard ONNX opset-13 model
to `models/twinkle_cnn.onnx` plus metadata to `models/model_meta.json`.

STRICT FEATURE CONSTRAINTS (NO BME680 / NO VOC / NO GAS RESISTANCE):
  0: flex_norm      [0..1]   (A0 2.2-inch flex sensor chest expansion)
  1: resp_rate      [bpm]    (estimated breathing rate from flex sensor)
  2: hr_bpm         [bpm]    (MAX30102 pulse/heart rate)
  3: motion_energy  [g]      (MPU-6050 dynamic acceleration energy)
  4: pm25           [ug/m3]  (Open-Meteo / air_cache.json)
  5: o3             [ug/m3]  (Open-Meteo / air_cache.json)
  6: humidity       [% RH]   (Open-Meteo / air_cache.json)
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

FEATURE_NAMES: List[str] = [
    "flex_norm",
    "resp_rate",
    "hr_bpm",
    "motion_energy",
    "pm25",
    "o3",
    "humidity",
]

# Normalization constants: (x - mean) / scale
NORM_MEAN: List[float] = [0.50, 26.0, 105.0, 0.15, 35.0, 50.0, 65.0]
NORM_SCALE: List[float] = [0.25, 10.0, 22.0, 0.25, 40.0, 50.0, 15.0]

WINDOW_LEN = 30  # 15 seconds at 2 Hz
NUM_FEATURES = len(FEATURE_NAMES)


def normalize_sample(raw_7: Sequence[float]) -> List[float]:
    return [(raw_7[i] - NORM_MEAN[i]) / NORM_SCALE[i] for i in range(NUM_FEATURES)]


# ---------------------------------------------------------------------------
# Synthetic Pediatric (Age 1+) Cohort Generator
# ---------------------------------------------------------------------------
def _generate_sequence(regime: str, rng: random.Random) -> Tuple[List[List[float]], float]:
    """Generate a (7, 30) normalized sequence and binary label (0.0 or 1.0)."""
    seq = [[0.0] * WINDOW_LEN for _ in range(NUM_FEATURES)]
    phase0 = rng.uniform(0.0, 2.0 * math.pi)

    if regime == "resting_calm":
        label = 0.0
        rr_base = rng.uniform(20.0, 28.0)
        hr_base = rng.uniform(86.0, 112.0)
        amp = rng.uniform(0.24, 0.32)
        motion_base = rng.uniform(0.02, 0.08)
        pm25 = rng.uniform(12.0, 38.0)
        o3 = rng.uniform(18.0, 55.0)
        hum = rng.uniform(50.0, 72.0)
    elif regime == "toddler_play":
        # Normal toddler play: elevated HR/RR + HIGH motion energy -> NO bronchospasm
        label = 0.0
        rr_base = rng.uniform(30.0, 42.0)
        hr_base = rng.uniform(126.0, 158.0)
        amp = rng.uniform(0.26, 0.38)
        motion_base = rng.uniform(0.28, 0.78)
        if rng.random() < 0.5:
            pm25 = rng.uniform(15.0, 40.0)
            o3 = rng.uniform(20.0, 60.0)
            hum = rng.uniform(52.0, 70.0)
        else:
            pm25 = rng.uniform(45.0, 125.0)
            o3 = rng.uniform(60.0, 165.0)
            hum = rng.uniform(70.0, 86.0)
    elif regime == "early_bronchospasm":
        # Resting/quiet toddler with shallow rapid chest expansion + elevated triggers
        label = 1.0
        rr_base = rng.uniform(34.0, 44.0)
        hr_base = rng.uniform(122.0, 146.0)
        amp = rng.uniform(0.11, 0.18)  # Reduced/shallow chest excursion
        motion_base = rng.uniform(0.02, 0.12)
        pm25 = rng.uniform(48.0, 115.0)
        o3 = rng.uniform(72.0, 170.0)
        hum = rng.uniform(74.0, 88.0)
    else:  # acute_trigger
        label = 1.0
        rr_base = rng.uniform(43.0, 58.0)
        hr_base = rng.uniform(142.0, 174.0)
        amp = rng.uniform(0.08, 0.14)  # Labored, very shallow chest excursion
        motion_base = rng.uniform(0.03, 0.14)
        pm25 = rng.uniform(85.0, 145.0)
        o3 = rng.uniform(80.0, 180.0)
        hum = rng.uniform(78.0, 92.0)

    freq_hz = rr_base / 60.0
    for t in range(WINDOW_LEN):
        sec = t * 0.5  # 2 Hz
        wave = math.sin(2.0 * math.pi * freq_hz * sec + phase0)
        # Asymmetric expiratory prolonging in bronchospasm
        if label > 0.5 and wave < 0.0:
            wave *= 0.72
        flex = max(0.02, min(0.98, 0.48 + amp * wave + rng.gauss(0.0, 0.025)))
        rr = max(12.0, min(70.0, rr_base + rng.gauss(0.0, 0.9)))
        hr = max(60.0, min(195.0, hr_base + rng.gauss(0.0, 2.0)))
        mot = max(0.01, motion_base + rng.gauss(0.0, 0.03 if motion_base < 0.2 else 0.09))
        normed = normalize_sample([flex, rr, hr, mot, pm25, o3, hum])
        for c in range(NUM_FEATURES):
            seq[c][t] = normed[c]

    return seq, label


def build_dataset(seed: int = 42, per_regime: int = 100) -> Tuple[List[Tuple[List[List[float]], float]], List[Tuple[List[List[float]], float]]]:
    rng = random.Random(seed)
    regimes = ["resting_calm", "toddler_play", "early_bronchospasm", "acute_trigger"]
    all_items: List[Tuple[List[List[float]], float]] = []
    for r in regimes:
        for _ in range(per_regime):
            all_items.append(_generate_sequence(r, rng))
    rng.shuffle(all_items)
    split = int(0.8 * len(all_items))
    return all_items[:split], all_items[split:]


# ---------------------------------------------------------------------------
# Pure-Python 1D-CNN (Training + Backprop)
# Architecture:
#   Conv1d(7 -> 12, k=3, pad=1) -> ReLU
#   Conv1d(12 -> 12, k=3, pad=1) -> ReLU
#   GlobalAvgPool -> Linear(12 -> 8) -> ReLU -> Linear(8 -> 1) -> Sigmoid
# ---------------------------------------------------------------------------
def _kaiming_init(out_c: int, in_c: int, k: int, rng: random.Random) -> Tuple[List[float], List[float]]:
    std = math.sqrt(2.0 / max(1, in_c * k))
    w = [rng.gauss(0.0, std) for _ in range(out_c * in_c * k)]
    b = [0.0] * out_c
    return w, b


class Tiny1DCNN:
    def __init__(self, seed: int = 1337) -> None:
        rng = random.Random(seed)
        self.c1_in, self.c1_out, self.k1 = NUM_FEATURES, 12, 3
        self.c2_in, self.c2_out, self.k2 = 12, 12, 3
        self.fc1_in, self.fc1_out = 12, 8
        self.fc2_in, self.fc2_out = 8, 1

        self.c1_w, self.c1_b = _kaiming_init(self.c1_out, self.c1_in, self.k1, rng)
        self.c2_w, self.c2_b = _kaiming_init(self.c2_out, self.c2_in, self.k2, rng)
        self.fc1_w, self.fc1_b = _kaiming_init(self.fc1_out, self.fc1_in, 1, rng)
        self.fc2_w, self.fc2_b = _kaiming_init(self.fc2_out, self.fc2_in, 1, rng)

        self._params = [
            self.c1_w, self.c1_b,
            self.c2_w, self.c2_b,
            self.fc1_w, self.fc1_b,
            self.fc2_w, self.fc2_b,
        ]
        self._m = [[0.0] * len(p) for p in self._params]
        self._v = [[0.0] * len(p) for p in self._params]
        self._step = 0

    @staticmethod
    def _conv1d_pad1(x: List[List[float]], w: List[float], b: List[float], in_c: int, out_c: int) -> List[List[float]]:
        length = len(x[0])
        out = [[0.0] * length for _ in range(out_c)]
        for oc in range(out_c):
            bias = b[oc]
            oc_offset = oc * in_c * 3
            for t in range(length):
                acc = bias
                for ic in range(in_c):
                    w_base = oc_offset + ic * 3
                    x_ic = x[ic]
                    if t > 0:
                        acc += x_ic[t - 1] * w[w_base]
                    acc += x_ic[t] * w[w_base + 1]
                    if t + 1 < length:
                        acc += x_ic[t + 1] * w[w_base + 2]
                out[oc][t] = acc
        return out

    def forward_with_cache(self, x: List[List[float]]) -> Tuple[float, Dict]:
        z1 = self._conv1d_pad1(x, self.c1_w, self.c1_b, self.c1_in, self.c1_out)
        a1 = [[v if v > 0.0 else 0.0 for v in ch] for ch in z1]

        z2 = self._conv1d_pad1(a1, self.c2_w, self.c2_b, self.c2_in, self.c2_out)
        a2 = [[v if v > 0.0 else 0.0 for v in ch] for ch in z2]

        length = len(a2[0])
        gap = [sum(ch) / length for ch in a2]

        z3 = [
            self.fc1_b[o] + sum(gap[i] * self.fc1_w[o * self.fc1_in + i] for i in range(self.fc1_in))
            for o in range(self.fc1_out)
        ]
        a3 = [v if v > 0.0 else 0.0 for v in z3]

        logit = self.fc2_b[0] + sum(a3[i] * self.fc2_w[i] for i in range(self.fc2_in))
        logit_clamped = max(-20.0, min(20.0, logit))
        prob = 1.0 / (1.0 + math.exp(-logit_clamped))

        cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "gap": gap, "z3": z3, "a3": a3, "prob": prob}
        return prob, cache

    def predict(self, x: List[List[float]]) -> float:
        prob, _ = self.forward_with_cache(x)
        return prob

    def zero_grads(self) -> List[List[float]]:
        return [[0.0] * len(p) for p in self._params]

    def backward_accumulate(self, cache: Dict, target: float, grads: List[List[float]]) -> float:
        prob = cache["prob"]
        eps = 1e-7
        loss = -(target * math.log(prob + eps) + (1.0 - target) * math.log(1.0 - prob + eps))

        # dL/dlogit for BCE with sigmoid
        d_logit = prob - target

        # FC2 grads
        a3 = cache["a3"]
        for i in range(self.fc2_in):
            grads[6][i] += d_logit * a3[i]
        grads[7][0] += d_logit

        # FC1 grads
        d_a3 = [d_logit * self.fc2_w[i] for i in range(self.fc2_in)]
        z3 = cache["z3"]
        d_z3 = [d_a3[i] if z3[i] > 0.0 else 0.0 for i in range(self.fc1_out)]

        gap = cache["gap"]
        d_gap = [0.0] * self.fc1_in
        for o in range(self.fc1_out):
            dz = d_z3[o]
            grads[5][o] += dz
            row = o * self.fc1_in
            for i in range(self.fc1_in):
                grads[4][row + i] += dz * gap[i]
                d_gap[i] += dz * self.fc1_w[row + i]

        # GlobalAveragePool backward
        a2 = cache["a2"]
        z2 = cache["z2"]
        length = len(a2[0])
        d_z2 = [[0.0] * length for _ in range(self.c2_out)]
        for c in range(self.c2_out):
            g_val = d_gap[c] / length
            for t in range(length):
                if z2[c][t] > 0.0:
                    d_z2[c][t] = g_val

        # Conv2 backward
        a1 = cache["a1"]
        z1 = cache["z1"]
        d_a1 = [[0.0] * length for _ in range(self.c1_out)]
        for oc in range(self.c2_out):
            oc_off = oc * self.c2_in * 3
            for t in range(length):
                dz = d_z2[oc][t]
                if dz == 0.0:
                    continue
                grads[3][oc] += dz
                for ic in range(self.c2_in):
                    w_base = oc_off + ic * 3
                    if t > 0:
                        grads[2][w_base] += dz * a1[ic][t - 1]
                        d_a1[ic][t - 1] += dz * self.c2_w[w_base]
                    grads[2][w_base + 1] += dz * a1[ic][t]
                    d_a1[ic][t] += dz * self.c2_w[w_base + 1]
                    if t + 1 < length:
                        grads[2][w_base + 2] += dz * a1[ic][t + 1]
                        d_a1[ic][t + 1] += dz * self.c2_w[w_base + 2]

        # ReLU1 backward
        d_z1 = [
            [d_a1[c][t] if z1[c][t] > 0.0 else 0.0 for t in range(length)]
            for c in range(self.c1_out)
        ]

        # Conv1 backward
        x = cache["x"]
        for oc in range(self.c1_out):
            oc_off = oc * self.c1_in * 3
            for t in range(length):
                dz = d_z1[oc][t]
                if dz == 0.0:
                    continue
                grads[1][oc] += dz
                for ic in range(self.c1_in):
                    w_base = oc_off + ic * 3
                    if t > 0:
                        grads[0][w_base] += dz * x[ic][t - 1]
                    grads[0][w_base + 1] += dz * x[ic][t]
                    if t + 1 < length:
                        grads[0][w_base + 2] += dz * x[ic][t + 1]

        return loss

    def adam_step(self, grads: List[List[float]], batch_size: int, lr: float = 0.008) -> None:
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._step
        bc2 = 1.0 - b2 ** self._step
        inv_bs = 1.0 / batch_size
        for idx, p in enumerate(self._params):
            g_arr = grads[idx]
            m_arr = self._m[idx]
            v_arr = self._v[idx]
            for j in range(len(p)):
                g = g_arr[j] * inv_bs
                m_arr[j] = b1 * m_arr[j] + (1.0 - b1) * g
                v_arr[j] = b2 * v_arr[j] + (1.0 - b2) * g * g
                m_hat = m_arr[j] / bc1
                v_hat = v_arr[j] / bc2
                p[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)


def evaluate(model: Tiny1DCNN, items: List[Tuple[List[List[float]], float]]) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    loss_sum = 0.0
    eps = 1e-7
    for x, y in items:
        p = model.predict(x)
        loss_sum += -(y * math.log(p + eps) + (1.0 - y) * math.log(1.0 - p + eps))
        pred = 1.0 if p >= 0.5 else 0.0
        if pred == 1.0 and y == 1.0:
            tp += 1
        elif pred == 1.0 and y == 0.0:
            fp += 1
        elif pred == 0.0 and y == 0.0:
            tn += 1
        else:
            fn += 1
    total = max(1, len(items))
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "loss": round(loss_sum / total, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def train_model(epochs: int = 28, batch_size: int = 32) -> Tuple[Tiny1DCNN, Dict[str, float]]:
    train_set, val_set = build_dataset(seed=42, per_regime=100)
    model = Tiny1DCNN(seed=1337)
    rng = random.Random(7)

    for epoch in range(1, epochs + 1):
        rng.shuffle(train_set)
        for i in range(0, len(train_set), batch_size):
            batch = train_set[i : i + batch_size]
            grads = model.zero_grads()
            for x, y in batch:
                _, cache = model.forward_with_cache(x)
                model.backward_accumulate(cache, y, grads)
            model.adam_step(grads, len(batch), lr=0.01 if epoch < 15 else 0.004)

    metrics = evaluate(model, val_set)
    return model, metrics


# ---------------------------------------------------------------------------
# Minimal Pure-Python ONNX Opset-13 Protobuf Serializer
# ---------------------------------------------------------------------------
def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _field_float(field_num: int, val: float) -> bytes:
    return _encode_varint((field_num << 3) | 5) + struct.pack("<f", val)


def _make_tensor_proto(name: str, dims: List[int], values: List[float]) -> bytes:
    parts = [
        *(_field_varint(1, d) for d in dims),
        _field_varint(2, 1),  # FLOAT = 1
        _field_str(9, name),
        _field_bytes(13, struct.pack(f"<{len(values)}f", *values)),
    ]
    return b"".join(parts)


def _make_value_info(name: str, dims: List[int]) -> bytes:
    dim_msgs = [_field_bytes(1, _field_varint(1, d)) for d in dims]  # TensorShapeProto.dim -> Dimension.dim_value
    shape_msg = b"".join(dim_msgs)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape_msg)  # elem_type=FLOAT(1), shape
    type_proto = _field_bytes(1, tensor_type)  # TypeProto.tensor_type
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def _attr_float(name: str, val: float) -> bytes:
    return _field_str(1, name) + _field_float(2, val) + _field_varint(20, 1)


def _attr_ints(name: str, vals: List[int]) -> bytes:
    return b"".join([_field_str(1, name), *(_field_varint(8, v) for v in vals), _field_varint(20, 7)])


def _make_node(op_type: str, name: str, inputs: List[str], outputs: List[str], attrs: List[bytes] = ()) -> bytes:
    parts = [
        *(_field_str(1, inp) for inp in inputs),
        *(_field_str(2, out) for out in outputs),
        _field_str(3, name),
        _field_str(4, op_type),
        *(_field_bytes(6, a) for a in attrs),
    ]
    return b"".join(parts)


def export_onnx(model: Tiny1DCNN, output_path: Path) -> None:
    initializers = [
        _make_tensor_proto("conv1.weight", [model.c1_out, model.c1_in, model.k1], model.c1_w),
        _make_tensor_proto("conv1.bias", [model.c1_out], model.c1_b),
        _make_tensor_proto("conv2.weight", [model.c2_out, model.c2_in, model.k2], model.c2_w),
        _make_tensor_proto("conv2.bias", [model.c2_out], model.c2_b),
        _make_tensor_proto("fc1.weight", [model.fc1_out, model.fc1_in], model.fc1_w),
        _make_tensor_proto("fc1.bias", [model.fc1_out], model.fc1_b),
        _make_tensor_proto("fc2.weight", [model.fc2_out, model.fc2_in], model.fc2_w),
        _make_tensor_proto("fc2.bias", [model.fc2_out], model.fc2_b),
    ]

    conv_attrs = [
        _attr_ints("kernel_shape", [3]),
        _attr_ints("pads", [1, 1]),
        _attr_ints("strides", [1]),
        _attr_ints("dilations", [1]),
        _attr_int("group", 1),
    ]
    gemm_attrs = [
        _attr_float("alpha", 1.0),
        _attr_float("beta", 1.0),
        _attr_int("transB", 1),
    ]

    nodes = [
        _make_node("Conv", "conv1", ["input", "conv1.weight", "conv1.bias"], ["c1_out"], conv_attrs),
        _make_node("Relu", "relu1", ["c1_out"], ["r1_out"]),
        _make_node("Conv", "conv2", ["r1_out", "conv2.weight", "conv2.bias"], ["c2_out"], conv_attrs),
        _make_node("Relu", "relu2", ["c2_out"], ["r2_out"]),
        _make_node("GlobalAveragePool", "gap", ["r2_out"], ["gap_out"]),
        _make_node("Flatten", "flatten", ["gap_out"], ["flat_out"], [_attr_int("axis", 1)]),
        _make_node("Gemm", "fc1", ["flat_out", "fc1.weight", "fc1.bias"], ["fc1_out"], gemm_attrs),
        _make_node("Relu", "relu3", ["fc1_out"], ["r3_out"]),
        _make_node("Gemm", "fc2", ["r3_out", "fc2.weight", "fc2.bias"], ["logits"], gemm_attrs),
        _make_node("Sigmoid", "sigmoid", ["logits"], ["risk_prob"]),
    ]

    graph_parts = [
        *(_field_bytes(1, n) for n in nodes),
        _field_str(2, "twinkle_1d_cnn"),
        *(_field_bytes(5, init) for init in initializers),
        _field_bytes(11, _make_value_info("input", [1, NUM_FEATURES, WINDOW_LEN])),
        _field_bytes(12, _make_value_info("risk_prob", [1, 1])),
    ]
    graph_proto = b"".join(graph_parts)

    opset_proto = _field_str(1, "") + _field_varint(2, 13)
    model_proto = b"".join([
        _field_varint(1, 8),  # ir_version = 8
        _field_str(2, "twinkle-1dcnn-exporter"),
        _field_str(3, "1.0.0"),
        _field_varint(5, 1),  # model_version = 1
        _field_str(6, "Twinkle 1D-CNN pediatric bronchospasm early-warning model (no BME680/VOC)."),
        _field_bytes(7, graph_proto),
        _field_bytes(8, opset_proto),
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(model_proto)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    onnx_path = root / "models" / "twinkle_cnn.onnx"
    meta_path = root / "models" / "model_meta.json"

    model, metrics = train_model(epochs=28, batch_size=32)
    export_onnx(model, onnx_path)

    meta = {
        "model_name": "twinkle_1d_cnn",
        "opset": 13,
        "ir_version": 8,
        "input_name": "input",
        "output_name": "risk_prob",
        "input_shape": [1, NUM_FEATURES, WINDOW_LEN],
        "feature_names": FEATURE_NAMES,
        "norm_mean": NORM_MEAN,
        "norm_scale": NORM_SCALE,
        "risk_thresholds": {"moderate": 0.40, "high": 0.70},
        "validation_metrics": metrics,
        "bme680_present": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"Validation metrics: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
