"""
Twinkle 1D-CNN Trainer & ONNX Opset-13 Exporter (Literature-Grounded)
---------------------------------------------------------------------
Trains a compact 1D-CNN for early pediatric bronchospasm risk detection
(children aged 1+) on 15-second (30-sample @ 2 Hz) fused physiological +
outdoor environmental windows, and exports a standard ONNX opset-13 model
to `models/twinkle_cnn.onnx` plus metadata to `models/model_meta.json`.

STRICT 7-CHANNEL INPUT SCHEMA (NO BME680 / NO VOC / NO GAS RESISTANCE):
  0: flex_norm      [0..1]   (A0 2.2-inch flex sensor chest expansion, prototype indicator)
  1: resp_rate      [bpm]    (estimated breathing rate from flex sensor)
  2: hr_bpm         [bpm]    (MAX30102 pulse/heart rate)
  3: motion_energy  [g]      (MPU-6050 dynamic acceleration energy)
  4: pm25           [ug/m3]  (Open-Meteo / air_cache.json)
  5: o3             [ug/m3]  (Open-Meteo / air_cache.json)
  6: humidity       [% RH]   (Open-Meteo / air_cache.json)

Literature Calibration Targets:
  1. Calm Rest (Fleming et al., Lancet 2011; WHO 2021 clean air): target ~0.08 (<0.20)
  2. Active Play (Motion Gate: motion_energy > 0.35):              target ~0.10 (<0.20)
  3. Risk Rising (WHO 2021: pm25 > 15 or o3 > 100 at rest):        target ~0.42
  4. Probable Reaction / Red Zone Danger (+50% rule / Cornwall NHS):target ~0.88
"""

from __future__ import annotations

import json
import math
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
# Literature-Grounded Synthetic Pediatric Cohort (Ages 1-8)
# ---------------------------------------------------------------------------
def _generate_sequence(regime: str, rng: random.Random) -> Tuple[List[List[float]], float]:
    """Generate a (7, 30) normalized sequence and soft target risk in [0, 1]."""
    seq = [[0.0] * WINDOW_LEN for _ in range(NUM_FEATURES)]
    phase0 = rng.uniform(0.0, 2.0 * math.pi)

    # Fleming et al. (Lancet 2011) healthy resting baselines across ages 1-8
    age_1_to_5 = rng.random() < 0.65
    if age_1_to_5:
        rr_baseline = rng.uniform(23.0, 31.0)
        hr_baseline = rng.uniform(98.0, 116.0)
        hr_danger = 140.0
    else:
        rr_baseline = rng.uniform(21.0, 26.0)
        hr_baseline = rng.uniform(91.0, 108.0)
        hr_danger = 125.0

    asymmetric = False
    if regime == "calm_rest":
        target = 0.08
        rr_curr = rr_baseline + rng.uniform(-1.5, 2.0)
        hr_curr = hr_baseline + rng.uniform(-4.0, 5.0)
        amp = rng.uniform(0.24, 0.33)
        motion_base = rng.uniform(0.02, 0.11)
        # Within WHO 2021 guidelines (pm25 <= 15, o3 <= 100)
        pm25 = rng.uniform(4.0, 14.5)
        o3 = rng.uniform(15.0, 68.0)
        hum = rng.uniform(45.0, 68.0)

    elif regime == "active_play":
        # Motion Gate: high motion_energy (>0.35) with elevated HR/RR -> filtered (<0.20)
        target = 0.10
        rr_curr = rr_baseline * rng.uniform(1.25, 1.60)
        hr_curr = hr_baseline * rng.uniform(1.22, 1.48)
        amp = rng.uniform(0.26, 0.38)
        motion_base = rng.uniform(0.36, 0.85)
        if rng.random() < 0.5:
            pm25 = rng.uniform(8.0, 15.0)
            o3 = rng.uniform(20.0, 75.0)
            hum = rng.uniform(48.0, 68.0)
        else:
            pm25 = rng.uniform(25.0, 125.0)
            o3 = rng.uniform(55.0, 165.0)
            hum = rng.uniform(65.0, 86.0)

    elif regime == "risk_rising":
        # WHO 2021 Air Guidelines exceeded (pm25 > 15 or o3 > 100) while resting
        target = 0.42
        rr_curr = rr_baseline * rng.uniform(1.02, 1.18)
        hr_curr = hr_baseline * rng.uniform(1.00, 1.15)
        amp = rng.uniform(0.20, 0.28)
        motion_base = rng.uniform(0.02, 0.12)
        if rng.random() < 0.5:
            pm25 = rng.uniform(16.0, 55.0)
            o3 = rng.uniform(40.0, 135.0)
        else:
            pm25 = rng.uniform(18.0, 85.0)
            o3 = rng.uniform(102.0, 175.0)
        hum = rng.uniform(62.0, 88.0)

    else:  # probable_reaction_danger
        # Clinical Trial +50% rule OR Cornwall NHS limits (RR > 40 or HR > 140/125)
        target = 0.88
        asymmetric = True
        if rng.random() < 0.5:
            # Probable Reaction: +50% over child's resting baseline
            rr_curr = max(rr_baseline * rng.uniform(1.50, 1.72), 36.0)
            hr_curr = max(hr_baseline * rng.uniform(1.45, 1.62), hr_danger - 4.0)
        else:
            # Red Zone Danger: Cornwall NHS cutoffs
            rr_curr = rng.uniform(41.0, 56.0)
            hr_curr = rng.uniform(hr_danger + 2.0, hr_danger + 28.0)
        amp = rng.uniform(0.08, 0.16)  # Shallow rapid chest-effort prototype signal
        motion_base = rng.uniform(0.02, 0.13)
        pm25 = rng.uniform(22.0, 135.0)
        o3 = rng.uniform(50.0, 175.0)
        hum = rng.uniform(68.0, 90.0)

    freq_hz = rr_curr / 60.0
    for t in range(WINDOW_LEN):
        sec = t * 0.5  # 2 Hz
        wave = math.sin(2.0 * math.pi * freq_hz * sec + phase0)
        if asymmetric and wave < 0.0:
            wave *= 0.72
        flex = max(0.02, min(0.98, 0.48 + amp * wave + rng.gauss(0.0, 0.022)))
        rr = max(12.0, min(72.0, rr_curr + rng.gauss(0.0, 0.8)))
        hr = max(60.0, min(200.0, hr_curr + rng.gauss(0.0, 1.8)))
        mot = max(0.01, motion_base + rng.gauss(0.0, 0.025 if motion_base < 0.2 else 0.08))
        normed = normalize_sample([flex, rr, hr, mot, pm25, o3, hum])
        for c in range(NUM_FEATURES):
            seq[c][t] = normed[c]

    return seq, target


def build_dataset(
    seed: int = 42,
    per_regime: int = 70,
) -> Tuple[List[Tuple[List[List[float]], float]], List[Tuple[List[List[float]], float]]]:
    rng = random.Random(seed)
    regimes = ["calm_rest", "active_play", "risk_rising", "probable_reaction_danger"]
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

        # dL/dlogit for soft binary cross-entropy with sigmoid
        d_logit = prob - target

        a3 = cache["a3"]
        for i in range(self.fc2_in):
            grads[6][i] += d_logit * a3[i]
        grads[7][0] += d_logit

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

        a2 = cache["a2"]
        z2 = cache["z2"]
        length = len(a2[0])
        d_z2 = [[0.0] * length for _ in range(self.c2_out)]
        for c in range(self.c2_out):
            g_val = d_gap[c] / length
            for t in range(length):
                if z2[c][t] > 0.0:
                    d_z2[c][t] = g_val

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

        d_z1 = [
            [d_a1[c][t] if z1[c][t] > 0.0 else 0.0 for t in range(length)]
            for c in range(self.c1_out)
        ]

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

    def adam_step(self, grads: List[List[float]], batch_size: int, lr: float = 0.012) -> None:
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


def evaluate_regimes(model: Tiny1DCNN) -> Dict[str, float]:
    rng = random.Random(999)
    regime_means: Dict[str, float] = {}
    total_abs_err = 0.0
    total_n = 0
    for regime, expected in (
        ("calm_rest", 0.08),
        ("active_play", 0.10),
        ("risk_rising", 0.42),
        ("probable_reaction_danger", 0.88),
    ):
        preds = []
        for _ in range(25):
            x, y = _generate_sequence(regime, rng)
            p = model.predict(x)
            preds.append(p)
            total_abs_err += abs(p - y)
            total_n += 1
        regime_means[f"mean_{regime}"] = round(sum(preds) / len(preds), 4)
    regime_means["mae"] = round(total_abs_err / max(1, total_n), 4)
    return regime_means


def train_model(epochs: int = 12, batch_size: int = 24) -> Tuple[Tiny1DCNN, Dict[str, float]]:
    train_set, _ = build_dataset(seed=42, per_regime=60)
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
            model.adam_step(grads, len(batch), lr=0.015 if epoch <= 6 else 0.006)

    metrics = evaluate_regimes(model)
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
        _field_varint(2, 1),
        _field_str(9, name),
        _field_bytes(13, struct.pack(f"<{len(values)}f", *values)),
    ]
    return b"".join(parts)


def _make_value_info(name: str, dims: List[int]) -> bytes:
    dim_msgs = [_field_bytes(1, _field_varint(1, d)) for d in dims]
    shape_msg = b"".join(dim_msgs)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape_msg)
    type_proto = _field_bytes(1, tensor_type)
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
        _field_varint(1, 8),
        _field_str(2, "twinkle-1dcnn-exporter"),
        _field_str(3, "1.1.0"),
        _field_varint(5, 2),
        _field_str(6, "Twinkle 1D-CNN literature-calibrated pediatric bronchospasm model (no BME680/VOC)."),
        _field_bytes(7, graph_proto),
        _field_bytes(8, opset_proto),
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(model_proto)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    onnx_path = root / "models" / "twinkle_cnn.onnx"
    meta_path = root / "models" / "model_meta.json"

    model, metrics = train_model(epochs=12, batch_size=24)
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
        "clinical_calibration": {
            "fleming_2011_ages_1_8_rr_baseline": [21.0, 31.0],
            "fleming_2011_ages_1_8_hr_baseline": [91.0, 116.0],
            "who_2021_pm25_limit_ugm3": 15.0,
            "who_2021_o3_limit_ugm3": 100.0,
            "cornwall_nhs_rr_danger_bpm": 40.0,
            "cornwall_nhs_hr_danger_1_5_bpm": 140.0,
            "cornwall_nhs_hr_danger_6plus_bpm": 125.0,
            "clinical_trial_pct_increase_rule": 0.50,
            "regime_targets": {
                "calm_rest": 0.08,
                "active_play": 0.10,
                "risk_rising": 0.42,
                "probable_reaction_danger": 0.88,
            },
        },
        "validation_metrics": metrics,
        "bme680_present": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"Regime calibration metrics: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
