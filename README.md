<img width="1917" height="1043" alt="image" src="https://github.com/user-attachments/assets/f6747b4b-f060-4ca3-adb2-5b91315f15f8" /># Twinkle — Physical AI Pediatric Bronchospasm Digital Twin

**MakerSpark 8-Hour Hardware Hackathon Project** | Target Hardware: **Arduino UNO Q** (`STM32U585` MCU + `Qualcomm QRB2210` Debian Linux MPU)

Twinkle is a non-invasive wearable + ambient digital twin for early pediatric bronchospasm risk detection in children aged **1–8+**. It fuses chest-band breathing mechanics (`flex_norm` prototype chest-effort indicator), pulse heart rate, and toddler play motion gating with live outdoor air quality & weather triggers (`pm25`, `o3`, `humidity`, plus `temp_c` cold-air context) from Open-Meteo (with `air_cache.json` offline fallback).

---

## Hardware & Architecture (Strict 3-Sensor Configuration)

> **No BME680 Sensor:** Twinkle uses **zero** indoor VOC or gas resistance sensors. Environmental inputs come exclusively from Open-Meteo outdoor air quality & weather (`pm25`, `o3`, `humidity`, `temp_c`) and `air_cache.json`. 

### 1. MCU Side — `STM32U585` (3.3 V Logic)
Firmware: [`firmware/twinkle_uno_q/twinkle_uno_q.ino`](firmware/twinkle_uno_q/twinkle_uno_q.ino)

| Sensor | Connection on Arduino UNO Q | Output Fields |
| :--- | :--- | :--- |
| **2.2-inch Flex Sensor** | Analog `A0` (3.3 V divider: 10 kΩ / 22 kΩ + 0.1 µF decoupling cap) | `flex_norm` (`0..1` prototype indicator), `resp_rate` (breaths/min) |
| **MAX30102 Pulse Sensor** | I²C `D20` (SDA) / `D21` (SCL) @ 3.3 V (`0x57`) | `hr_bpm` (beats/min) |
| **MPU-6050 6-Axis IMU** | I²C `D20` (SDA) / `D21` (SCL) @ 3.3 V (`0x68`) | `motion_energy` (g), `is_active` (play filter) |

- Emits locked 9-field JSON packets at **~2 Hz (500 ms)** over `Serial` (115200 baud) / `Arduino_RouterBridge`:
  ```json
  {
    "ts_ms": 10500,
    "flex_norm": 0.44,
    "resp_rate": 24.0,
    "hr_bpm": 98.0,
    "motion_energy": 0.09,
    "is_active": false,
    "pm25": 32.0,
    "o3": 28.0,
    "humidity": 65.0
  }
  ```
- Receives `RISK:LOW`, `RISK:MODERATE`, `RISK:HIGH`, and `ENV:<pm25>,<o3>,<humidity>` from Linux to animate the built-in **8×13 LED matrix** and **RGB status LEDs**.

### 2. Linux MPU Side — `Qualcomm QRB2210` (Debian)
- **Air Service** ([`twinkle/air_service.py`](twinkle/air_service.py)): Polls Open-Meteo live (`pm25`, `o3`, `humidity`, `temp_c`) with read-only fallback to [`air_cache.json`](air_cache.json) profiles (`live_or_cached`, `clean`, `high_trigger`), flagging `temp_c < 26 °C` cold-air sensitivity.
- **Literature-Calibrated 1D-CNN ONNX Model** ([`ml/train_and_export_onnx.py`](ml/train_and_export_onnx.py) -> [`models/twinkle_cnn.onnx`](models/twinkle_cnn.onnx)): 7-channel × 30-step (`[1, 7, 30]`, 15 s @ 2 Hz) temporal convolutional network run via `onnxruntime` (with pure-Python ONNX fallback), calibrated across 4 regimes:
  - **Calm Rest** (Fleming et al., Lancet 2011; WHO 2021 clean air): target `~0.08`
  - **Active Play** (MPU-6050 motion gate `motion_energy > 0.35`): target `< 0.20`
  - **Risk Rising** (WHO 2021: `pm25 > 15 µg/m³` or `o3 > 100 µg/m³`): target `~0.42`
  - **Probable Reaction / Danger** (+50% clinical trial rule & Cornwall NHS cutoffs): target `~0.88`
- **4-Tier Clinical Zone Engine** ([`twinkle/digital_twin.py`](twinkle/digital_twin.py)):
  - **Age Group Selector (`1–5 yrs` vs `6+ yrs`):** Cornwall NHS resting HR danger limit `> 140 bpm` (`1–5 yrs`) or `> 125 bpm` (`6+ yrs`), and resting `resp_rate > 40 breaths/min`.
  - **Zones:** `GREEN` (Normal) &rarr; `RISK_RISING` (`pm25 > 15` or `o3 > 100`) &rarr; `YELLOW_ZONE` (`>= +50%` over 60s resting baseline or **Cold Symptoms** / **Night Waking**) &rarr; `RED_ZONE` (Cornwall NHS limits, **Yellow Zone > 24h**, or Salbutamol reliever needed `< 4h` apart).
  - **Parent Quick-Check Controls:** **Log Reliever Puff (Salbutamol)** (20-minute HR-tachycardia grace window + `< 4h` frequent-use warning), **Cold Symptoms**, **Night Waking**, and **Yellow Zone > 24h** toggles, plus Red Zone `< 92% SpO2` / blue lips / trouble speaking clinical checklist.
- **FastAPI + WebSocket Dashboard** ([`twinkle/server.py`](twinkle/server.py) & [`twinkle/static/index.html`](twinkle/static/index.html)).

---

## Clinical Literature & Guidelines Cited
- **Fleming et al. (Lancet, 2011):** Normal centiles for pediatric resting respiratory rate and heart rate across ages 1–8.
- **Cornwall NHS Pediatric Asthma Guidelines:** Age-stratified resting tachycardia (`> 140 bpm` ages 1–5, `> 125 bpm` ages 6+) and tachypnea (`> 40 breaths/min`) danger limits.
- **WHO Global Air Quality Guidelines (2021) & US EPA:** Outdoor `PM2.5 > 15 µg/m³` and `O3 > 100 µg/m³` trigger thresholds.

> *Note: `flex_norm` chest-effort pattern is a prototype wearable indicator; Twinkle is a hackathon early-warning prototype and not a standalone medical diagnostic device.*

---

## Quickstart

### Run on Laptop / Hackathon Demo (Simulator Mode)
```bash
uvicorn twinkle.server:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` to view the live 2 Hz Digital Twin, switch Age Groups (`1–5 yrs` / `6+ yrs`), toggle Open-Meteo / `air_cache.json` profiles (`live_or_cached`, `clean`, `high_trigger`), log Salbutamol reliever puffs or symptom toggles, and switch demo scenarios (`resting_calm`, `toddler_play`, `early_bronchospasm`, `acute_trigger`).

### Run on Arduino UNO Q (`QRB2210` Debian) using Arduino Lab IDE for edge app making
1. Flash `firmware/twinkle_uno_q/twinkle_uno_q.ino` to the `STM32U585`.
2. On the Debian side:
   ```bash
   pip install -r requirements.txt
   python fetch_air_cache.py
   TWINKLE_MODE=serial TWINKLE_SERIAL_PORT=/dev/ttyHS1 uvicorn twinkle.server:app --host 0.0.0.0 --port 8000
   ```

### Re-train & Export ONNX Model
```bash
python ml/train_and_export_onnx.py
```

### Run Verification Tests
```bash
python -m unittest discover -s tests -v
```
