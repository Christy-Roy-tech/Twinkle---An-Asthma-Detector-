import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ml.train_and_export_onnx import FEATURE_NAMES, Tiny1DCNN, normalize_sample
from twinkle.air_service import AirQualityService
from twinkle.digital_twin import LOCKED_PACKET_KEYS, DigitalTwinEngine
from twinkle.inference import BronchospasmCNNInference
from twinkle.server import TwinkleRuntime, create_app


class TwinkleVerificationTests(unittest.TestCase):
    def test_existing_air_cache_intact_and_profiles_load(self) -> None:
        cache_path = ROOT / "air_cache.json"
        self.assertTrue(cache_path.exists())
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for key in ("live_or_cached", "clean", "high_trigger"):
            self.assertIn(key, raw["profiles"])

        air = AirQualityService(cache_path=cache_path, enable_live_fetch=False)
        clean = air.set_profile("clean")
        self.assertEqual(clean.pm25, 18.0)
        self.assertEqual(clean.o3, 22.0)
        self.assertEqual(clean.humidity, 58.0)

        high = air.set_profile("high_trigger")
        self.assertEqual(high.pm25, 125.0)
        self.assertEqual(high.o3, 88.0)
        self.assertEqual(high.humidity, 82.0)

    def test_no_bme680_voc_or_gas_resistance_fields(self) -> None:
        forbidden = ("gas_resistance", "indoor_voc", "voc_index")
        scan_dirs = [ROOT / "firmware", ROOT / "ml", ROOT / "models", ROOT / "twinkle"]
        for d in scan_dirs:
            for path in d.rglob("*"):
                if path.suffix in (".py", ".ino", ".json", ".html"):
                    content = path.read_text(encoding="utf-8").lower()
                    for token in forbidden:
                        self.assertNotIn(
                            token,
                            content,
                            f"Forbidden environmental gas token '{token}' found in {path}",
                        )
        meta = json.loads((ROOT / "models" / "model_meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta.get("bme680_present", False))
        self.assertEqual(
            FEATURE_NAMES,
            ["flex_norm", "resp_rate", "hr_bpm", "motion_energy", "pm25", "o3", "humidity"],
        )

    def test_onnx_inference_distinguishes_play_from_bronchospasm(self) -> None:
        inf = BronchospasmCNNInference(
            onnx_path=ROOT / "models" / "twinkle_cnn.onnx",
            meta_path=ROOT / "models" / "model_meta.json",
        )

        def make_window(flex_vals, rr, hr, mot, pm25, o3, hum):
            rows = [normalize_sample([f, rr, hr, mot, pm25, o3, hum]) for f in flex_vals]
            return [[rows[t][c] for t in range(30)] for c in range(7)]

        calm_flex = [0.48 + 0.27 * (1 if i % 4 < 2 else -1) for i in range(30)]
        play_flex = [0.48 + 0.30 * (1 if i % 4 < 2 else -1) for i in range(30)]
        acute_flex = [0.48 + 0.09 * (1 if i % 2 == 0 else -1) for i in range(30)]

        calm_score = inf.predict_window(make_window(calm_flex, 24.0, 96.0, 0.05, 18.0, 22.0, 58.0))
        play_score = inf.predict_window(make_window(play_flex, 35.0, 142.0, 0.50, 32.0, 45.0, 65.0))
        acute_score = inf.predict_window(make_window(acute_flex, 48.0, 156.0, 0.06, 125.0, 88.0, 82.0))

        self.assertLess(calm_score, 0.40)
        self.assertLess(play_score, 0.40)
        self.assertGreater(acute_score, 0.70)

    def test_digital_twin_play_filter_and_high_alert(self) -> None:
        air = AirQualityService(cache_path=ROOT / "air_cache.json", enable_live_fetch=False)
        inf = BronchospasmCNNInference(
            onnx_path=ROOT / "models" / "twinkle_cnn.onnx",
            meta_path=ROOT / "models" / "model_meta.json",
        )
        twin = DigitalTwinEngine(air, inf)

        # Toddler play should suppress vital-sign alerts (not YELLOW_ZONE or RED_ZONE)
        # even when outdoor air triggers RISK_RISING; with clean-below-WHO air it stays LOW.
        air._profiles["clean"]["pm25"] = 12.0
        air.set_profile("clean")
        for i in range(10):
            snap = twin.ingest_packet(
                {
                    "ts_ms": 1000 + i * 500,
                    "flex_norm": 0.30 if i % 2 == 0 else 0.72,
                    "resp_rate": 38.0,
                    "hr_bpm": 148.0,
                    "motion_energy": 0.48,
                    "is_active": True,
                    "pm25": 12.0,
                    "o3": 22.0,
                    "humidity": 58.0,
                }
            )
            self.assertEqual(tuple(snap["packet"].keys()), LOCKED_PACKET_KEYS)
            self.assertTrue(snap["play_filtered"])
            self.assertEqual(snap["risk_state"], "LOW")
            self.assertEqual(snap["zone"], "GREEN")
        self.assertIsNone(snap["active_alert"])

        # Switch to high_trigger + resting acute bronchospasm -> triggers HIGH alert
        air.set_profile("high_trigger")
        for i in range(32):
            snap = twin.ingest_packet(
                {
                    "ts_ms": 10000 + i * 500,
                    "flex_norm": 0.42 if i % 2 == 0 else 0.54,
                    "resp_rate": 49.0,
                    "hr_bpm": 158.0,
                    "motion_energy": 0.05,
                    "is_active": False,
                    "pm25": 125.0,
                    "o3": 88.0,
                    "humidity": 82.0,
                }
            )
        self.assertEqual(snap["risk_state"], "HIGH")
        self.assertEqual(snap["mcu_command"], "RISK:HIGH")
        self.assertIsNotNone(snap["active_alert"])

    def test_fastapi_endpoints_end_to_end(self) -> None:
        rt = TwinkleRuntime(root_dir=ROOT, enable_live_air_fetch=False, mode="sim")
        app = create_app(rt)
        with TestClient(app) as client:
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertIn("flex_a0_10k", r_health.json()["sensors"])

            r_cal = client.post("/api/controls/calibrate")
            self.assertEqual(r_cal.status_code, 200)
            self.assertTrue(r_cal.json()["baseline"]["calibrating"])

            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("Twinkle", r_home.text)

            r_prof = client.post("/api/profile/high_trigger")
            self.assertEqual(r_prof.status_code, 200)
            self.assertEqual(r_prof.json()["profile"]["pm25"], 125.0)

            r_scen = client.post("/api/scenario/toddler_play")
            self.assertEqual(r_scen.status_code, 200)
            self.assertEqual(r_scen.json()["scenario"], "toddler_play")

            r_pkt = client.post(
                "/api/packet",
                json={
                    "ts_ms": 10500,
                    "flex_norm": 0.44,
                    "resp_rate": 24.0,
                    "hr_bpm": 98.0,
                    "motion_energy": 0.09,
                    "is_active": False,
                    "pm25": 32.0,
                    "o3": 28.0,
                    "humidity": 65.0,
                },
            )
            self.assertEqual(r_pkt.status_code, 200)
            self.assertEqual(tuple(r_pkt.json()["packet"].keys()), LOCKED_PACKET_KEYS)


if __name__ == "__main__":
    unittest.main()
