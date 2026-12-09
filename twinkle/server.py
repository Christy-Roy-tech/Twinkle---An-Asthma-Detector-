"""
Twinkle FastAPI Server & WebSocket Telemetry Hub (Qualcomm QRB2210 Linux MPU).

Serves the Parent & Clinical Digital Twin Dashboard, fuses 2 Hz STM32U585
sensor packets (or built-in demo simulator packets) with Open-Meteo /
`air_cache.json`, runs 1D-CNN ONNX inference + 4-tier clinical zone rules,
and pushes risk commands back to the MCU.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .air_service import VALID_PROFILES, AirQualityService
from .digital_twin import AGE_GROUPS, DigitalTwinEngine
from .inference import BronchospasmCNNInference
from .serial_bridge import McuSerialBridge, detect_serial_port
from .simulator import VALID_SCENARIOS, PacketSimulator

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"


class LockedSensorPacket(BaseModel):
    ts_ms: int
    flex_norm: float
    resp_rate: float
    hr_bpm: float
    motion_energy: float
    is_active: bool
    pm25: float
    o3: float
    humidity: float


class ParentTogglesPayload(BaseModel):
    cold_symptoms: Optional[bool] = None
    night_waking: Optional[bool] = None
    yellow_gt_24h: Optional[bool] = None


class TwinkleRuntime:
    def __init__(
        self,
        root_dir: Path = ROOT_DIR,
        enable_live_air_fetch: Optional[bool] = None,
        mode: Optional[str] = None,
        serial_port: Optional[str] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        live_air = (
            enable_live_air_fetch
            if enable_live_air_fetch is not None
            else os.environ.get("TWINKLE_LIVE_AIR", "1") == "1"
        )
        self.air_service = AirQualityService(
            cache_path=self.root_dir / "air_cache.json",
            default_profile=os.environ.get("TWINKLE_AIR_PROFILE", "live_or_cached"),
            enable_live_fetch=live_air,
        )
        self.inference = BronchospasmCNNInference(
            onnx_path=self.root_dir / "models" / "twinkle_cnn.onnx",
            meta_path=self.root_dir / "models" / "model_meta.json",
        )
        self.twin = DigitalTwinEngine(self.air_service, self.inference)
        self.simulator = PacketSimulator(
            initial_scenario=os.environ.get("TWINKLE_SCENARIO", "resting_calm")
        )

        self.mode = mode or os.environ.get("TWINKLE_MODE", "auto")
        self.serial_port = serial_port or os.environ.get("TWINKLE_SERIAL_PORT")
        self.serial_bridge: Optional[McuSerialBridge] = None
        self.ws_clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._bg_task: Optional[asyncio.Task] = None
        self._air_task: Optional[asyncio.Task] = None

    def start_background(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        use_serial = False
        if self.mode in ("serial", "auto"):
            port = detect_serial_port(self.serial_port)
            if port:
                bridge = McuSerialBridge(port=port, on_packet=self._on_serial_packet)
                if bridge.start():
                    self.serial_bridge = bridge
                    self.twin.set_source_mode(f"serial:{port}")
                    self.twin.set_mcu_command_callback(bridge.send_feedback)
                    use_serial = True

        if not use_serial:
            self.twin.set_source_mode("simulator")
            self._bg_task = loop.create_task(self._sim_loop())

        self._air_task = loop.create_task(self._air_refresh_loop())

    async def stop_background(self) -> None:
        for task in (self._bg_task, self._air_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        if self.serial_bridge is not None:
            self.serial_bridge.stop()

    def _on_serial_packet(self, pkt: Dict[str, Any]) -> None:
        snap = self.twin.ingest_packet(pkt)
        snap["scenario"] = "hardware_live"
        if self._loop and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.broadcast(snap), self._loop)

    async def _sim_loop(self) -> None:
        while True:
            air = self.air_service.get_current()
            pkt = self.simulator.next_packet(pm25=air.pm25, o3=air.o3, humidity=air.humidity)
            snap = self.twin.ingest_packet(pkt)
            snap["scenario"] = self.simulator.scenario
            await self.broadcast(snap)
            await asyncio.sleep(0.5)

    async def _air_refresh_loop(self) -> None:
        while True:
            await asyncio.to_thread(self.air_service.refresh_live_if_due, False)
            await asyncio.sleep(60.0)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        dead: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def current_state(self) -> Dict[str, Any]:
        snap = self.twin.get_snapshot()
        snap["scenario"] = (
            "hardware_live" if self.serial_bridge and self.serial_bridge.connected else self.simulator.scenario
        )
        snap["available_profiles"] = list(VALID_PROFILES)
        snap["available_scenarios"] = list(VALID_SCENARIOS)
        return snap


def create_app(runtime: Optional[TwinkleRuntime] = None) -> FastAPI:
    rt = runtime or TwinkleRuntime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = rt
        rt.start_background(asyncio.get_running_loop())
        try:
            yield
        finally:
            await rt.stop_background()

    app = FastAPI(title="Twinkle Digital Twin", version="1.1.0", lifespan=lifespan)
    app.state.runtime = rt

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "project": "Twinkle",
            "hardware": "Arduino UNO Q (STM32U585 + QRB2210)",
            "bme680_present": False,
            "sensors": ["flex_a0", "max30102_i2c", "mpu6050_i2c"],
            "inference_backend": rt.inference.backend_name,
            "air_profile": rt.air_service.active_profile,
            "source_mode": rt.twin.get_snapshot().get("source_mode"),
            "serial_connected": bool(rt.serial_bridge and rt.serial_bridge.connected),
        }

    @app.get("/api/state")
    async def get_state() -> Dict[str, Any]:
        return rt.current_state()

    @app.post("/api/profile/{profile_name}")
    async def set_profile(profile_name: str) -> Dict[str, Any]:
        if profile_name not in VALID_PROFILES:
            raise HTTPException(status_code=400, detail=f"Invalid profile: {profile_name}")
        reading = rt.air_service.set_profile(profile_name)
        snap = rt.twin.re_evaluate_latest()
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return {"profile": reading.to_dict(), "state": snap}

    @app.post("/api/scenario/{scenario_name}")
    async def set_scenario(scenario_name: str) -> Dict[str, Any]:
        if scenario_name not in VALID_SCENARIOS:
            raise HTTPException(status_code=400, detail=f"Invalid scenario: {scenario_name}")
        rt.simulator.set_scenario(scenario_name)
        return {"scenario": scenario_name}

    @app.post("/api/settings/age_group/{age_group}")
    async def set_age_group(age_group: str) -> Dict[str, Any]:
        if age_group not in AGE_GROUPS:
            raise HTTPException(status_code=400, detail=f"Invalid age group: {age_group}")
        snap = rt.twin.set_age_group(age_group)
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return snap

    @app.post("/api/controls/toggles")
    async def set_toggles(payload: ParentTogglesPayload) -> Dict[str, Any]:
        snap = rt.twin.set_toggles(
            cold_symptoms=payload.cold_symptoms,
            night_waking=payload.night_waking,
            yellow_gt_24h=payload.yellow_gt_24h,
        )
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return snap

    @app.post("/api/controls/reliever")
    async def log_reliever() -> Dict[str, Any]:
        snap = rt.twin.log_reliever_puff()
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return snap

    @app.post("/api/controls/reliever/clear")
    async def clear_reliever() -> Dict[str, Any]:
        snap = rt.twin.clear_reliever_puffs()
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return snap

    @app.post("/api/packet")
    async def ingest_packet(packet: LockedSensorPacket) -> JSONResponse:
        snap = rt.twin.ingest_packet(packet.model_dump())
        snap["scenario"] = rt.simulator.scenario
        await rt.broadcast(snap)
        return JSONResponse(snap)

    @app.post("/api/alerts/ack")
    async def acknowledge_alerts() -> Dict[str, Any]:
        acked = rt.twin.acknowledge_alerts()
        snap = rt.current_state()
        await rt.broadcast(snap)
        return {"acknowledged_count": acked}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        rt.ws_clients.add(websocket)
        try:
            await websocket.send_json(rt.current_state())
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            rt.ws_clients.discard(websocket)
        except Exception:
            rt.ws_clients.discard(websocket)

    return app


app = create_app()
