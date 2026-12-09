import json
import urllib.request
from datetime import datetime, timezone

LAT = 8.5241
LON = 76.9366

aq_url = (
    f"https://air-quality-api.open-meteo.com/v1/air-quality"
    f"?latitude={LAT}&longitude={LON}&current=pm2_5,ozone"
)
wx_url = (
    f"https://api.open-meteo.com/v1/forecast"
    f"?latitude={LAT}&longitude={LON}&current=relative_humidity_2m,temperature_2m"
)

def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))

try:
    aq = fetch_json(aq_url).get("current", {})
    wx = fetch_json(wx_url).get("current", {})
    live_profile = {
        "pm25": float(aq.get("pm2_5", 32.0)),
        "o3": float(aq.get("ozone", 28.0)),
        "humidity": float(wx.get("relative_humidity_2m", 68.0)),
        "temp_c": float(wx.get("temperature_2m", 29.0)),
        "source": "open-meteo-live",
    }
except Exception as exc:
    live_profile = {
        "pm25": 34.0,
        "o3": 30.0,
        "humidity": 70.0,
        "temp_c": 29.5,
        "source": f"offline-fallback ({exc})",
    }

payload = {
    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    "location": {"name": "Thiruvananthapuram", "lat": LAT, "lon": LON},
    "profiles": {
        "live_or_cached": live_profile,
        "clean": {
            "pm25": 18.0,
            "o3": 22.0,
            "humidity": 58.0,
            "temp_c": 27.5,
            "source": "preset-clean",
        },
        "high_trigger": {
            "pm25": 125.0,
            "o3": 88.0,
            "humidity": 82.0,
            "temp_c": 31.0,
            "source": "preset-high-trigger",
        },
    },
}

with open("air_cache.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print("Saved air_cache.json:")
print(json.dumps(payload, indent=2))