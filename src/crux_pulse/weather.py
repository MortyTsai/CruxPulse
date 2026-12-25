"""Open-Meteo 氣象資料擷取模組（含快取與斷網容錯）。"""

from __future__ import annotations

from datetime import datetime, timezone

import requests

from crux_pulse.storage import WeatherLogRow

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherClient:
    """定時查詢 Open-Meteo 目前天氣，失敗時回退至最近成功快取。"""

    def __init__(self, latitude: float, longitude: float, timeout_sec: float = 8.0) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.timeout_sec = timeout_sec
        self._last_good: dict[str, float | int | None] | None = None

    def fetch_current(self, observed_at: datetime | None = None) -> WeatherLogRow:
        """抓取目前天氣並轉為 WeatherLogRow。"""
        ts_str = (observed_at or datetime.now().astimezone()).isoformat(timespec="seconds")

        params = {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "current": "temperature_2m,precipitation,wind_speed_10m,weather_code",
            "timezone": "Asia/Taipei",
        }

        try:
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=self.timeout_sec)
            resp.raise_for_status()
            payload = resp.json()
            current = payload.get("current", {})

            temp_c = current.get("temperature_2m")
            precip_mm = current.get("precipitation")
            wind_kmh = current.get("wind_speed_10m")
            w_code = current.get("weather_code")

            self._last_good = {
                "temp_c": float(temp_c) if temp_c is not None else None,
                "precipitation_mm": float(precip_mm) if precip_mm is not None else None,
                "wind_speed_kmh": float(wind_kmh) if wind_kmh is not None else None,
                "weather_code": int(w_code) if w_code is not None else None,
            }
            return WeatherLogRow(
                timestamp=ts_str,
                temp_c=self._last_good["temp_c"],  # type: ignore[arg-type]
                precipitation_mm=self._last_good["precipitation_mm"],  # type: ignore[arg-type]
                wind_speed_kmh=self._last_good["wind_speed_kmh"],  # type: ignore[arg-type]
                weather_code=self._last_good["weather_code"],  # type: ignore[arg-type]
            )
        except Exception:
            if self._last_good is not None:
                return WeatherLogRow(
                    timestamp=ts_str,
                    temp_c=self._last_good["temp_c"],  # type: ignore[arg-type]
                    precipitation_mm=self._last_good["precipitation_mm"],  # type: ignore[arg-type]
                    wind_speed_kmh=self._last_good["wind_speed_kmh"],  # type: ignore[arg-type]
                    weather_code=self._last_good["weather_code"],  # type: ignore[arg-type]
                )
            return WeatherLogRow(
                timestamp=ts_str,
                temp_c=None,
                precipitation_mm=None,
                wind_speed_kmh=None,
                weather_code=None,
            )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")