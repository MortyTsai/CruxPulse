"""測試 WeatherClient 正常回傳、快取回退與斷網容錯。"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

from crux_pulse.weather import WeatherClient


def test_weather_success_and_fallback_cache():
    client = WeatherClient(latitude=22.5071, longitude=120.9616)
    ts = datetime(2026, 12, 7, 10, 0, 0)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "current": {
            "temperature_2m": 24.8,
            "precipitation": 0.2,
            "wind_speed_10m": 18.5,
            "weather_code": 51,
        }
    }

    with patch("crux_pulse.weather.requests.get", return_value=mock_resp):
        row1 = client.fetch_current(ts)

    assert row1.temp_c == 24.8
    assert row1.precipitation_mm == 0.2
    assert row1.wind_speed_kmh == 18.5
    assert row1.weather_code == 51

    # 模擬第二次請求發生網路例外，應回退至最近成功快取
    with patch("crux_pulse.weather.requests.get", side_effect=ConnectionError("offline")):
        row2 = client.fetch_current(ts)

    assert row2.temp_c == 24.8
    assert row2.precipitation_mm == 0.2


def test_weather_cold_start_failure_returns_nones():
    client = WeatherClient(latitude=22.5071, longitude=120.9616)
    with patch("crux_pulse.weather.requests.get", side_effect=TimeoutError("timeout")):
        row = client.fetch_current(datetime(2026, 12, 7, 8, 0, 0))

    assert row.temp_c is None
    assert row.precipitation_mm is None
    assert row.wind_speed_kmh is None
    assert row.weather_code is None