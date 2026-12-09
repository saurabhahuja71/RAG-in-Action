"""Small MCP server used by the Day 3 MCP agent example."""

from mcp.server.fastmcp import FastMCP
import requests


mcp = FastMCP("weather app")


@mcp.tool()
def get_weather(city: str) -> str:
    """Retrieve the current weather forecast for a city."""
    try:
        geocode_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geocode_response.raise_for_status()
        locations = geocode_response.json().get("results") or []
        if not locations:
            return f"City {city} not found."

        location = locations[0]
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "weather_code,wind_speed_10m"
                ),
                "timezone": "auto",
            },
            timeout=10,
        )
        weather_response.raise_for_status()
        current = weather_response.json().get("current", {})
        return "\n".join(
            [
                f"City: {location.get('name', city)}",
                f"Temperature: {current.get('temperature_2m')} °C",
                f"Feels like: {current.get('apparent_temperature')} °C",
                f"Humidity: {current.get('relative_humidity_2m')}%",
                f"Wind speed: {current.get('wind_speed_10m')} km/h",
                f"Weather code: {current.get('weather_code')}",
            ]
        )
    except requests.RequestException as exc:
        return f"Weather service unavailable: {exc}"
    except (KeyError, TypeError, ValueError) as exc:
        return f"Unexpected weather response: {exc}"


if __name__ == "__main__":
    # stdout is reserved for MCP stdio protocol messages; do not print here.
    mcp.run(transport="stdio")
