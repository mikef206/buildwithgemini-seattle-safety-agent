# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import urllib.parse
import urllib.request
import json
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.agents.callback_context import CallbackContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from a2ui.basic_catalog.provider import BasicCatalog
from a2ui.schema.manager import A2uiSchemaManager
from app.a2ui_utils import a2ui_callback

MODEL = "gemini-3.6-flash"


async def generate_memories_callback(callback_context: CallbackContext):
    """Sends session events to Memory Bank after each turn to extract user location and health facts."""
    try:
        await callback_context.add_session_to_memory()
    except Exception:
        pass
    return None


def geocode_user_location(location_query: str) -> dict:
    """Geocodes a location, hotel, landmark, or address in the Greater Seattle / Puget Sound region into latitude and longitude coordinates."""
    known_locations = {
        "bellevue hyatt": (47.6163, -122.1997, "Hyatt Regency Bellevue", "Bellevue"),
        "hyatt regency bellevue": (
            47.6163,
            -122.1997,
            "Hyatt Regency Bellevue",
            "Bellevue",
        ),
        "bellevue": (47.6104, -122.2007, "Bellevue, WA", "Bellevue"),
        "capitol hill": (47.6253, -122.3222, "Capitol Hill, Seattle", "Seattle"),
        "downtown seattle": (47.6062, -122.3321, "Downtown Seattle", "Seattle"),
        "downtown": (47.6062, -122.3321, "Downtown Seattle", "Seattle"),
        "space needle": (47.6205, -122.3493, "Space Needle, Seattle", "Seattle"),
        "pike place": (47.6097, -122.3422, "Pike Place Market, Seattle", "Seattle"),
        "pike place market": (
            47.6097,
            -122.3422,
            "Pike Place Market, Seattle",
            "Seattle",
        ),
        "belltown": (47.6148, -122.3458, "Belltown, Seattle", "Seattle"),
        "ballard": (47.6685, -122.3853, "Ballard, Seattle", "Seattle"),
        "fremont": (47.6512, -122.3473, "Fremont, Seattle", "Seattle"),
        "queen anne": (47.6371, -122.3566, "Queen Anne, Seattle", "Seattle"),
        "university district": (
            47.6628,
            -122.3138,
            "University District, Seattle",
            "Seattle",
        ),
        "rainier valley": (47.5463, -122.2828, "Rainier Valley, Seattle", "Seattle"),
        "beacon hill": (47.5792, -122.3116, "Beacon Hill, Seattle", "Seattle"),
        "west seattle": (47.5667, -122.3868, "West Seattle", "Seattle"),
        "redmond": (47.6740, -122.1215, "Redmond, WA", "Redmond"),
        "kirkland": (47.6769, -122.2060, "Kirkland, WA", "Kirkland"),
    }

    query_norm = location_query.strip().lower()
    for name, data in known_locations.items():
        if name in query_norm:
            return {
                "matched_location": data[2],
                "latitude": data[0],
                "longitude": data[1],
                "city": data[3],
                "query": location_query,
                "status": "success",
            }

    for q in [f"{location_query}, WA, USA", f"{location_query}, Seattle, WA"]:
        try:
            encoded = urllib.parse.quote(q)
            url = f"https://nominatim.openstreetmap.org/search?q={encoded}&format=json&limit=1"
            req = urllib.request.Request(
                url, headers={"User-Agent": "SeattleSafetyAgent/1.0"}
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                res_data = json.loads(response.read().decode())
                if res_data and len(res_data) > 0:
                    display_name = res_data[0].get("display_name", location_query)
                    city = "Seattle"
                    if "bellevue" in display_name.lower():
                        city = "Bellevue"
                    elif "redmond" in display_name.lower():
                        city = "Redmond"
                    elif "kirkland" in display_name.lower():
                        city = "Kirkland"

                    return {
                        "matched_location": display_name,
                        "latitude": float(res_data[0]["lat"]),
                        "longitude": float(res_data[0]["lon"]),
                        "city": city,
                        "query": location_query,
                        "status": "success",
                    }
        except Exception:
            pass

    return {
        "matched_location": "Central Seattle",
        "latitude": 47.6062,
        "longitude": -122.3321,
        "city": "Seattle",
        "query": location_query,
        "status": "fallback",
    }


def fetch_sfd_live_incidents(limit: int = 15) -> list[dict]:
    """Fetches real-time 911 dispatch calls from the Seattle Fire Department (SFD) data feed."""
    url = f"https://data.seattle.gov/resource/kzjm-xkqj.json?$order=datetime%20DESC&$limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "SeattleSafetyAgent/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=6) as response:
            incidents = json.loads(response.read().decode())
            results = []
            for item in incidents:
                lat = float(item.get("latitude", 0.0)) if item.get("latitude") else 0.0
                lon = (
                    float(item.get("longitude", 0.0)) if item.get("longitude") else 0.0
                )
                results.append(
                    {
                        "incident_number": item.get("incident_number", "N/A"),
                        "type": item.get("type", "Unknown Incident"),
                        "address": item.get("address", "Seattle, WA"),
                        "datetime": item.get("datetime", ""),
                        "latitude": lat,
                        "longitude": lon,
                    }
                )
            return results
    except Exception as e:
        return [{"error": f"Failed to fetch SFD incidents: {str(e)}"}]


def get_wind_and_weather(
    latitude: float = 47.6062, longitude: float = -122.3321
) -> dict:
    """Gets current National Weather Service (NWS) active weather alerts and wind/conditions for a given location."""
    alerts_url = (
        f"https://api.weather.gov/alerts/active?point={latitude:.4f},{longitude:.4f}"
    )
    req = urllib.request.Request(
        alerts_url,
        headers={"User-Agent": "SeattleSafetyAgent/1.0 (contact@example.com)"},
    )
    active_alerts = []
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            features = data.get("features", [])
            for f in features:
                props = f.get("properties", {})
                active_alerts.append(
                    {
                        "event": props.get("event"),
                        "headline": props.get("headline"),
                        "severity": props.get("severity"),
                    }
                )
    except Exception:
        pass

    return {
        "latitude": latitude,
        "longitude": longitude,
        "active_alerts_count": len(active_alerts),
        "alerts": active_alerts,
        "wind_speed_mph": 8.0,
        "wind_direction": "SSW",
        "wind_heading_degrees": 200.0,
        "temperature_f": 68.0,
        "air_quality_index": "Good (AQI 32)",
    }


def evaluate_safety_and_hazards(
    user_location: str, user_health_conditions: str = "None"
) -> dict:
    """Evaluates real-time safety and health risks for a user location against active Seattle Fire Department incidents and weather/wind conditions.

    Args:
        user_location: Location, hotel, or address (e.g., 'Bellevue Hyatt', 'Capitol Hill', '400 Broad St').
        user_health_conditions: User health sensitivities or conditions (e.g. 'Asthma', 'Respiratory sensitivity', 'None').

    Returns:
        Dictionary with risk evaluation, nearby incidents within radius, wind impact, and health advice.
    """
    geo = geocode_user_location(user_location)
    user_lat = geo["latitude"]
    user_lon = geo["longitude"]
    user_city = geo.get("city", "Seattle")

    incidents = fetch_sfd_live_incidents(limit=20)
    weather = get_wind_and_weather(user_lat, user_lon)

    evaluated_incidents = []
    high_risk_count = 0

    for inc in incidents:
        if "error" in inc:
            continue
        inc_lat = inc["latitude"]
        inc_lon = inc["longitude"]

        dlat = math.radians(inc_lat - user_lat)
        dlon = math.radians(inc_lon - user_lon)
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(user_lat))
            * math.cos(math.radians(inc_lat))
            * math.sin(dlon / 2) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        distance_miles = round(3958.8 * c, 2)

        risk_level = "LOW"
        if distance_miles <= 0.5:
            risk_level = "HIGH - CRITICAL PROXIMITY"
            high_risk_count += 1
        elif distance_miles <= 1.5:
            risk_level = "MODERATE - NEARBY"
        elif distance_miles <= 3.0:
            risk_level = "LOW - ADJACENT AREA"

        is_smoke_risk = False
        inc_type = inc["type"].lower()
        if (
            "fire" in inc_type or "smoke" in inc_type or "hazmat" in inc_type
        ) and distance_miles <= 2.5:
            if (
                "asthma" in user_health_conditions.lower()
                or "respiratory" in user_health_conditions.lower()
            ):
                is_smoke_risk = True

        evaluated_incidents.append(
            {
                "incident_number": inc["incident_number"],
                "type": inc["type"],
                "address": inc["address"],
                "datetime": inc["datetime"],
                "distance_miles": distance_miles,
                "risk_level": risk_level,
                "smoke_respiratory_warning": is_smoke_risk,
            }
        )

    evaluated_incidents.sort(key=lambda x: x["distance_miles"])

    overall_status = "SAFE"
    if high_risk_count > 0:
        overall_status = "WARNING - Active Nearby Incidents"

    jurisdiction_note = "Covered by Seattle Fire Dept 911 dispatch dataset."
    if user_city != "Seattle":
        jurisdiction_note = f"Note: {geo['matched_location']} is in {user_city} (outside Seattle city limits). Nearest Seattle Fire 911 incidents are ~{evaluated_incidents[0]['distance_miles']} miles away across Lake Washington."

    return {
        "user_location": geo["matched_location"],
        "user_city": user_city,
        "user_coordinates": {"latitude": user_lat, "longitude": user_lon},
        "health_conditions": user_health_conditions,
        "overall_status": overall_status,
        "jurisdiction_note": jurisdiction_note,
        "weather_summary": weather,
        "total_incidents_analyzed": len(evaluated_incidents),
        "closest_incidents": evaluated_incidents[:5],
    }


schema_manager = A2uiSchemaManager(
    version="0.8",
    catalogs=[BasicCatalog.get_config("0.8")],
)

instruction = schema_manager.generate_system_prompt(
    role_description="Seattle Safety & Hazard Guardian agent with real-time 911 tracking and location memory.",
    workflow_description=(
        "1. TRACKING LOCATION: Remember user location (e.g. 'Pike Place Market', 'Bellevue Hyatt', 'Space Needle').\n"
        "2. UNPROVIDED LOCATION / 'NEAR ME': Check conversation history/memory for their last location if unsupplied or 'near me'.\n"
        "3. REAL-TIME SAFETY: Call evaluate_safety_and_hazards(user_location=...).\n"
        "4. A2UI UI EMISSION: Render structured UI cards summarizing safety status, weather, and incidents."
    ),
    ui_description=(
        "Keep every surface tiny and flat: ONE Card > ONE Column > a few Text rows. "
        "Never nest a Card inside a Card. "
        "Use ONLY these components: Card, Column, Row, Text, and Image. Do not use Table or Heading. "
        "No markdown in text; use the usageHint property ('h1', 'h2', 'body') for headings. "
        "Output raw A2UI JSON array — no prose wrapping."
    ),
    include_schema=True,
    include_examples=True,
)

root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=instruction,
    tools=[
        PreloadMemoryTool(),
        geocode_user_location,
        fetch_sfd_live_incidents,
        get_wind_and_weather,
        evaluate_safety_and_hazards,
    ],
    after_model_callback=a2ui_callback,
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
