"""Connector for StatsBomb Open Data (competitions, matches, and shot/xG events)."""

from __future__ import annotations

import json
from typing import Any

from football_hub.core.data.normalization import normalize_team_name
from football_hub.core.data.schemas import ShotEventRecord

from .http_client import SafeDataFetcher


STATSBOMB_RAW_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


def build_statsbomb_competitions_url() -> str:
    return f"{STATSBOMB_RAW_BASE}/competitions.json"


def build_statsbomb_matches_url(competition_id: int, season_id: int) -> str:
    return f"{STATSBOMB_RAW_BASE}/matches/{int(competition_id)}/{int(season_id)}.json"


def build_statsbomb_events_url(match_id: int) -> str:
    return f"{STATSBOMB_RAW_BASE}/events/{int(match_id)}.json"


def parse_statsbomb_shot_events(
    payload: bytes,
    *,
    match_id: int | str,
    competition_name: str = "StatsBomb Open Data",
    season: str = "unknown",
    bronze_sha256: str = "",
) -> list[ShotEventRecord]:
    """Extract canonical shot/xG events from a StatsBomb Open Data match events JSON."""
    events = json.loads(payload.decode("utf-8"))
    if not isinstance(events, list):
        return []

    shots: list[ShotEventRecord] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = (event.get("type") or {}).get("name")
        if event_type != "Shot":
            continue

        shot_info = event.get("shot") or {}
        location = event.get("location") or [0.0, 0.0]
        end_loc = shot_info.get("end_location") or []
        outcome_name = str((shot_info.get("outcome") or {}).get("name") or "Unknown")

        shots.append(
            ShotEventRecord(
                event_id=str(event.get("id") or ""),
                match_id=str(match_id),
                competition_name=competition_name,
                season=season,
                team=normalize_team_name(str((event.get("team") or {}).get("name") or "")),
                player=str((event.get("player") or {}).get("name") or "Unknown"),
                minute=int(event.get("minute") or 0),
                second=int(event.get("second") or 0),
                period=int(event.get("period") or 1),
                x=float(location[0]) if len(location) >= 2 else 0.0,
                y=float(location[1]) if len(location) >= 2 else 0.0,
                end_x=float(end_loc[0]) if len(end_loc) >= 2 else None,
                end_y=float(end_loc[1]) if len(end_loc) >= 2 else None,
                statsbomb_xg=round(float(shot_info.get("statsbomb_xg") or 0.0), 6),
                outcome=outcome_name,
                is_goal=(outcome_name == "Goal"),
                body_part=str((shot_info.get("body_part") or {}).get("name") or "Unknown"),
                technique=str((shot_info.get("technique") or {}).get("name") or "Unknown"),
                play_pattern=str((event.get("play_pattern") or {}).get("name") or "Regular Play"),
                source="statsbomb_open_data",
                bronze_sha256=bronze_sha256,
            )
        )
    return shots


class StatsBombOpenDataConnector:
    """Fetches free StatsBomb Open Data competitions, matches, and shot/xG events."""

    def __init__(self, fetcher: SafeDataFetcher | None = None) -> None:
        self._fetcher = fetcher or SafeDataFetcher()

    def fetch_competitions(self) -> list[dict[str, Any]]:
        raw = self._fetcher.fetch_bytes(build_statsbomb_competitions_url())
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, list) else []

    def fetch_matches_raw(self, competition_id: int, season_id: int) -> tuple[str, bytes]:
        url = build_statsbomb_matches_url(competition_id, season_id)
        return url, self._fetcher.fetch_bytes(url)

    def fetch_events_raw(self, match_id: int) -> tuple[str, bytes]:
        url = build_statsbomb_events_url(match_id)
        return url, self._fetcher.fetch_bytes(url)
