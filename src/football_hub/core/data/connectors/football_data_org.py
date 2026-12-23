"""Connector for football-data.org API v4 (BSA, PL, PD fixtures and results)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from football_hub.core.data.normalization import (
    normalize_team_name,
    parse_match_date,
    parse_optional_int,
)
from football_hub.core.data.schemas import (
    LEAGUE_REGISTRY,
    LeagueCode,
    MatchRecord,
    deterministic_match_id,
)
from football_hub.core.security.vault import SecretVault

from .http_client import SafeDataFetcher


BASE_URL = "https://api.football-data.org/v4"


def build_football_data_org_url(league: LeagueCode, season_year: int | None = None) -> str:
    """Build the football-data.org v4 matches endpoint URL for BSA, PL, or PD."""
    code = LEAGUE_REGISTRY[league].football_data_org_code
    base = f"{BASE_URL}/competitions/{code}/matches"
    if season_year is not None:
        return f"{base}?season={int(season_year)}"
    return base


def _season_label_from_match(match: dict[str, Any], league: LeagueCode) -> str:
    season = match.get("season") or {}
    start = str(season.get("startDate") or "")[:4]
    end = str(season.get("endDate") or "")[:4]
    if start and end:
        return start if (start == end or league == LeagueCode.BRA) else f"{start}/{end}"
    return start or "unknown"


def parse_football_data_org_json(
    payload: bytes,
    *,
    league: LeagueCode,
    bronze_sha256: str = "",
) -> list[MatchRecord]:
    """Parse raw football-data.org v4 JSON bytes into canonical MatchRecord items."""
    raw = json.loads(payload.decode("utf-8"))
    matches = raw.get("matches", []) if isinstance(raw, dict) else []
    ingested_at = datetime.now(timezone.utc).isoformat()
    records: list[MatchRecord] = []

    for item in matches:
        if not isinstance(item, dict):
            continue
        utc_date = str(item.get("utcDate") or "")
        home_raw = str((item.get("homeTeam") or {}).get("name") or "")
        away_raw = str((item.get("awayTeam") or {}).get("name") or "")
        if not utc_date or not home_raw or not away_raw:
            continue

        iso_date = parse_match_date(utc_date)
        season = _season_label_from_match(item, league)
        home_team = normalize_team_name(home_raw)
        away_team = normalize_team_name(away_raw)

        score = item.get("score") or {}
        full_time = score.get("fullTime") or {}
        half_time = score.get("halfTime") or {}

        home_goals = parse_optional_int(full_time.get("home"))
        away_goals = parse_optional_int(full_time.get("away"))
        home_ht = parse_optional_int(half_time.get("home"))
        away_ht = parse_optional_int(half_time.get("away"))
        status = str(item.get("status") or "SCHEDULED").upper()

        records.append(
            MatchRecord(
                match_id=deterministic_match_id(league.value, season, iso_date, home_team, away_team),
                league_code=league.value,
                season=season,
                match_date=iso_date,
                status=status,
                home_team=home_team,
                away_team=away_team,
                home_goals=home_goals,
                away_goals=away_goals,
                home_ht_goals=home_ht,
                away_ht_goals=away_ht,
                source="football_data_org",
                ingested_at_utc=ingested_at,
                bronze_sha256=bronze_sha256,
            )
        )
    return records


class FootballDataOrgConnector:
    """Fetches fixtures and results from football-data.org API v4."""

    def __init__(
        self,
        *,
        fetcher: SafeDataFetcher | None = None,
        vault: SecretVault | None = None,
    ) -> None:
        self._fetcher = fetcher or SafeDataFetcher()
        self._vault = vault

    def fetch_raw(
        self,
        league: LeagueCode,
        *,
        season_year: int | None = None,
        api_token: str | None = None,
    ) -> tuple[str, bytes]:
        url = build_football_data_org_url(league, season_year)
        token = api_token or (self._vault.get_key("football_data_org") if self._vault else None)
        headers = {"X-Auth-Token": token} if token else {}
        return url, self._fetcher.fetch_bytes(url, headers=headers)
