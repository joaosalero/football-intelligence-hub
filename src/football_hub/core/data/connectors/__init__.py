"""External football data connectors (Football-Data.co.uk, football-data.org, StatsBomb)."""

from __future__ import annotations

from .football_data_org import (
    FootballDataOrgConnector,
    build_football_data_org_url,
    parse_football_data_org_json,
)
from .football_data_uk import (
    FootballDataUKConnector,
    build_football_data_uk_url,
    parse_football_data_uk_csv,
)
from .http_client import ALLOWED_DATA_HOSTS, SafeDataFetcher, validate_data_source_url
from .statsbomb import (
    StatsBombOpenDataConnector,
    build_statsbomb_competitions_url,
    build_statsbomb_events_url,
    build_statsbomb_matches_url,
    parse_statsbomb_shot_events,
)

__all__ = [
    "ALLOWED_DATA_HOSTS",
    "FootballDataOrgConnector",
    "FootballDataUKConnector",
    "SafeDataFetcher",
    "StatsBombOpenDataConnector",
    "build_football_data_org_url",
    "build_football_data_uk_url",
    "build_statsbomb_competitions_url",
    "build_statsbomb_events_url",
    "build_statsbomb_matches_url",
    "parse_football_data_org_json",
    "parse_football_data_uk_csv",
    "parse_statsbomb_shot_events",
    "validate_data_source_url",
]
