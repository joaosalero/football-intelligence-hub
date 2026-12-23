"""Local Data Lakehouse (Bronze -> Silver -> Gold) powered by Parquet & DuckDB."""

from __future__ import annotations

from .connectors import (
    ALLOWED_DATA_HOSTS,
    FootballDataOrgConnector,
    FootballDataUKConnector,
    SafeDataFetcher,
    StatsBombOpenDataConnector,
    validate_data_source_url,
)
from .normalization import (
    implied_probabilities_from_odds,
    normalize_team_name,
    parse_match_date,
)
from .pipeline import GoldBuildResult, IngestionResult, LakehousePipeline
from .schemas import (
    LEAGUE_REGISTRY,
    BronzeArtifact,
    LeagueCode,
    LeagueMetadata,
    MatchRecord,
    ShotEventRecord,
    deterministic_match_id,
)
from .storage import DEFAULT_LAKEHOUSE_ROOT, LakehouseStorage

__all__ = [
    "ALLOWED_DATA_HOSTS",
    "DEFAULT_LAKEHOUSE_ROOT",
    "LEAGUE_REGISTRY",
    "BronzeArtifact",
    "FootballDataOrgConnector",
    "FootballDataUKConnector",
    "GoldBuildResult",
    "IngestionResult",
    "LakehousePipeline",
    "LakehouseStorage",
    "LeagueCode",
    "LeagueMetadata",
    "MatchRecord",
    "SafeDataFetcher",
    "ShotEventRecord",
    "StatsBombOpenDataConnector",
    "deterministic_match_id",
    "implied_probabilities_from_odds",
    "normalize_team_name",
    "parse_match_date",
    "validate_data_source_url",
]
