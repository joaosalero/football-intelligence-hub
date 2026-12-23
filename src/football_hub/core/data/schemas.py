"""Canonical data contracts and league registry for the Local Data Lakehouse."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LeagueCode(str, Enum):
    """Supported free, up-to-date football competitions (Brazil, England, Spain)."""

    BRA = "BRA"  # Brasileirão Série A
    ENG = "ENG"  # Premier League
    ESP = "ESP"  # La Liga


@dataclass(frozen=True)
class LeagueMetadata:
    """Mapping between canonical league codes and external provider identifiers."""

    code: LeagueCode
    name: str
    country: str
    football_data_uk_code: str
    football_data_uk_is_extra: bool
    football_data_org_code: str


LEAGUE_REGISTRY: dict[LeagueCode, LeagueMetadata] = {
    LeagueCode.BRA: LeagueMetadata(
        code=LeagueCode.BRA,
        name="Brasileirão Série A",
        country="Brazil",
        football_data_uk_code="BRA",
        football_data_uk_is_extra=True,
        football_data_org_code="BSA",
    ),
    LeagueCode.ENG: LeagueMetadata(
        code=LeagueCode.ENG,
        name="Premier League",
        country="England",
        football_data_uk_code="E0",
        football_data_uk_is_extra=False,
        football_data_org_code="PL",
    ),
    LeagueCode.ESP: LeagueMetadata(
        code=LeagueCode.ESP,
        name="La Liga",
        country="Spain",
        football_data_uk_code="SP1",
        football_data_uk_is_extra=False,
        football_data_org_code="PD",
    ),
}


def deterministic_match_id(
    league_code: str,
    season: str,
    match_date: str,
    home_team: str,
    away_team: str,
) -> str:
    """Build a deterministic 24-hex match identifier stable across sources."""
    raw = "|".join(
        [
            league_code.strip().upper(),
            season.strip(),
            match_date.strip(),
            home_team.strip().lower(),
            away_team.strip().lower(),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class BronzeArtifact:
    """Lineage metadata for an immutable raw file stored in the Bronze layer."""

    source: str
    league_code: str
    season: str
    file_path: str
    sha256: str
    size_bytes: int
    source_url: str
    ingested_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "league_code": self.league_code,
            "season": self.season,
            "file_path": self.file_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "source_url": self.source_url,
            "ingested_at_utc": self.ingested_at_utc,
        }


@dataclass(frozen=True)
class MatchRecord:
    """Canonical Silver-layer match record with optional 1X2 market odds and lineage."""

    match_id: str
    league_code: str
    season: str
    match_date: str
    status: str
    home_team: str
    away_team: str
    home_goals: int | None
    away_goals: int | None
    home_ht_goals: int | None = None
    away_ht_goals: int | None = None
    odds_home: float | None = None
    odds_draw: float | None = None
    odds_away: float | None = None
    implied_prob_home: float | None = None
    implied_prob_draw: float | None = None
    implied_prob_away: float | None = None
    source: str = ""
    ingested_at_utc: str = ""
    bronze_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "league_code": self.league_code,
            "season": self.season,
            "match_date": self.match_date,
            "status": self.status,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_goals": self.home_goals,
            "away_goals": self.away_goals,
            "home_ht_goals": self.home_ht_goals,
            "away_ht_goals": self.away_ht_goals,
            "odds_home": self.odds_home,
            "odds_draw": self.odds_draw,
            "odds_away": self.odds_away,
            "implied_prob_home": self.implied_prob_home,
            "implied_prob_draw": self.implied_prob_draw,
            "implied_prob_away": self.implied_prob_away,
            "source": self.source,
            "ingested_at_utc": self.ingested_at_utc,
            "bronze_sha256": self.bronze_sha256,
        }


@dataclass(frozen=True)
class ShotEventRecord:
    """Canonical Silver-layer shot/xG event extracted from StatsBomb Open Data."""

    event_id: str
    match_id: str
    competition_name: str
    season: str
    team: str
    player: str
    minute: int
    second: int
    period: int
    x: float
    y: float
    end_x: float | None
    end_y: float | None
    statsbomb_xg: float
    outcome: str
    is_goal: bool
    body_part: str
    technique: str
    play_pattern: str
    source: str = "statsbomb_open_data"
    bronze_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "match_id": self.match_id,
            "competition_name": self.competition_name,
            "season": self.season,
            "team": self.team,
            "player": self.player,
            "minute": self.minute,
            "second": self.second,
            "period": self.period,
            "x": self.x,
            "y": self.y,
            "end_x": self.end_x,
            "end_y": self.end_y,
            "statsbomb_xg": self.statsbomb_xg,
            "outcome": self.outcome,
            "is_goal": self.is_goal,
            "body_part": self.body_part,
            "technique": self.technique,
            "play_pattern": self.play_pattern,
            "source": self.source,
            "bronze_sha256": self.bronze_sha256,
        }
