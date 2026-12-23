"""Connector for Football-Data.co.uk (Brazil, England, Spain + 1X2 market odds)."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from football_hub.core.data.normalization import (
    implied_probabilities_from_odds,
    normalize_team_name,
    parse_match_date,
    parse_optional_float,
    parse_optional_int,
)
from football_hub.core.data.schemas import (
    LEAGUE_REGISTRY,
    LeagueCode,
    MatchRecord,
    deterministic_match_id,
)

from .http_client import SafeDataFetcher


BASE_URL = "https://www.football-data.co.uk"


def build_football_data_uk_url(league: LeagueCode, season_code: str = "2425") -> str:
    """Build the official Football-Data.co.uk CSV URL for BR, EN, or ES.

    For Europe (ENG/ESP), `season_code` follows Football-Data format like '2425' (2024/25).
    For Brazil (BRA), Football-Data provides a unified multi-season file at `/new/BRA.csv`.
    """
    meta = LEAGUE_REGISTRY[league]
    if meta.football_data_uk_is_extra:
        return f"{BASE_URL}/new/{meta.football_data_uk_code}.csv"
    cleaned_season = "".join(ch for ch in season_code if ch.isdigit())
    if len(cleaned_season) != 4:
        raise ValueError(f"season_code europeu deve ter 4 dígitos (ex: '2425'), recebido: {season_code!r}")
    return f"{BASE_URL}/mmz4281/{cleaned_season}/{meta.football_data_uk_code}.csv"


def _decode_csv_bytes(payload: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("latin-1", errors="replace")


def _extract_1x2_odds(row: dict[str, str]) -> tuple[float | None, float | None, float | None]:
    """Extract best available 1X2 decimal odds (Market Avg -> Pinnacle -> Bet365)."""
    candidate_triples = (
        ("AvgH", "AvgD", "AvgA"),
        ("AvgCH", "AvgCD", "AvgCA"),
        ("PSH", "PSD", "PSA"),
        ("PSCH", "PSCD", "PSCA"),
        ("B365H", "B365D", "B365A"),
        ("B365CH", "B365CD", "B365CA"),
    )
    for col_h, col_d, col_a in candidate_triples:
        oh = parse_optional_float(row.get(col_h))
        od = parse_optional_float(row.get(col_d))
        oa = parse_optional_float(row.get(col_a))
        if oh and od and oa:
            return oh, od, oa
    return None, None, None


def _normalize_season_label(raw_season: str | None, fallback_season_code: str) -> str:
    if raw_season and raw_season.strip():
        return raw_season.strip()
    if len(fallback_season_code) == 4 and fallback_season_code.isdigit():
        return f"20{fallback_season_code[:2]}/20{fallback_season_code[2:]}"
    return fallback_season_code


def parse_football_data_uk_csv(
    payload: bytes,
    *,
    league: LeagueCode,
    season_code: str = "2425",
    season_filter: str | None = None,
    bronze_sha256: str = "",
) -> list[MatchRecord]:
    """Parse raw Football-Data.co.uk CSV bytes into canonical MatchRecord items."""
    text = _decode_csv_bytes(payload)
    reader = csv.DictReader(io.StringIO(text))
    ingested_at = datetime.now(timezone.utc).isoformat()
    records: list[MatchRecord] = []

    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        raw_home = (row.get("HomeTeam") or row.get("Home") or "").strip()
        raw_away = (row.get("AwayTeam") or row.get("Away") or "").strip()
        if not raw_date or not raw_home or not raw_away:
            continue

        try:
            iso_date = parse_match_date(raw_date)
        except ValueError:
            continue

        season = _normalize_season_label(row.get("Season"), season_code)
        if season_filter and season != season_filter:
            continue

        home_team = normalize_team_name(raw_home)
        away_team = normalize_team_name(raw_away)
        home_goals = parse_optional_int(row.get("FTHG") if "FTHG" in row else row.get("HG"))
        away_goals = parse_optional_int(row.get("FTAG") if "FTAG" in row else row.get("AG"))
        home_ht = parse_optional_int(row.get("HTHG"))
        away_ht = parse_optional_int(row.get("HTAG"))

        odds_h, odds_d, odds_a = _extract_1x2_odds(row)
        prob_h, prob_d, prob_a = implied_probabilities_from_odds(odds_h, odds_d, odds_a)
        status = "FINISHED" if (home_goals is not None and away_goals is not None) else "SCHEDULED"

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
                odds_home=odds_h,
                odds_draw=odds_d,
                odds_away=odds_a,
                implied_prob_home=prob_h,
                implied_prob_draw=prob_d,
                implied_prob_away=prob_a,
                source="football_data_uk",
                ingested_at_utc=ingested_at,
                bronze_sha256=bronze_sha256,
            )
        )
    return records


class FootballDataUKConnector:
    """Fetches and parses match + odds CSVs from Football-Data.co.uk."""

    def __init__(self, fetcher: SafeDataFetcher | None = None) -> None:
        self._fetcher = fetcher or SafeDataFetcher()

    def fetch_raw(self, league: LeagueCode, season_code: str = "2425") -> tuple[str, bytes]:
        url = build_football_data_uk_url(league, season_code)
        return url, self._fetcher.fetch_bytes(url)
