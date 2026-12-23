"""Local Data Lakehouse ETL pipeline (Bronze -> Silver -> Gold) powered by Parquet & DuckDB."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from football_hub.core.security.validators import ensure_private_dir, set_private_file_permissions
from football_hub.core.security.vault import SecretVault

from .connectors import (
    FootballDataOrgConnector,
    FootballDataUKConnector,
    SafeDataFetcher,
    StatsBombOpenDataConnector,
    parse_football_data_org_json,
    parse_football_data_uk_csv,
    parse_statsbomb_shot_events,
)
from .schemas import BronzeArtifact, LeagueCode
from .storage import LakehouseStorage, _sql_quote_path


@dataclass(frozen=True)
class IngestionResult:
    """Deterministic summary returned after an ingestion step."""

    source: str
    league_code: str
    season: str
    bronze: BronzeArtifact
    records_parsed: int
    silver_total_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "league_code": self.league_code,
            "season": self.season,
            "bronze": self.bronze.to_dict(),
            "records_parsed": self.records_parsed,
            "silver_total_rows": self.silver_total_rows,
        }


@dataclass(frozen=True)
class GoldBuildResult:
    """Summary of materialized Gold Parquet tables."""

    standings_rows: int
    team_metrics_rows: int
    standings_path: str
    team_metrics_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "standings_rows": self.standings_rows,
            "team_metrics_rows": self.team_metrics_rows,
            "standings_path": self.standings_path,
            "team_metrics_path": self.team_metrics_path,
        }


class LakehousePipeline:
    """Orchestrates local Bronze -> Silver -> Gold football data pipelines."""

    def __init__(
        self,
        *,
        data_root: str | Path | None = None,
        fetcher: SafeDataFetcher | None = None,
        vault: SecretVault | None = None,
    ) -> None:
        self.storage = LakehouseStorage(root=data_root)
        self._fetcher = fetcher or SafeDataFetcher()
        self._uk = FootballDataUKConnector(fetcher=self._fetcher)
        self._org = FootballDataOrgConnector(fetcher=self._fetcher, vault=vault)
        self._statsbomb = StatsBombOpenDataConnector(fetcher=self._fetcher)

    def ingest_football_data_uk(
        self,
        league: LeagueCode,
        *,
        season_code: str = "2425",
        season_filter: str | None = None,
    ) -> IngestionResult:
        """Ingest Football-Data.co.uk CSV (BR/EN/ES + 1X2 odds) into Bronze & Silver."""
        url, raw_bytes = self._uk.fetch_raw(league, season_code=season_code)
        filename = f"{league.value.lower()}_{season_code}.csv"
        bronze = self.storage.save_bronze(
            source="football_data_uk",
            league_code=league.value,
            season=season_filter or season_code,
            filename=filename,
            payload=raw_bytes,
            source_url=url,
        )
        records = parse_football_data_uk_csv(
            raw_bytes,
            league=league,
            season_code=season_code,
            season_filter=season_filter,
            bronze_sha256=bronze.sha256,
        )
        total_silver = self.storage.upsert_silver_matches(league.value, records)
        return IngestionResult(
            source="football_data_uk",
            league_code=league.value,
            season=season_filter or season_code,
            bronze=bronze,
            records_parsed=len(records),
            silver_total_rows=total_silver,
        )

    def ingest_football_data_org(
        self,
        league: LeagueCode,
        *,
        season_year: int | None = None,
        api_token: str | None = None,
    ) -> IngestionResult:
        """Ingest football-data.org API v4 matches (BSA/PL/PD) into Bronze & Silver."""
        url, raw_bytes = self._org.fetch_raw(
            league,
            season_year=season_year,
            api_token=api_token,
        )
        season_label = str(season_year) if season_year is not None else "current"
        filename = f"{league.value.lower()}_{season_label}.json"
        bronze = self.storage.save_bronze(
            source="football_data_org",
            league_code=league.value,
            season=season_label,
            filename=filename,
            payload=raw_bytes,
            source_url=url,
        )
        records = parse_football_data_org_json(
            raw_bytes,
            league=league,
            bronze_sha256=bronze.sha256,
        )
        total_silver = self.storage.upsert_silver_matches(league.value, records)
        return IngestionResult(
            source="football_data_org",
            league_code=league.value,
            season=season_label,
            bronze=bronze,
            records_parsed=len(records),
            silver_total_rows=total_silver,
        )

    def ingest_statsbomb_match_events(
        self,
        match_id: int,
        *,
        competition_name: str = "StatsBomb Open Data",
        season: str = "unknown",
    ) -> IngestionResult:
        """Ingest StatsBomb Open Data match events JSON into Bronze & Silver shots.parquet."""
        url, raw_bytes = self._statsbomb.fetch_events_raw(match_id)
        bronze = self.storage.save_bronze(
            source="statsbomb_open_data",
            league_code="STATSBOMB",
            season=season,
            filename=f"events_{int(match_id)}.json",
            payload=raw_bytes,
            source_url=url,
        )
        shots = parse_statsbomb_shot_events(
            raw_bytes,
            match_id=match_id,
            competition_name=competition_name,
            season=season,
            bronze_sha256=bronze.sha256,
        )
        total_silver = self.storage.upsert_silver_shots(shots)
        return IngestionResult(
            source="statsbomb_open_data",
            league_code="STATSBOMB",
            season=season,
            bronze=bronze,
            records_parsed=len(shots),
            silver_total_rows=total_silver,
        )

    def rebuild_gold(self) -> GoldBuildResult:
        """Materialize deterministic Gold Parquet tables (standings + team_metrics) via DuckDB."""
        standings_path = self.storage.gold_standings_path()
        metrics_path = self.storage.gold_team_metrics_path()
        ensure_private_dir(standings_path.parent)
        ensure_private_dir(metrics_path.parent)

        standings_tmp = standings_path.with_suffix(".parquet.tmp")
        metrics_tmp = metrics_path.with_suffix(".parquet.tmp")

        with self.storage.connect() as conn:
            conn.execute(
                f"""
                COPY (
                    WITH finished AS (
                        SELECT * FROM silver_matches
                        WHERE status = 'FINISHED'
                          AND home_goals IS NOT NULL
                          AND away_goals IS NOT NULL
                    ),
                    team_rows AS (
                        SELECT
                            league_code,
                            season,
                            home_team AS team,
                            home_goals AS gf,
                            away_goals AS ga,
                            CASE WHEN home_goals > away_goals THEN 1 ELSE 0 END AS win,
                            CASE WHEN home_goals = away_goals THEN 1 ELSE 0 END AS draw,
                            CASE WHEN home_goals < away_goals THEN 1 ELSE 0 END AS loss,
                            CASE
                                WHEN home_goals > away_goals THEN 3
                                WHEN home_goals = away_goals THEN 1
                                ELSE 0
                            END AS pts
                        FROM finished
                        UNION ALL
                        SELECT
                            league_code,
                            season,
                            away_team AS team,
                            away_goals AS gf,
                            home_goals AS ga,
                            CASE WHEN away_goals > home_goals THEN 1 ELSE 0 END AS win,
                            CASE WHEN away_goals = home_goals THEN 1 ELSE 0 END AS draw,
                            CASE WHEN away_goals < home_goals THEN 1 ELSE 0 END AS loss,
                            CASE
                                WHEN away_goals > home_goals THEN 3
                                WHEN away_goals = home_goals THEN 1
                                ELSE 0
                            END AS pts
                        FROM finished
                    ),
                    agg AS (
                        SELECT
                            league_code,
                            season,
                            team,
                            COUNT(*)::INTEGER AS played,
                            SUM(win)::INTEGER AS wins,
                            SUM(draw)::INTEGER AS draws,
                            SUM(loss)::INTEGER AS losses,
                            SUM(gf)::INTEGER AS goals_for,
                            SUM(ga)::INTEGER AS goals_against,
                            (SUM(gf) - SUM(ga))::INTEGER AS goal_diff,
                            SUM(pts)::INTEGER AS points,
                            ROUND(SUM(pts)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS ppg
                        FROM team_rows
                        GROUP BY league_code, season, team
                    )
                    SELECT
                        ROW_NUMBER() OVER (
                            PARTITION BY league_code, season
                            ORDER BY points DESC, goal_diff DESC, goals_for DESC, team ASC
                        )::INTEGER AS position,
                        *
                    FROM agg
                    ORDER BY league_code, season, position
                ) TO {_sql_quote_path(standings_tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

            conn.execute(
                f"""
                COPY (
                    WITH finished AS (
                        SELECT * FROM silver_matches
                        WHERE status = 'FINISHED'
                          AND home_goals IS NOT NULL
                          AND away_goals IS NOT NULL
                    ),
                    home_stats AS (
                        SELECT
                            league_code,
                            season,
                            home_team AS team,
                            COUNT(*)::INTEGER AS home_played,
                            SUM(home_goals)::INTEGER AS home_gf,
                            SUM(away_goals)::INTEGER AS home_ga,
                            SUM(CASE WHEN home_goals > away_goals THEN 1 ELSE 0 END)::INTEGER AS home_wins,
                            AVG(implied_prob_home) AS home_avg_implied_win_prob
                        FROM finished
                        GROUP BY league_code, season, home_team
                    ),
                    away_stats AS (
                        SELECT
                            league_code,
                            season,
                            away_team AS team,
                            COUNT(*)::INTEGER AS away_played,
                            SUM(away_goals)::INTEGER AS away_gf,
                            SUM(home_goals)::INTEGER AS away_ga,
                            SUM(CASE WHEN away_goals > home_goals THEN 1 ELSE 0 END)::INTEGER AS away_wins,
                            AVG(implied_prob_away) AS away_avg_implied_win_prob
                        FROM finished
                        GROUP BY league_code, season, away_team
                    ),
                    combined AS (
                        SELECT
                            COALESCE(h.league_code, a.league_code) AS league_code,
                            COALESCE(h.season, a.season) AS season,
                            COALESCE(h.team, a.team) AS team,
                            COALESCE(h.home_played, 0)::INTEGER AS home_played,
                            COALESCE(h.home_gf, 0)::INTEGER AS home_gf,
                            COALESCE(h.home_ga, 0)::INTEGER AS home_ga,
                            COALESCE(a.away_played, 0)::INTEGER AS away_played,
                            COALESCE(a.away_gf, 0)::INTEGER AS away_gf,
                            COALESCE(a.away_ga, 0)::INTEGER AS away_ga,
                            (COALESCE(h.home_wins, 0) + COALESCE(a.away_wins, 0))::INTEGER AS total_wins,
                            h.home_avg_implied_win_prob,
                            a.away_avg_implied_win_prob
                        FROM home_stats h
                        FULL OUTER JOIN away_stats a
                          ON h.league_code = a.league_code
                         AND h.season = a.season
                         AND h.team = a.team
                    )
                    SELECT
                        league_code,
                        season,
                        team,
                        home_played,
                        home_gf,
                        home_ga,
                        ROUND(home_gf::DOUBLE / NULLIF(home_played, 0), 4) AS home_gf_per_match,
                        ROUND(home_ga::DOUBLE / NULLIF(home_played, 0), 4) AS home_ga_per_match,
                        away_played,
                        away_gf,
                        away_ga,
                        ROUND(away_gf::DOUBLE / NULLIF(away_played, 0), 4) AS away_gf_per_match,
                        ROUND(away_ga::DOUBLE / NULLIF(away_played, 0), 4) AS away_ga_per_match,
                        (home_played + away_played)::INTEGER AS total_played,
                        ROUND((home_gf + away_gf)::DOUBLE / NULLIF(home_played + away_played, 0), 4) AS gf_per_match,
                        ROUND((home_ga + away_ga)::DOUBLE / NULLIF(home_played + away_played, 0), 4) AS ga_per_match,
                        ROUND(total_wins::DOUBLE / NULLIF(home_played + away_played, 0), 4) AS win_rate,
                        ROUND((COALESCE(home_avg_implied_win_prob, 0) + COALESCE(away_avg_implied_win_prob, 0)) / 2.0, 4) AS avg_implied_win_prob
                    FROM combined
                    ORDER BY league_code, season, team
                ) TO {_sql_quote_path(metrics_tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

            os.replace(standings_tmp, standings_path)
            os.replace(metrics_tmp, metrics_path)
            set_private_file_permissions(standings_path)
            set_private_file_permissions(metrics_path)

            standings_rows = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM read_parquet({_sql_quote_path(standings_path)})"
                ).fetchone()[0]
            )
            metrics_rows = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM read_parquet({_sql_quote_path(metrics_path)})"
                ).fetchone()[0]
            )

        return GoldBuildResult(
            standings_rows=standings_rows,
            team_metrics_rows=metrics_rows,
            standings_path=str(standings_path.relative_to(self.storage.root)),
            team_metrics_path=str(metrics_path.relative_to(self.storage.root)),
        )

    def query_standings(
        self,
        league_code: str | LeagueCode,
        *,
        season: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Gold league standings deterministically."""
        path = self.storage.gold_standings_path()
        if not path.is_file():
            return []
        code = league_code.value if isinstance(league_code, LeagueCode) else league_code.upper()
        with self.storage.connect() as conn:
            if season:
                cursor = conn.execute(
                    f"SELECT * FROM read_parquet({_sql_quote_path(path)}) WHERE league_code = ? AND season = ? ORDER BY position ASC",
                    [code, season],
                )
            else:
                cursor = conn.execute(
                    f"SELECT * FROM read_parquet({_sql_quote_path(path)}) WHERE league_code = ? ORDER BY season DESC, position ASC",
                    [code],
                )
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    def query_team_metrics(
        self,
        league_code: str | LeagueCode,
        *,
        season: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Gold home/away team metrics used by the modeling engine."""
        path = self.storage.gold_team_metrics_path()
        if not path.is_file():
            return []
        code = league_code.value if isinstance(league_code, LeagueCode) else league_code.upper()
        with self.storage.connect() as conn:
            if season:
                cursor = conn.execute(
                    f"SELECT * FROM read_parquet({_sql_quote_path(path)}) WHERE league_code = ? AND season = ? ORDER BY team ASC",
                    [code, season],
                )
            else:
                cursor = conn.execute(
                    f"SELECT * FROM read_parquet({_sql_quote_path(path)}) WHERE league_code = ? ORDER BY season DESC, team ASC",
                    [code],
                )
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    def query_matches(
        self,
        *,
        league_code: str | LeagueCode | None = None,
        season: str | None = None,
        status: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Query canonical Silver matches using parameterized DuckDB SQL."""
        clauses: list[str] = []
        params: list[Any] = []
        if league_code is not None:
            code = league_code.value if isinstance(league_code, LeagueCode) else league_code.upper()
            clauses.append("league_code = ?")
            params.append(code)
        if season is not None:
            clauses.append("season = ?")
            params.append(season)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        bounded_limit = max(1, min(int(limit), 10000))
        params.append(bounded_limit)

        with self.storage.connect() as conn:
            cursor = conn.execute(
                f"SELECT * FROM silver_matches {where_sql} ORDER BY match_date ASC, home_team ASC LIMIT ?",
                params,
            )
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    def query_xg_summary(self, match_id: str | int) -> list[dict[str, Any]]:
        """Compute deterministic team-level xG and shot quality summary from StatsBomb events."""
        with self.storage.connect() as conn:
            cursor = conn.execute(
                """
                SELECT
                    match_id,
                    team,
                    COUNT(*)::INTEGER AS shots,
                    SUM(CASE WHEN is_goal THEN 1 ELSE 0 END)::INTEGER AS goals,
                    ROUND(SUM(statsbomb_xg), 4) AS total_xg,
                    ROUND(AVG(statsbomb_xg), 4) AS xg_per_shot,
                    ROUND(SUM(CASE WHEN outcome IN ('Goal', 'Saved', 'Saved to Post') THEN 1 ELSE 0 END)::DOUBLE / NULLIF(COUNT(*), 0), 4) AS on_target_rate
                FROM silver_shots
                WHERE match_id = ?
                GROUP BY match_id, team
                ORDER BY total_xg DESC, team ASC
                """,
                [str(match_id)],
            )
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    def summary(self) -> dict[str, Any]:
        """Return a non-sensitive operational summary of the local Lakehouse."""
        bronze_metas = list(self.storage.bronze_dir.rglob("*.meta.json"))
        with self.storage.connect() as conn:
            silver_matches = int(conn.execute("SELECT COUNT(*) FROM silver_matches").fetchone()[0])
            silver_shots = int(conn.execute("SELECT COUNT(*) FROM silver_shots").fetchone()[0])
            leagues_rows = conn.execute(
                "SELECT DISTINCT league_code, season FROM silver_matches ORDER BY league_code, season"
            ).fetchall()

        return {
            "data_root": str(self.storage.root),
            "bronze_artifacts": len(bronze_metas),
            "silver_matches": silver_matches,
            "silver_shots": silver_shots,
            "gold_standings_ready": self.storage.gold_standings_path().is_file(),
            "gold_team_metrics_ready": self.storage.gold_team_metrics_path().is_file(),
            "available_seasons": [{"league_code": row[0], "season": row[1]} for row in leagues_rows],
        }
