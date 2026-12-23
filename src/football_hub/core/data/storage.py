"""Local Parquet + DuckDB Lakehouse storage engine (Bronze -> Silver -> Gold)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from football_hub.core.security.validators import (
    compute_sha256,
    ensure_private_dir,
    sanitize_path,
    set_private_file_permissions,
)

from .schemas import BronzeArtifact, MatchRecord, ShotEventRecord


DEFAULT_LAKEHOUSE_ROOT = Path(__file__).resolve().parents[4] / "data"

MATCH_ARROW_SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("league_code", pa.string()),
        ("season", pa.string()),
        ("match_date", pa.string()),
        ("status", pa.string()),
        ("home_team", pa.string()),
        ("away_team", pa.string()),
        ("home_goals", pa.int32()),
        ("away_goals", pa.int32()),
        ("home_ht_goals", pa.int32()),
        ("away_ht_goals", pa.int32()),
        ("odds_home", pa.float64()),
        ("odds_draw", pa.float64()),
        ("odds_away", pa.float64()),
        ("implied_prob_home", pa.float64()),
        ("implied_prob_draw", pa.float64()),
        ("implied_prob_away", pa.float64()),
        ("source", pa.string()),
        ("ingested_at_utc", pa.string()),
        ("bronze_sha256", pa.string()),
    ]
)

SHOT_ARROW_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("match_id", pa.string()),
        ("competition_name", pa.string()),
        ("season", pa.string()),
        ("team", pa.string()),
        ("player", pa.string()),
        ("minute", pa.int32()),
        ("second", pa.int32()),
        ("period", pa.int32()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("end_x", pa.float64()),
        ("end_y", pa.float64()),
        ("statsbomb_xg", pa.float64()),
        ("outcome", pa.string()),
        ("is_goal", pa.bool_()),
        ("body_part", pa.string()),
        ("technique", pa.string()),
        ("play_pattern", pa.string()),
        ("source", pa.string()),
        ("bronze_sha256", pa.string()),
    ]
)


def _sql_quote_path(path: Path) -> str:
    """Safely quote a POSIX file path for DuckDB SQL string literals."""
    escaped = path.as_posix().replace("'", "''")
    return f"'{escaped}'"


def _atomic_write_parquet(table: pa.Table, destination: Path) -> Path:
    ensure_private_dir(destination.parent)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, destination)
    set_private_file_permissions(destination)
    return destination


class LakehouseStorage:
    """Manages Bronze raw files, Silver Parquet tables, and Gold DuckDB views."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = ensure_private_dir(Path(root) if root is not None else DEFAULT_LAKEHOUSE_ROOT).resolve()
        self.bronze_dir = ensure_private_dir(self.root / "bronze")
        self.silver_dir = ensure_private_dir(self.root / "silver")
        self.gold_dir = ensure_private_dir(self.root / "gold")
        self.duckdb_path = self.root / "lakehouse.duckdb"

    def save_bronze(
        self,
        *,
        source: str,
        league_code: str,
        season: str,
        filename: str,
        payload: bytes,
        source_url: str,
    ) -> BronzeArtifact:
        """Persist raw bytes immutably into Bronze with SHA-256 lineage metadata."""
        rel_dir = Path(Path(source).name) / Path(league_code.upper()).name
        target_dir = ensure_private_dir(sanitize_path(rel_dir, base_dir=self.bronze_dir))
        safe_name = Path(filename).name
        target_file = sanitize_path(target_dir / safe_name, base_dir=target_dir)

        tmp_file = target_file.with_suffix(target_file.suffix + ".tmp")
        tmp_file.write_bytes(payload)
        os.replace(tmp_file, target_file)
        set_private_file_permissions(target_file)

        digest = compute_sha256(target_file)
        artifact = BronzeArtifact(
            source=source,
            league_code=league_code.upper(),
            season=season,
            file_path=str(target_file.relative_to(self.root)),
            sha256=digest,
            size_bytes=len(payload),
            source_url=source_url,
            ingested_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        meta_path = target_file.with_suffix(target_file.suffix + ".meta.json")
        meta_path.write_text(json.dumps(artifact.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        set_private_file_permissions(meta_path)
        return artifact

    def silver_matches_path(self, league_code: str) -> Path:
        rel = Path("silver") / "matches" / f"league={league_code.upper()}" / "matches.parquet"
        return sanitize_path(rel, base_dir=self.root)

    def silver_shots_path(self) -> Path:
        rel = Path("silver") / "events" / "shots.parquet"
        return sanitize_path(rel, base_dir=self.root)

    def gold_standings_path(self) -> Path:
        rel = Path("gold") / "standings" / "standings.parquet"
        return sanitize_path(rel, base_dir=self.root)

    def gold_team_metrics_path(self) -> Path:
        rel = Path("gold") / "team_metrics" / "team_metrics.parquet"
        return sanitize_path(rel, base_dir=self.root)

    def upsert_silver_matches(self, league_code: str, records: list[MatchRecord]) -> int:
        """Deduplicate and upsert canonical matches into Silver Parquet for a league."""
        if not records:
            return 0
        target = self.silver_matches_path(league_code)
        merged: dict[str, dict[str, Any]] = {}

        if target.is_file():
            existing_table = pq.read_table(target)
            for row in existing_table.to_pylist():
                merged[str(row["match_id"])] = row

        for record in records:
            row = record.to_dict()
            existing = merged.get(record.match_id)
            if existing is not None:
                # Preserve non-null odds or scores if new record omits them
                for field_name in (
                    "home_goals",
                    "away_goals",
                    "home_ht_goals",
                    "away_ht_goals",
                    "odds_home",
                    "odds_draw",
                    "odds_away",
                    "implied_prob_home",
                    "implied_prob_draw",
                    "implied_prob_away",
                ):
                    if row.get(field_name) is None and existing.get(field_name) is not None:
                        row[field_name] = existing[field_name]
            merged[record.match_id] = row

        ordered = sorted(
            merged.values(),
            key=lambda item: (item["season"], item["match_date"], item["home_team"], item["away_team"]),
        )
        table = pa.Table.from_pylist(ordered, schema=MATCH_ARROW_SCHEMA)
        _atomic_write_parquet(table, target)
        return len(ordered)

    def upsert_silver_shots(self, records: list[ShotEventRecord]) -> int:
        """Deduplicate and upsert StatsBomb shot/xG events into Silver Parquet."""
        if not records:
            return 0
        target = self.silver_shots_path()
        merged: dict[str, dict[str, Any]] = {}

        if target.is_file():
            existing_table = pq.read_table(target)
            for row in existing_table.to_pylist():
                merged[str(row["event_id"])] = row

        for record in records:
            merged[record.event_id] = record.to_dict()

        ordered = sorted(
            merged.values(),
            key=lambda item: (item["match_id"], item["period"], item["minute"], item["second"], item["event_id"]),
        )
        table = pa.Table.from_pylist(ordered, schema=SHOT_ARROW_SCHEMA)
        _atomic_write_parquet(table, target)
        return len(ordered)

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Open a local DuckDB connection and register Silver/Gold views."""
        conn = duckdb.connect(str(self.duckdb_path))
        set_private_file_permissions(self.duckdb_path)
        self._register_views(conn)
        return conn

    def _register_views(self, conn: duckdb.DuckDBPyConnection) -> None:
        match_files = sorted((self.silver_dir / "matches").glob("league=*/matches.parquet"))
        if match_files:
            file_list = ", ".join(_sql_quote_path(p) for p in match_files)
            conn.execute(
                f"CREATE OR REPLACE VIEW silver_matches AS SELECT * FROM read_parquet([{file_list}], union_by_name=true)"
            )
        else:
            conn.execute(
                """
                CREATE OR REPLACE VIEW silver_matches AS
                SELECT
                    CAST(NULL AS VARCHAR) AS match_id,
                    CAST(NULL AS VARCHAR) AS league_code,
                    CAST(NULL AS VARCHAR) AS season,
                    CAST(NULL AS VARCHAR) AS match_date,
                    CAST(NULL AS VARCHAR) AS status,
                    CAST(NULL AS VARCHAR) AS home_team,
                    CAST(NULL AS VARCHAR) AS away_team,
                    CAST(NULL AS INTEGER) AS home_goals,
                    CAST(NULL AS INTEGER) AS away_goals,
                    CAST(NULL AS INTEGER) AS home_ht_goals,
                    CAST(NULL AS INTEGER) AS away_ht_goals,
                    CAST(NULL AS DOUBLE) AS odds_home,
                    CAST(NULL AS DOUBLE) AS odds_draw,
                    CAST(NULL AS DOUBLE) AS odds_away,
                    CAST(NULL AS DOUBLE) AS implied_prob_home,
                    CAST(NULL AS DOUBLE) AS implied_prob_draw,
                    CAST(NULL AS DOUBLE) AS implied_prob_away,
                    CAST(NULL AS VARCHAR) AS source,
                    CAST(NULL AS VARCHAR) AS ingested_at_utc,
                    CAST(NULL AS VARCHAR) AS bronze_sha256
                WHERE FALSE
                """
            )

        shots_file = self.silver_shots_path()
        if shots_file.is_file():
            conn.execute(
                f"CREATE OR REPLACE VIEW silver_shots AS SELECT * FROM read_parquet({_sql_quote_path(shots_file)})"
            )
        else:
            conn.execute(
                """
                CREATE OR REPLACE VIEW silver_shots AS
                SELECT
                    CAST(NULL AS VARCHAR) AS event_id,
                    CAST(NULL AS VARCHAR) AS match_id,
                    CAST(NULL AS VARCHAR) AS competition_name,
                    CAST(NULL AS VARCHAR) AS season,
                    CAST(NULL AS VARCHAR) AS team,
                    CAST(NULL AS VARCHAR) AS player,
                    CAST(NULL AS INTEGER) AS minute,
                    CAST(NULL AS INTEGER) AS second,
                    CAST(NULL AS INTEGER) AS period,
                    CAST(NULL AS DOUBLE) AS x,
                    CAST(NULL AS DOUBLE) AS y,
                    CAST(NULL AS DOUBLE) AS end_x,
                    CAST(NULL AS DOUBLE) AS end_y,
                    CAST(NULL AS DOUBLE) AS statsbomb_xg,
                    CAST(NULL AS VARCHAR) AS outcome,
                    CAST(NULL AS BOOLEAN) AS is_goal,
                    CAST(NULL AS VARCHAR) AS body_part,
                    CAST(NULL AS VARCHAR) AS technique,
                    CAST(NULL AS VARCHAR) AS play_pattern,
                    CAST(NULL AS VARCHAR) AS source,
                    CAST(NULL AS VARCHAR) AS bronze_sha256
                WHERE FALSE
                """
            )
