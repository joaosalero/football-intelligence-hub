from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from football_hub.core.data import (
    LakehousePipeline,
    LeagueCode,
    SafeDataFetcher,
    implied_probabilities_from_odds,
    normalize_team_name,
    parse_match_date,
    validate_data_source_url,
)
from football_hub.core.security import SecretVault, SecurityValidationError


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._buf.close()


ENG_CSV = """Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA
E0,16/08/2024,Man United,Fulham,1,0,0,0,1.60,4.20,5.50
E0,17/08/2024,Arsenal,Wolves,2,0,1,0,1.25,6.00,11.00
E0,24/08/2024,Fulham,Arsenal,1,1,0,1,5.20,3.90,1.65
""".encode("utf-8")

BRA_CSV = """Country,League,Season,Date,Home,Away,HG,AG,B365H,B365D,B365A
Brazil,Serie A,2024,14/04/2024,Flamengo RJ,Sao Paulo,2,1,1.75,3.50,4.80
Brazil,Serie A,2024,14/04/2024,SE Palmeiras,Botafogo RJ,1,1,1.90,3.40,4.10
Brazil,Serie A,2023,10/11/2023,Flamengo RJ,SE Palmeiras,3,0,2.10,3.30,3.60
""".encode("utf-8")

ESP_ORG_JSON = json.dumps(
    {
        "matches": [
            {
                "utcDate": "2024-08-18T19:30:00Z",
                "status": "FINISHED",
                "season": {"startDate": "2024-08-15", "endDate": "2025-05-25"},
                "homeTeam": {"name": "Real Madrid CF"},
                "awayTeam": {"name": "FC Barcelona"},
                "score": {"fullTime": {"home": 2, "away": 1}, "halfTime": {"home": 1, "away": 0}},
            },
            {
                "utcDate": "2024-08-25T19:30:00Z",
                "status": "SCHEDULED",
                "season": {"startDate": "2024-08-15", "endDate": "2025-05-25"},
                "homeTeam": {"name": "Club Atlético de Madrid"},
                "awayTeam": {"name": "Real Madrid CF"},
                "score": {"fullTime": {"home": None, "away": None}, "halfTime": {"home": None, "away": None}},
            },
        ]
    }
).encode("utf-8")

ENG_ORG_JSON_OVERLAP = json.dumps(
    {
        "matches": [
            {
                "utcDate": "2024-08-16T19:00:00Z",
                "status": "FINISHED",
                "season": {"startDate": "2024-08-16", "endDate": "2025-05-25"},
                "homeTeam": {"name": "Manchester United FC"},
                "awayTeam": {"name": "Fulham FC"},
                "score": {"fullTime": {"home": 1, "away": 0}, "halfTime": {"home": 0, "away": 0}},
            }
        ]
    }
).encode("utf-8")

STATSBOMB_EVENTS_JSON = json.dumps(
    [
        {"id": "pass-1", "type": {"name": "Pass"}, "team": {"name": "Arsenal FC"}},
        {
            "id": "shot-1",
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 23,
            "second": 14,
            "team": {"name": "Arsenal FC"},
            "player": {"name": "Bukayo Saka"},
            "location": [108.5, 42.0],
            "play_pattern": {"name": "Regular Play"},
            "shot": {
                "statsbomb_xg": 0.34,
                "end_location": [120.0, 38.2, 1.1],
                "outcome": {"name": "Goal"},
                "body_part": {"name": "Left Foot"},
                "technique": {"name": "Normal"},
            },
        },
        {
            "id": "shot-2",
            "type": {"name": "Shot"},
            "period": 2,
            "minute": 67,
            "second": 45,
            "team": {"name": "Arsenal FC"},
            "player": {"name": "Martin Odegaard"},
            "location": [99.0, 35.0],
            "play_pattern": {"name": "From Corner"},
            "shot": {
                "statsbomb_xg": 0.11,
                "end_location": [118.0, 41.0],
                "outcome": {"name": "Saved"},
                "body_part": {"name": "Left Foot"},
                "technique": {"name": "Half Volley"},
            },
        },
        {
            "id": "shot-3",
            "type": {"name": "Shot"},
            "period": 2,
            "minute": 81,
            "second": 10,
            "team": {"name": "Wolverhampton Wanderers FC"},
            "player": {"name": "Matheus Cunha"},
            "location": [102.0, 48.0],
            "play_pattern": {"name": "From Counter"},
            "shot": {
                "statsbomb_xg": 0.15,
                "end_location": [120.0, 52.0],
                "outcome": {"name": "Off T"},
                "body_part": {"name": "Right Foot"},
                "technique": {"name": "Normal"},
            },
        },
    ]
).encode("utf-8")


def test_url_allowlist_and_max_bytes() -> None:
    assert validate_data_source_url("https://www.football-data.co.uk/new/BRA.csv").startswith("https://")
    with pytest.raises(SecurityValidationError):
        validate_data_source_url("http://www.football-data.co.uk/new/BRA.csv")
    with pytest.raises(SecurityValidationError):
        validate_data_source_url("https://evil.example.com/data.csv")

    tiny_fetcher = SafeDataFetcher(
        opener=lambda req, timeout=30.0: _FakeResponse(b"x" * 100),
        max_bytes=50,
    )
    with pytest.raises(SecurityValidationError):
        tiny_fetcher.fetch_bytes("https://www.football-data.co.uk/new/BRA.csv")


def test_normalization_and_implied_probabilities() -> None:
    assert normalize_team_name("Man United") == "Manchester United"
    assert normalize_team_name("Manchester United FC") == "Manchester United"
    assert normalize_team_name("CR Flamengo") == "Flamengo"
    assert normalize_team_name("Club Atlético de Madrid") == "Atletico Madrid"

    assert parse_match_date("16/08/2024") == "2024-08-16"
    assert parse_match_date("2024-08-18T19:30:00Z") == "2024-08-18"

    ph, pd, pa = implied_probabilities_from_odds(2.0, 3.5, 4.0)
    assert ph is not None and pd is not None and pa is not None
    assert abs((ph + pd + pa) - 1.0) < 1e-5


def test_lakehouse_end_to_end_bronze_silver_gold(tmp_path: Path) -> None:
    captured_headers: dict[str, str] = {}

    def fake_opener(request: Any, timeout: float = 30.0) -> _FakeResponse:
        url = request.full_url
        if "football-data.org" in url:
            captured_headers.update(dict(request.header_items()))
        if url.endswith("/E0.csv"):
            return _FakeResponse(ENG_CSV)
        if url.endswith("/BRA.csv"):
            return _FakeResponse(BRA_CSV)
        if "/competitions/PD/matches" in url:
            return _FakeResponse(ESP_ORG_JSON)
        if "/competitions/PL/matches" in url:
            return _FakeResponse(ENG_ORG_JSON_OVERLAP)
        if "/events/3895302.json" in url:
            return _FakeResponse(STATSBOMB_EVENTS_JSON)
        raise AssertionError(f"Unexpected URL: {url}")

    vault = SecretVault(auto_detect_keyring=False)
    vault.set_key("football_data_org", "fd-org-test-token-123456")

    fetcher = SafeDataFetcher(opener=fake_opener)
    pipeline = LakehousePipeline(data_root=tmp_path / "lakehouse", fetcher=fetcher, vault=vault)

    # 1. Ingest ENG (Football-Data.co.uk) + overlapping ENG (football-data.org)
    res_eng_uk = pipeline.ingest_football_data_uk(LeagueCode.ENG, season_code="2425")
    assert res_eng_uk.records_parsed == 3
    assert len(res_eng_uk.bronze.sha256) == 64

    res_eng_org = pipeline.ingest_football_data_org(LeagueCode.ENG, season_year=2024)
    assert res_eng_org.records_parsed == 1
    assert res_eng_org.silver_total_rows == 3  # Deduplicated by canonical match_id!
    assert captured_headers.get("X-auth-token") == "fd-org-test-token-123456"

    # Verify odds preserved after football-data.org overlap upsert
    eng_matches = pipeline.query_matches(league_code=LeagueCode.ENG)
    mu_match = next(m for m in eng_matches if m["home_team"] == "Manchester United")
    assert mu_match["odds_home"] == 1.60
    assert mu_match["implied_prob_home"] is not None

    # 2. Ingest BRA with season_filter="2024"
    res_bra = pipeline.ingest_football_data_uk(LeagueCode.BRA, season_code="2024", season_filter="2024")
    assert res_bra.records_parsed == 2

    # 3. Ingest ESP (football-data.org: 1 finished + 1 scheduled)
    res_esp = pipeline.ingest_football_data_org(LeagueCode.ESP, season_year=2024)
    assert res_esp.records_parsed == 2

    # 4. Ingest StatsBomb Open Data match events
    res_sb = pipeline.ingest_statsbomb_match_events(3895302, competition_name="Premier League", season="2024/2025")
    assert res_sb.records_parsed == 3
    assert res_sb.silver_total_rows == 3

    # 5. Rebuild Gold Parquet tables via DuckDB
    gold = pipeline.rebuild_gold()
    assert gold.standings_rows > 0
    assert gold.team_metrics_rows > 0

    # Verify Premier League standings: Arsenal (4 pts) > Manchester United (3 pts) > Fulham (1 pt) > Wolves (0 pts)
    eng_standings = pipeline.query_standings(LeagueCode.ENG, season="2024/2025")
    assert [row["team"] for row in eng_standings] == [
        "Arsenal",
        "Manchester United",
        "Fulham",
        "Wolverhampton Wanderers",
    ]
    assert eng_standings[0]["points"] == 4
    assert eng_standings[0]["position"] == 1

    # Verify La Liga standings exclude SCHEDULED matches
    esp_standings = pipeline.query_standings(LeagueCode.ESP, season="2024/2025")
    assert len(esp_standings) == 2
    assert esp_standings[0]["team"] == "Real Madrid"
    assert esp_standings[0]["points"] == 3

    # Verify Gold team metrics
    bra_metrics = pipeline.query_team_metrics(LeagueCode.BRA, season="2024")
    flamengo = next(m for m in bra_metrics if m["team"] == "Flamengo")
    assert flamengo["home_played"] == 1
    assert flamengo["home_gf"] == 2
    assert flamengo["win_rate"] == 1.0

    # Verify StatsBomb xG summary via DuckDB
    xg_summary = pipeline.query_xg_summary(3895302)
    assert len(xg_summary) == 2
    assert xg_summary[0]["team"] == "Arsenal"
    assert xg_summary[0]["shots"] == 2
    assert xg_summary[0]["goals"] == 1
    assert xg_summary[0]["total_xg"] == 0.45
    assert xg_summary[0]["on_target_rate"] == 1.0

    # Verify operational summary
    summary = pipeline.summary()
    assert summary["bronze_artifacts"] == 5
    assert summary["silver_matches"] == 7
    assert summary["silver_shots"] == 3
    assert summary["gold_standings_ready"] is True
    assert summary["gold_team_metrics_ready"] is True
