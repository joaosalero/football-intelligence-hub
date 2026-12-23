"""Product 2: Quantitative Football BI & Predictions service backed by Lakehouse + Modeling."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

from football_hub.core.data import LEAGUE_REGISTRY, LakehousePipeline, LeagueCode
from football_hub.core.modeling import (
    BayesianStateSpaceModel,
    DixonColesModel,
    Fixture,
    MatchInput,
    TeamSimilarityEngine,
    evaluate_match_value,
    simulate_championship,
    simulate_what_if,
    walk_forward_backtest,
)


_SEED_CLUBS: dict[LeagueCode, list[tuple[str, float, float]]] = {
    LeagueCode.BRA: [
        ("Botafogo", 0.42, 0.32),
        ("Palmeiras", 0.44, 0.36),
        ("Flamengo", 0.38, 0.25),
        ("Fortaleza", 0.22, 0.20),
        ("Internacional", 0.24, 0.18),
        ("Sao Paulo", 0.16, 0.22),
        ("Bahia", 0.12, 0.05),
        ("Cruzeiro", 0.08, 0.12),
        ("Corinthians", 0.06, -0.02),
        ("Atletico Mineiro", 0.10, -0.06),
        ("Vasco da Gama", -0.08, -0.14),
        ("Gremio", -0.10, -0.12),
        ("Fluminense", -0.18, -0.10),
        ("Juventude", -0.22, -0.26),
        ("Vitoria", -0.26, -0.28),
        ("Cuiaba", -0.38, -0.34),
    ],
    LeagueCode.ENG: [
        ("Liverpool", 0.50, 0.40),
        ("Arsenal", 0.46, 0.42),
        ("Manchester City", 0.44, 0.30),
        ("Chelsea", 0.30, 0.18),
        ("Aston Villa", 0.22, 0.14),
        ("Newcastle United", 0.20, 0.12),
        ("Tottenham Hotspur", 0.24, 0.02),
        ("Brighton & Hove Albion", 0.14, 0.06),
        ("Nottingham Forest", 0.06, 0.16),
        ("Fulham", 0.04, 0.04),
        ("Manchester United", 0.02, -0.02),
        ("Brentford", 0.08, -0.12),
        ("West Ham United", -0.12, -0.16),
        ("Crystal Palace", -0.16, -0.12),
        ("Everton", -0.24, -0.14),
        ("Southampton", -0.42, -0.44),
    ],
    LeagueCode.ESP: [
        ("Real Madrid", 0.52, 0.40),
        ("Barcelona", 0.54, 0.32),
        ("Atletico Madrid", 0.34, 0.42),
        ("Athletic Club", 0.22, 0.24),
        ("Villarreal", 0.24, 0.08),
        ("Real Betis", 0.12, 0.10),
        ("Real Sociedad", 0.10, 0.16),
        ("Girona", 0.14, 0.02),
        ("Osasuna", 0.02, 0.00),
        ("Sevilla", -0.04, -0.04),
        ("Celta Vigo", -0.02, -0.14),
        ("Rayo Vallecano", -0.10, -0.08),
        ("Getafe", -0.22, 0.04),
        ("Valencia", -0.20, -0.18),
        ("Espanyol", -0.28, -0.24),
        ("Real Valladolid", -0.40, -0.42),
    ],
}


def _generate_seed_season(league: LeagueCode) -> tuple[list[MatchInput], list[Fixture]]:
    """Generate a deterministic, realistic offline league dataset for instant local exploration."""
    seed_map = {LeagueCode.BRA: 20251, LeagueCode.ENG: 20252, LeagueCode.ESP: 20253}
    rng = np.random.default_rng(seed_map[league])
    clubs = _SEED_CLUBS[league]
    start = date(2025, 1, 12)

    finished: list[MatchInput] = []
    remaining: list[Fixture] = []
    matchday = 0

    # First half (finished) + partial second half (finished) + last 3 rounds (remaining)
    n = len(clubs)
    for leg in (0, 1):
        for i in range(n):
            for j in range(i + 1, n):
                home_name, h_atk, h_def = clubs[i] if leg == 0 else clubs[j]
                away_name, a_atk, a_def = clubs[j] if leg == 0 else clubs[i]
                day = start + timedelta(days=(matchday // (n // 2)) * 7)
                matchday += 1

                if leg == 1 and i >= n - 4:
                    remaining.append(Fixture(home_team=home_name, away_team=away_name, match_date=day.isoformat()))
                    continue

                lam_h = float(np.exp(0.22 + 0.24 + h_atk - a_def))
                lam_a = float(np.exp(0.22 + a_atk - h_def))
                hg = int(rng.poisson(lam_h))
                ag = int(rng.poisson(lam_a))

                # Synthetic fair-ish 1X2 market odds with ~5% overround
                strength_diff = (h_atk + h_def) - (a_atk + a_def) + 0.24
                p_h = float(1.0 / (1.0 + np.exp(-strength_diff * 1.4)))
                p_d = 0.26 * (1.0 - abs(p_h - 0.5))
                p_a = max(0.05, 1.0 - p_h - p_d)
                tot = p_h + p_d + p_a
                oh = round(1.0 / ((p_h / tot) * 1.05), 2)
                od = round(1.0 / ((p_d / tot) * 1.05), 2)
                oa = round(1.0 / ((p_a / tot) * 1.05), 2)

                finished.append(
                    MatchInput(
                        match_date=day.isoformat(),
                        home_team=home_name,
                        away_team=away_name,
                        home_goals=hg,
                        away_goals=ag,
                        odds_home=max(1.08, oh),
                        odds_draw=max(2.40, od),
                        odds_away=max(1.08, oa),
                    )
                )
    return finished, remaining


def _compute_table_and_metrics(matches: list[MatchInput]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stats: dict[str, dict[str, Any]] = {}
    for m in matches:
        for t in (m.home_team, m.away_team):
            stats.setdefault(
                t,
                {
                    "team": t,
                    "played": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                    "goals_for": 0,
                    "goals_against": 0,
                    "points": 0,
                    "home_played": 0,
                    "home_gf": 0,
                    "home_ga": 0,
                    "away_played": 0,
                    "away_gf": 0,
                    "away_ga": 0,
                },
            )
        h = stats[m.home_team]
        a = stats[m.away_team]
        h["played"] += 1
        a["played"] += 1
        h["home_played"] += 1
        a["away_played"] += 1
        h["goals_for"] += m.home_goals
        h["goals_against"] += m.away_goals
        h["home_gf"] += m.home_goals
        h["home_ga"] += m.away_goals
        a["goals_for"] += m.away_goals
        a["goals_against"] += m.home_goals
        a["away_gf"] += m.away_goals
        a["away_ga"] += m.home_goals
        if m.home_goals > m.away_goals:
            h["wins"] += 1
            h["points"] += 3
            a["losses"] += 1
        elif m.home_goals < m.away_goals:
            a["wins"] += 1
            a["points"] += 3
            h["losses"] += 1
        else:
            h["draws"] += 1
            a["draws"] += 1
            h["points"] += 1
            a["points"] += 1

    standings = []
    metrics = []
    for row in stats.values():
        gd = row["goals_for"] - row["goals_against"]
        played = max(1, row["played"])
        hp = max(1, row["home_played"])
        ap = max(1, row["away_played"])
        standings.append(
            {
                "team": row["team"],
                "played": row["played"],
                "wins": row["wins"],
                "draws": row["draws"],
                "losses": row["losses"],
                "goals_for": row["goals_for"],
                "goals_against": row["goals_against"],
                "goal_diff": gd,
                "points": row["points"],
                "ppg": round(row["points"] / played, 3),
            }
        )
        metrics.append(
            {
                "team": row["team"],
                "home_gf_per_match": round(row["home_gf"] / hp, 3),
                "home_ga_per_match": round(row["home_ga"] / hp, 3),
                "away_gf_per_match": round(row["away_gf"] / ap, 3),
                "away_ga_per_match": round(row["away_ga"] / ap, 3),
                "gf_per_match": round(row["goals_for"] / played, 3),
                "ga_per_match": round(row["goals_against"] / played, 3),
                "win_rate": round(row["wins"] / played, 3),
            }
        )

    standings.sort(key=lambda r: (-r["points"], -r["goal_diff"], -r["goals_for"], r["team"]))
    for pos, row in enumerate(standings, start=1):
        row["position"] = pos
    metrics.sort(key=lambda r: r["team"])
    return standings, metrics


class QuantBIService:
    """High-level Product 2 orchestrator serving standings, predictions, simulations, and backtests."""

    def __init__(self, pipeline: LakehousePipeline | None = None) -> None:
        self._pipeline = pipeline
        self._dc_cache: dict[LeagueCode, DixonColesModel] = {}
        self._bss_cache: dict[LeagueCode, BayesianStateSpaceModel] = {}

    def list_leagues(self) -> list[dict[str, Any]]:
        return [
            {
                "code": meta.code.value,
                "name": meta.name,
                "country": meta.country,
            }
            for meta in LEAGUE_REGISTRY.values()
        ]

    def _load_league_matches(self, league: LeagueCode) -> tuple[list[MatchInput], list[Fixture], str]:
        if self._pipeline is not None:
            finished_rows = self._pipeline.query_matches(league_code=league, status="FINISHED", limit=1000)
            if len(finished_rows) >= 10:
                scheduled_rows = self._pipeline.query_matches(league_code=league, status="SCHEDULED", limit=500)
                finished = [MatchInput.from_record(r) for r in finished_rows if r.get("home_goals") is not None]
                fixtures = [
                    Fixture(home_team=r["home_team"], away_team=r["away_team"], match_date=r["match_date"])
                    for r in scheduled_rows
                ]
                return finished, fixtures, "lakehouse_parquet"
        finished, fixtures = _generate_seed_season(league)
        return finished, fixtures, "offline_deterministic_seed"

    def _get_models(self, league: LeagueCode) -> tuple[DixonColesModel, BayesianStateSpaceModel, list[MatchInput], list[Fixture], str]:
        finished, fixtures, data_source = self._load_league_matches(league)
        if league not in self._dc_cache:
            self._dc_cache[league] = DixonColesModel().fit(finished)
        if league not in self._bss_cache:
            self._bss_cache[league] = BayesianStateSpaceModel().fit(finished)
        return self._dc_cache[league], self._bss_cache[league], finished, fixtures, data_source

    def get_standings(self, league: LeagueCode) -> dict[str, Any]:
        dc, _bss, finished, fixtures, source = self._get_models(league)
        standings, _metrics = _compute_table_and_metrics(finished)
        return {
            "league": league.value,
            "league_name": LEAGUE_REGISTRY[league].name,
            "data_source": source,
            "finished_matches": len(finished),
            "remaining_fixtures": len(fixtures),
            "standings": standings,
            "dixon_coles_ratings": dc.team_ratings(),
            "upcoming_fixtures": [
                {"home_team": f.home_team, "away_team": f.away_team, "match_date": f.match_date}
                for f in fixtures[:20]
            ],
        }

    def predict_match(self, league: LeagueCode, home_team: str, away_team: str) -> dict[str, Any]:
        dc, bss, _finished, _fixtures, source = self._get_models(league)
        pred_dc = dc.predict(home_team, away_team)
        pred_bss = bss.predict(home_team, away_team)
        return {
            "league": league.value,
            "data_source": source,
            "dixon_coles": pred_dc.to_dict(include_matrix=True),
            "bayesian_state_space": pred_bss.to_dict(include_matrix=False),
        }

    def simulate_league(
        self,
        league: LeagueCode,
        *,
        n_simulations: int = 1024,
        fixture_overrides: dict[tuple[str, str], str] | None = None,
    ) -> dict[str, Any]:
        dc, _bss, finished, fixtures, source = self._get_models(league)
        standings, _ = _compute_table_and_metrics(finished)
        table = {
            row["team"]: {"points": row["points"], "goal_diff": row["goal_diff"]}
            for row in standings
        }
        if fixture_overrides:
            res = simulate_what_if(
                current_table=table,
                remaining_fixtures=fixtures,
                predictor=dc,
                fixture_overrides=fixture_overrides,
                n_simulations=n_simulations,
                top_k=4,
                relegation_spots=4,
            )
            res["league"] = league.value
            res["data_source"] = source
            return res

        sim = simulate_championship(
            current_table=table,
            remaining_fixtures=fixtures,
            predictor=dc,
            n_simulations=n_simulations,
            top_k=4,
            relegation_spots=4,
        )
        sim["league"] = league.value
        sim["data_source"] = source
        return sim

    def evaluate_value(
        self,
        league: LeagueCode,
        *,
        home_team: str,
        away_team: str,
        odds_home: float,
        odds_draw: float,
        odds_away: float,
        kelly_fraction: float = 0.25,
    ) -> dict[str, Any]:
        dc, _bss, _finished, _fixtures, _source = self._get_models(league)
        pred = dc.predict(home_team, away_team)
        return evaluate_match_value(
            pred,
            odds_home=odds_home,
            odds_draw=odds_draw,
            odds_away=odds_away,
            kelly_fraction=kelly_fraction,
        )

    def team_similarity(self, league: LeagueCode, *, target_team: str | None = None) -> dict[str, Any]:
        _dc, _bss, finished, _fixtures, source = self._get_models(league)
        _standings, metrics = _compute_table_and_metrics(finished)
        engine = TeamSimilarityEngine().fit(metrics, n_components=2)
        focus_team = target_team if (target_team and target_team in engine.teams_) else engine.teams_[0]
        return {
            "league": league.value,
            "data_source": source,
            "target_team": focus_team,
            "similar_teams": engine.find_similar(focus_team, top_k=5),
            "pca": engine.pca_projection(),
        }

    def run_backtest(self, league: LeagueCode) -> dict[str, Any]:
        _dc, _bss, finished, _fixtures, source = self._get_models(league)
        min_train = max(20, len(finished) // 3)
        report = walk_forward_backtest(
            finished,
            model_factory=BayesianStateSpaceModel,
            min_train_matches=min_train,
            retrain_every=max(8, len(finished) // 12),
        )
        payload = report.to_dict()
        payload["league"] = league.value
        payload["data_source"] = source
        return payload
