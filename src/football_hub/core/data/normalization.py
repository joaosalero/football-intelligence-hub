"""Deterministic team name, date, and odds normalization helpers."""

from __future__ import annotations

from datetime import datetime


# Curated canonical mappings for BR (BSA), EN (PL), and ES (PD) across data providers.
TEAM_ALIASES: dict[str, str] = {
    # England (Premier League)
    "man united": "Manchester United",
    "manchester united fc": "Manchester United",
    "man city": "Manchester City",
    "manchester city fc": "Manchester City",
    "arsenal fc": "Arsenal",
    "chelsea fc": "Chelsea",
    "liverpool fc": "Liverpool",
    "tottenham": "Tottenham Hotspur",
    "tottenham hotspur fc": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "newcastle": "Newcastle United",
    "newcastle united fc": "Newcastle United",
    "west ham": "West Ham United",
    "west ham united fc": "West Ham United",
    "aston villa fc": "Aston Villa",
    "brighton": "Brighton & Hove Albion",
    "brighton & hove albion fc": "Brighton & Hove Albion",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton wanderers fc": "Wolverhampton Wanderers",
    "nott'm forest": "Nottingham Forest",
    "nottingham forest fc": "Nottingham Forest",
    "crystal palace fc": "Crystal Palace",
    "everton fc": "Everton",
    "fulham fc": "Fulham",
    "brentford fc": "Brentford",
    "bournemouth": "AFC Bournemouth",
    "afc bournemouth": "AFC Bournemouth",
    "leicester": "Leicester City",
    "leicester city fc": "Leicester City",
    "ipswich": "Ipswich Town",
    "ipswich town fc": "Ipswich Town",
    "southampton fc": "Southampton",
    # Spain (La Liga)
    "real madrid cf": "Real Madrid",
    "fc barcelona": "Barcelona",
    "ath madrid": "Atletico Madrid",
    "atletico madrid": "Atletico Madrid",
    "club atlético de madrid": "Atletico Madrid",
    "atlético madrid": "Atletico Madrid",
    "ath bilbao": "Athletic Club",
    "athletic club": "Athletic Club",
    "athletic bilbao": "Athletic Club",
    "sociedad": "Real Sociedad",
    "real sociedad de fútbol": "Real Sociedad",
    "betis": "Real Betis",
    "real betis balompié": "Real Betis",
    "sevilla fc": "Sevilla",
    "valencia cf": "Valencia",
    "villarreal cf": "Villarreal",
    "girona fc": "Girona",
    "celta": "Celta Vigo",
    "rc celta de vigo": "Celta Vigo",
    "espanol": "Espanyol",
    "rcd espanyol de barcelona": "Espanyol",
    "mallorca": "RCD Mallorca",
    "rcd mallorca": "RCD Mallorca",
    "osasuna": "CA Osasuna",
    "ca osasuna": "CA Osasuna",
    "getafe cf": "Getafe",
    "vallecano": "Rayo Vallecano",
    "rayo vallecano de madrid": "Rayo Vallecano",
    "alaves": "Deportivo Alaves",
    "deportivo alavés": "Deportivo Alaves",
    "las palmas": "UD Las Palmas",
    "ud las palmas": "UD Las Palmas",
    "valladolid": "Real Valladolid",
    "real valladolid cf": "Real Valladolid",
    "leganes": "CD Leganes",
    "cd leganés": "CD Leganes",
    # Brazil (Brasileirão Série A)
    "cr flamengo": "Flamengo",
    "flamengo rj": "Flamengo",
    "se palmeiras": "Palmeiras",
    "botafogo fr": "Botafogo",
    "botafogo rj": "Botafogo",
    "sao paulo": "Sao Paulo",
    "são paulo fc": "Sao Paulo",
    "sao paulo fc": "Sao Paulo",
    "sc internacional": "Internacional",
    "clube atlético mineiro": "Atletico Mineiro",
    "atletico-mg": "Atletico Mineiro",
    "atletico mg": "Atletico Mineiro",
    "cruzeiro ec": "Cruzeiro",
    "ec bahia": "Bahia",
    "fortaleza ec": "Fortaleza",
    "sc corinthians paulista": "Corinthians",
    "fluminense fc": "Fluminense",
    "cr vasco da gama": "Vasco da Gama",
    "vasco": "Vasco da Gama",
    "grêmio fbpa": "Gremio",
    "gremio": "Gremio",
    "ca paranaense": "Athletico Paranaense",
    "athletico-pr": "Athletico Paranaense",
    "athletico pr": "Athletico Paranaense",
    "rb bragantino": "Red Bull Bragantino",
    "bragantino": "Red Bull Bragantino",
    "ec vitória": "Vitoria",
    "vitoria": "Vitoria",
    "ec juventude": "Juventude",
    "criciúma ec": "Criciuma",
    "criciuma": "Criciuma",
    "cuiabá ec": "Cuiaba",
    "cuiaba": "Cuiaba",
    "ac goianiense": "Atletico Goianiense",
    "atletico go": "Atletico Goianiense",
    "santos fc": "Santos",
}


def normalize_team_name(name: str) -> str:
    """Normalize a club name deterministically across providers."""
    cleaned = " ".join((name or "").strip().split())
    if not cleaned:
        return "Unknown"
    mapped = TEAM_ALIASES.get(cleaned.lower())
    return mapped if mapped is not None else cleaned


def parse_match_date(raw: str) -> str:
    """Parse common football provider date strings into ISO YYYY-MM-DD."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ValueError("Data da partida vazia.")

    # ISO-8601 timestamp (e.g. 2025-08-16T14:00:00Z)
    if len(cleaned) >= 10 and cleaned[4] == "-" and cleaned[7] == "-":
        return cleaned[:10]

    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Formato de data não reconhecido: {raw!r}")


def parse_optional_int(raw: object) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def parse_optional_float(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value > 0 else None


def implied_probabilities_from_odds(
    odds_home: float | None,
    odds_draw: float | None,
    odds_away: float | None,
) -> tuple[float | None, float | None, float | None]:
    """Compute overround-removed fair implied probabilities from 1X2 decimal odds."""
    if not (odds_home and odds_draw and odds_away):
        return None, None, None
    if odds_home <= 1.0 or odds_draw <= 1.0 or odds_away <= 1.0:
        return None, None, None

    raw_h = 1.0 / odds_home
    raw_d = 1.0 / odds_draw
    raw_a = 1.0 / odds_away
    total = raw_h + raw_d + raw_a
    if total <= 0:
        return None, None, None
    return (
        round(raw_h / total, 6),
        round(raw_d / total, 6),
        round(raw_a / total, 6),
    )
