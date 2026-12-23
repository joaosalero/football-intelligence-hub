"""Local-first FastAPI gateway for Football Intelligence Hub (127.0.0.1 only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from football_hub.core.data import LakehousePipeline, LeagueCode
from football_hub.core.onboarding import OnboardingOrchestrator
from football_hub.core.security import (
    DEFAULT_TOKEN_HEADER,
    LOCALHOST_HOSTS,
    LocalTokenManager,
    PrivacyGate,
    PrivacyGateError,
    SecretVault,
    SecurityValidationError,
)
from football_hub.products.playground import simulate_kelly_sandbox, simulate_poisson_sandbox
from football_hub.products.quant_bi import QuantBIService
from football_hub.products.tactical_video import HybridTacticalAnalyst, create_ai_provider


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPA_DIST_DIR = PROJECT_ROOT / "ui" / "dist"


class VaultKeyRequest(BaseModel):
    provider: str = Field(..., min_length=2, max_length=32)
    api_key: str = Field(..., min_length=8, max_length=512)


class PredictRequest(BaseModel):
    league: LeagueCode = LeagueCode.BRA
    home_team: str = Field(..., min_length=1, max_length=120)
    away_team: str = Field(..., min_length=1, max_length=120)


class SimulateRequest(BaseModel):
    league: LeagueCode = LeagueCode.BRA
    n_simulations: int = Field(default=1024, ge=64, le=8192)
    overrides: list[dict[str, str]] = Field(default_factory=list, max_length=100)


class ValueRequest(BaseModel):
    league: LeagueCode = LeagueCode.BRA
    home_team: str = Field(..., min_length=1, max_length=120)
    away_team: str = Field(..., min_length=1, max_length=120)
    odds_home: float = Field(..., gt=1.0, le=1000.0)
    odds_draw: float = Field(..., gt=1.0, le=1000.0)
    odds_away: float = Field(..., gt=1.0, le=1000.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)


class TacticalAnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=10, max_length=4000)
    provider: str = Field(default="deterministic", max_length=32)
    model: str | None = Field(default=None, max_length=128)
    user_confirmed_egress: bool = False
    shot_events: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
    cv_tracks: list[dict[str, Any]] = Field(default_factory=list, max_length=2000)


class PoissonSandboxRequest(BaseModel):
    lambda_home: float = Field(default=1.6, ge=0.1, le=5.0)
    lambda_away: float = Field(default=1.1, ge=0.1, le=5.0)
    rho: float = Field(default=-0.05, ge=-0.20, le=0.20)


class KellySandboxRequest(BaseModel):
    model_prob: float = Field(default=0.55, gt=0.0, lt=1.0)
    market_odds: float = Field(default=2.10, gt=1.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    bankroll: float = Field(default=1000.0, gt=0.0)


def _extract_host_without_port(raw_host: str) -> str:
    host = (raw_host or "").strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.split(":", 1)[0]


def create_app(
    *,
    token_manager: LocalTokenManager | None = None,
    vault: SecretVault | None = None,
    privacy_gate: PrivacyGate | None = None,
    onboarding: OnboardingOrchestrator | None = None,
    quant_bi: QuantBIService | None = None,
    spa_dir: Path | None = None,
    allowed_hosts: frozenset[str] | None = None,
) -> FastAPI:
    """Create the local-first FastAPI application with anti-CSRF and DNS-rebinding protection."""
    tokens = token_manager or LocalTokenManager()
    secret_vault = vault or SecretVault()
    gate = privacy_gate or PrivacyGate()
    onboard = onboarding or OnboardingOrchestrator()
    bi = quant_bi or QuantBIService(pipeline=LakehousePipeline())
    ui_root = spa_dir or SPA_DIST_DIR
    valid_hosts = allowed_hosts if allowed_hosts is not None else LOCALHOST_HOSTS

    app = FastAPI(
        title="Football Intelligence Hub (Local-First)",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.token_manager = tokens
    app.state.vault = secret_vault
    app.state.privacy_gate = gate

    @app.middleware("http")
    async def security_headers_and_host_guard(request: Request, call_next: Any) -> Any:
        # 1. Strict Host header validation prevents DNS Rebinding attacks against 127.0.0.1
        host_header = request.headers.get("host", "")
        hostname = _extract_host_without_port(host_header)
        if hostname not in valid_hosts:
            return JSONResponse(
                status_code=403,
                content={"detail": "Host header não autorizado (proteção anti-DNS Rebinding)."},
            )

        response = await call_next(request)
        # 2. Defense-in-depth HTTP security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        if request.url.path == "/" or request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    def require_local_auth(
        x_football_hub_token: str | None = Header(default=None, alias=DEFAULT_TOKEN_HEADER),
        origin: str | None = Header(default=None),
    ) -> None:
        if not tokens.verify_request(token=x_football_hub_token, origin=origin):
            raise HTTPException(
                status_code=403,
                detail="Acesso local não autorizado: token anti-CSRF ou origem inválida.",
            )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "local_only": True,
            "telemetry": False,
        }

    @app.get("/api/onboarding/plan", dependencies=[Depends(require_local_auth)])
    def onboarding_plan() -> dict[str, Any]:
        return onboard.build_plan().to_dict()

    @app.get("/api/security/vault", dependencies=[Depends(require_local_auth)])
    def vault_status() -> dict[str, Any]:
        return secret_vault.to_public_dict()

    @app.post("/api/security/vault", dependencies=[Depends(require_local_auth)])
    def vault_set_key(req: VaultKeyRequest) -> dict[str, Any]:
        try:
            secret_vault.set_key(req.provider, req.api_key)
        except SecurityValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return secret_vault.to_public_dict()

    @app.delete("/api/security/vault/{provider}", dependencies=[Depends(require_local_auth)])
    def vault_forget_key(provider: str) -> dict[str, Any]:
        try:
            removed = secret_vault.forget_key(provider)
        except SecurityValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"removed": removed, "vault": secret_vault.to_public_dict()}

    @app.get("/api/security/privacy-gate/audit", dependencies=[Depends(require_local_auth)])
    def privacy_audit() -> dict[str, Any]:
        return {"entries": gate.audit_log()}

    @app.get("/api/bi/leagues", dependencies=[Depends(require_local_auth)])
    def bi_leagues() -> dict[str, Any]:
        return {"leagues": bi.list_leagues()}

    @app.get("/api/bi/standings/{league}", dependencies=[Depends(require_local_auth)])
    def bi_standings(league: LeagueCode) -> dict[str, Any]:
        return bi.get_standings(league)

    @app.post("/api/bi/predict", dependencies=[Depends(require_local_auth)])
    def bi_predict(req: PredictRequest) -> dict[str, Any]:
        if req.home_team.strip().lower() == req.away_team.strip().lower():
            raise HTTPException(status_code=400, detail="Mandante e visitante devem ser clubes diferentes.")
        return bi.predict_match(req.league, req.home_team, req.away_team)

    @app.post("/api/bi/simulate", dependencies=[Depends(require_local_auth)])
    def bi_simulate(req: SimulateRequest) -> dict[str, Any]:
        overrides_map: dict[tuple[str, str], str] = {}
        for item in req.overrides:
            h = item.get("home_team", "").strip()
            a = item.get("away_team", "").strip()
            out = item.get("outcome", "").strip().upper()
            if h and a and out in {"H", "D", "A"}:
                overrides_map[(h, a)] = out
        return bi.simulate_league(
            req.league,
            n_simulations=req.n_simulations,
            fixture_overrides=overrides_map or None,
        )

    @app.post("/api/bi/value", dependencies=[Depends(require_local_auth)])
    def bi_value(req: ValueRequest) -> dict[str, Any]:
        return bi.evaluate_value(
            req.league,
            home_team=req.home_team,
            away_team=req.away_team,
            odds_home=req.odds_home,
            odds_draw=req.odds_draw,
            odds_away=req.odds_away,
            kelly_fraction=req.kelly_fraction,
        )

    @app.get("/api/bi/similarity/{league}", dependencies=[Depends(require_local_auth)])
    def bi_similarity(league: LeagueCode, team: str | None = None) -> dict[str, Any]:
        return bi.team_similarity(league, target_team=team)

    @app.get("/api/bi/backtest/{league}", dependencies=[Depends(require_local_auth)])
    def bi_backtest(league: LeagueCode) -> dict[str, Any]:
        return bi.run_backtest(league)

    @app.post("/api/tactical/analyze", dependencies=[Depends(require_local_auth)])
    def tactical_analyze(req: TacticalAnalyzeRequest) -> dict[str, Any]:
        provider = None
        if req.provider.strip().lower() != "deterministic":
            try:
                provider = create_ai_provider(
                    req.provider,
                    vault=secret_vault,
                    privacy_gate=gate,
                    model=req.model,
                )
            except (ValueError, SecurityValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        analyst = HybridTacticalAnalyst(provider=provider)
        try:
            result = analyst.analyze(
                question=req.question,
                shot_events=req.shot_events,
                cv_tracks=req.cv_tracks,
                user_confirmed_egress=req.user_confirmed_egress,
            )
            return result.to_dict()
        except PrivacyGateError as exc:
            raise HTTPException(
                status_code=428,
                detail={
                    "code": "privacy_gate_confirmation_required",
                    "decision": exc.decision.to_dict(),
                },
            ) from exc
        except SecurityValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/playground/poisson", dependencies=[Depends(require_local_auth)])
    def playground_poisson(req: PoissonSandboxRequest) -> dict[str, Any]:
        return simulate_poisson_sandbox(
            lambda_home=req.lambda_home,
            lambda_away=req.lambda_away,
            rho=req.rho,
        )

    @app.post("/api/playground/kelly", dependencies=[Depends(require_local_auth)])
    def playground_kelly(req: KellySandboxRequest) -> dict[str, Any]:
        return simulate_kelly_sandbox(
            model_prob=req.model_prob,
            market_odds=req.market_odds,
            kelly_fraction=req.kelly_fraction,
            bankroll=req.bankroll,
        )

    assets_dir = ui_root / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    @app.get("/", response_class=HTMLResponse)
    def serve_spa() -> HTMLResponse:
        index_file = ui_root / "index.html"
        if not index_file.is_file():
            return HTMLResponse(
                "<html><body><h1>Football Intelligence Hub</h1>"
                "<p>API local ativa em 127.0.0.1. Execute <code>npm run build</code> em <code>ui/</code> para o painel completo.</p>"
                "</body></html>"
            )
        html = index_file.read_text(encoding="utf-8")
        # Inject ephemeral per-process anti-CSRF token into the locally served HTML shell
        token_tag = f'<meta name="football-hub-token" content="{tokens.token}" />'
        if "</head>" in html:
            html = html.replace("</head>", f"  {token_tag}\n</head>", 1)
        return HTMLResponse(html)

    return app
