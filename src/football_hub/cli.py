"""CLI entrypoint for Football Intelligence Hub (used by one-click launchers)."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser

from football_hub.core.onboarding import OnboardingOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="football-hub",
        description="Football Intelligence Hub — Plataforma local-first de inteligência de futebol.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Inicia o servidor local FastAPI + SPA em http://127.0.0.1:8765.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Porta local em 127.0.0.1 (padrão: 8765).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Não abre o navegador automaticamente ao iniciar com --serve.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Exibe o plano de onboarding em formato JSON estruturado.",
    )
    parser.add_argument(
        "--technical",
        action="store_true",
        help="Inclui detalhes técnicos de hardware no resumo em texto.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.serve:
        import uvicorn

        from football_hub.api import create_app

        port = max(1024, min(65535, int(args.port)))
        url = f"http://127.0.0.1:{port}"
        print(f"Iniciando Football Intelligence Hub em {url} (100% local, sem telemetria)...")
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        app = create_app()
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
        return 0

    orchestrator = OnboardingOrchestrator()
    plan = orchestrator.build_plan()

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print("=== Football Intelligence Hub (Local-First) ===")
    print(f"Perfil detectado: {plan.assessment.label_human} (Tier {int(plan.assessment.tier)})")
    print(plan.assessment.summary_human)
    print()
    print("O que funciona no seu computador:")
    for capability in plan.assessment.capabilities_human:
        print(f"  - {capability}")
    print()
    print("Próximos passos:")
    for step in plan.human_next_steps:
        print(f"  • {step}")
    print()
    print("Para abrir o painel web local: python -m football_hub --serve")

    if args.technical:
        print()
        print("Detalhes técnicos:")
        print(json.dumps(plan.assessment.technical_details, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
