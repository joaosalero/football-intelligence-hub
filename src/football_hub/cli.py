"""CLI entrypoint for Football Intelligence Hub (used by one-click launchers)."""

from __future__ import annotations

import argparse
import json
import sys

from football_hub.core.onboarding import OnboardingOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="football-hub",
        description="Football Intelligence Hub — Diagnóstico local e inicialização.",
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

    if args.technical:
        print()
        print("Detalhes técnicos:")
        print(json.dumps(plan.assessment.technical_details, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
