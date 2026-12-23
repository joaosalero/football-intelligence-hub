# Football Intelligence Hub

Plataforma **local-first** de inteligência, estatística quantitativa e análise tática de futebol — pensada tanto para **apaixonados por futebol** (uso com 1 clique, sem terminal) quanto para **recrutadores técnicos** (Engenharia de Software, Dados, Ciência de Dados e IA).

## Pilares & Módulos Implementados

- **Segurança & Privacidade by Design (`core/security`):** token efêmero anti-CSRF em `127.0.0.1`, cofre BYOK (`keyring` nativo + fallback em memória), *Privacy Gate* explícito (HTTP 428 antes de qualquer saída de rede; vídeo bruto nunca sai da máquina), sanitização `Path.resolve()`, SHA-256, permissões `0700`/`0600` e retenção automática.
- **Onboarding Autônomo (`core/hardware` + `core/onboarding` + `models/catalog.json`):** detecção multiplataforma (Windows/Linux/macOS, NVIDIA, AMD ROCm, Apple Silicon Metal, CPU), classificação determinística **Tiers 0–3** em linguagem humana e técnica, integração Ollama local (health check, pull com progresso, smoke test e degradação graciosa).
- **Data Lakehouse Local (`core/data`):** camadas **Bronze → Silver → Gold** em **Parquet (PyArrow/Zstd) + DuckDB**, com conectores HTTPS seguros para **Football-Data.co.uk** (BR/ES/EN + odds 1X2), **football-data.org v4** (`BSA`/`PL`/`PD`) e **StatsBomb Open Data** (eventos/xG).
- **Motor Estatístico & Matemático (`core/modeling`):**
  - **Dixon-Coles Dinâmico** (MLE com decaimento exponencial e correção $\tau$);
  - **Modelo Hierárquico Bayesiano + State-Space** (filtro sequencial com intervalos de credibilidade 95%);
  - **Simulador de Campeonatos** com **Quasi-Monte Carlo (Sobol) + Variáveis Antitéticas + Convolução Exata** e cenários **What-If**;
  - **Walk-Forward Backtest** sem vazamento temporal (RPS, Brier, Log-Loss, ECE/Calibração);
  - **+EV & Critério de Kelly Fracionado** + **Similaridade de Times (PCA via SVD + Cosseno)**.
- **Produto 1 Híbrido (`products/tactical_video` + `core/video`):** arquitetura anti-alucinação em 3 camadas — Camada 1 CV local progressiva (**ByteTrackLite + K-Means de uniformes + Homografia 2D DLT 105m×68m**), Camada 2 analítica determinística em Python e Camada 3 LLM via *Tool Use* (**Ollama Local / Gemini BYOK / OpenAI BYOK**) com revisão humana obrigatória.
- **Gateway FastAPI + SPA React/Tailwind/ECharts (`api/` + `ui/`):** painel web local unificando Onboarding & Segurança, BI Quantitativo & Simulador, Análise Tática Híbrida e Playground Estatístico.

## Início Rápido

- **Linux / WSL:** `./iniciar.sh --serve` (ou `./iniciar.sh` para diagnóstico no terminal)
- **macOS:** `./iniciar.command --serve`
- **Windows:** `iniciar.bat --serve`

### Desenvolvimento, Build da UI e Testes

```bash
# Backend + Testes (30/30)
uv venv .venv
uv pip install --python .venv/bin/python duckdb pyarrow numpy scipy fastapi uvicorn httpx python-multipart pytest
.venv/bin/pytest -v

# Frontend SPA (React + TypeScript + Tailwind + Apache ECharts)
cd ui && npm install && npm run build
```

Documentação técnica detalhada em [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap — 100% Concluído

- [x] **Fase 1:** Reestruturação limpa (`src/`, `tests/`), `core/security`, `core/hardware`, `core/onboarding`, `models/catalog.json` e lançadores de 1 clique.
- [x] **Fase 2:** Data Lakehouse Local (`core/data` — Parquet + DuckDB + BR/ES/EN + StatsBomb).
- [x] **Fase 3:** Motor Estatístico & Matemático (`core/modeling`).
- [x] **Fase 4:** Produto 1 Híbrido (`products/tactical_video` + `AIProvider` Local/Gemini/OpenAI + Camada 2 Determinística + Tool Use).
- [x] **Fase 5:** Gateway FastAPI + SPA React/Tailwind/ECharts com os 3 produtos e Onboarding Autônomo.
- [x] **Fase 6:** CV Local Avançada (ByteTrack + Clustering de Uniformes + Homografia 2D) + documentação final de portfólio.
