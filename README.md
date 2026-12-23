# Football Intelligence Hub

Plataforma **local-first** de inteligência, estatística quantitativa e análise tática de futebol — projetada para funcionar 100% na máquina do usuário (`127.0.0.1`), sem telemetria e com arquitetura modular de nível de produção.

## Pilares de Arquitetura

- **Local-First & Zero SaaS:** execução integral em `127.0.0.1`, sem envio automático de dados ou vídeos.
- **Segurança & Privacidade by Design (`core/security`):**
  - Token efêmero local anti-CSRF com validação de `Origin` em loopback;
  - Cofre BYOK (`SecretVault`) com `keyring` nativo do SO + fallback volátil somente em memória (nunca grava chaves em texto puro);
  - *Privacy Gate* explícito antes de qualquer chamada externa, com bloqueio absoluto de envio de vídeo bruto;
  - Sanitização estrita de caminhos (`Path.resolve()`), integridade SHA-256, permissões `0700`/`0600` e política de retenção automática.
- **Onboarding Autônomo (`core/hardware` + `core/onboarding` + `models/catalog.json`):**
  - Detecção multiplataforma (Windows/Linux/macOS, NVIDIA, AMD ROCm, Apple Silicon Metal e CPU-only);
  - Classificação determinística em **Tiers 0–3** com diagnóstico em linguagem humana + detalhes técnicos;
  - Integração local com Ollama (health check, pull com progresso, smoke test e degradação graciosa).
- **Data Lakehouse Local (`core/data`):**
  - Camadas **Bronze → Silver → Gold** em **Parquet (PyArrow/Zstd) + DuckDB**;
  - Conectores seguros com allowlist HTTPS para **Football-Data.co.uk** (BR/ES/EN + odds 1X2), **football-data.org v4** (`BSA`/`PL`/`PD`) e **StatsBomb Open Data** (eventos/xG).
- **Motor Estatístico & Matemático (`core/modeling`):**
  - **Dixon-Coles Dinâmico** (MLE com decaimento temporal exponencial e ajuste $\tau$ de placares baixos);
  - **Modelo Hierárquico Bayesiano + State-Space** (filtro sequencial com incerteza posterior e intervalos de credibilidade 95%);
  - **Simulador de Campeonatos** com **Quasi-Monte Carlo (Sobol) + Variáveis Antitéticas + Convolução Exata** e cenários **What-If**;
  - **Walk-Forward Backtest** cronológico sem vazamento temporal (RPS, Brier, Log-Loss, ECE/Calibração);
  - **+EV & Critério de Kelly Fracionado** com teto de risco e aviso analítico;
  - **Similaridade de Times (PCA via SVD + Cosseno)**.

## Início Rápido

- **Linux / WSL:** `./iniciar.sh`
- **macOS:** duplo clique em `iniciar.command`
- **Windows:** duplo clique em `iniciar.bat`

### Desenvolvimento e Testes

```bash
uv venv .venv
uv pip install --python .venv/bin/python duckdb pyarrow numpy scipy pytest
.venv/bin/pytest -v
```

## Roadmap

- [x] **Fase 1:** Estrutura limpa (`src/`, `tests/`), `core/security`, `core/hardware`, `core/onboarding`, `models/catalog.json` e lançadores de 1 clique.
- [x] **Fase 2:** Data Lakehouse Local (`core/data` — Parquet + DuckDB + BR/ES/EN + StatsBomb).
- [x] **Fase 3:** Motor Estatístico & Matemático (`core/modeling`).
- [ ] **Fase 4:** Produto 1 Híbrido (`products/tactical_video` + `AIProvider` Local/Gemini/OpenAI + Camada 2 Determinística + Tool Use).
- [ ] **Fase 5:** Gateway FastAPI + SPA React/Tailwind/ECharts com os 3 produtos e Onboarding Autônomo.
- [ ] **Fase 6:** CV Local Avançada (YOLO + ByteTrack + Homografia 2D) para GPUs Tiers 1–3.
