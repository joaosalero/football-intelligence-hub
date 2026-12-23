# Football Intelligence Hub

<p align="center">
  <strong>🌐 Idioma / Language:</strong>
  <a href="README.md">🇬🇧 English</a> ·
  <a href="README.pt-BR.md"><strong>🇧🇷 Português (Brasil)</strong></a> ·
  <a href="README.es.md">🇪🇸 Español</a>
</p>

Plataforma **local-first** de inteligência, estatística quantitativa e análise tática de futebol — pensada tanto para **apaixonados por futebol** (uso com 1 clique, sem terminal) quanto para **recrutadores técnicos** (Engenharia de Software, Engenharia de Dados, Ciência de Dados e IA Aplicada).

## Pilares & Módulos Implementados

- **Segurança & Privacidade by Design (`core/security`):**
  - Gateway FastAPI exclusivamente em `127.0.0.1` com token efêmero anti-CSRF, validação estrita de `Host` (proteção anti-DNS Rebinding) e headers HTTP de segurança (CSP, `X-Frame-Options: DENY`, `Cache-Control: no-store`);
  - Cofre BYOK (`SecretVault`) com `keyring` nativo do SO + fallback volátil somente em memória (chaves nunca são gravadas em texto puro);
  - **Privacy Gate** explícito (HTTP `428` antes de qualquer chamada externa de IA; vídeo bruto nunca sai da máquina);
  - Sanitização estrita de caminhos (`Path.resolve()`), integridade SHA-256, bloqueio de SSRF via redirects, permissões POSIX `0700`/`0600` e retenção automática de mídia.
- **Onboarding Autônomo (`core/hardware` + `core/onboarding` + `models/catalog.json`):**
  - Detecção multiplataforma (Windows/Linux/macOS, NVIDIA, AMD ROCm, Apple Silicon Metal e CPU);
  - Classificação determinística em **Tiers 0–3** em linguagem humana (sem jargão) e modo técnico opcional;
  - Integração local com Ollama (health check, pull com progresso, smoke test e degradação graciosa).
- **Data Lakehouse Local (`core/data`):**
  - Camadas **Bronze → Silver → Gold** em **Parquet (PyArrow/Zstd) + DuckDB**;
  - Conectores HTTPS com allowlist estrita para **Football-Data.co.uk** (Brasil, Inglaterra e Espanha + odds 1X2), **football-data.org v4** (`BSA`/`PL`/`PD`) e **StatsBomb Open Data** (eventos e xG).
- **Motor Estatístico & Matemático (`core/modeling`):**
  - **Dixon-Coles Dinâmico** (MLE com decaimento exponencial temporal e correção $\tau$ para placares baixos);
  - **Modelo Hierárquico Bayesiano + State-Space** (filtro sequencial Poisson-Laplace com intervalos de credibilidade 95%);
  - **Simulador de Campeonatos** com **Quasi-Monte Carlo (Sobol) + Variáveis Antitéticas + Convolução Exata** e cenários **What-If**;
  - **Walk-Forward Backtest** cronológico sem vazamento temporal (RPS, Brier Score, Log-Loss, ECE/Calibração);
  - **+EV & Critério de Kelly Fracionado** + **Similaridade de Times (PCA via SVD + Cosseno)**.
- **Produto 1 Híbrido (`products/tactical_video` + `core/video`):**
  - Arquitetura anti-alucinação em 3 camadas: Camada 1 CV local progressiva (**ByteTrackLite + K-Means de uniformes + Homografia 2D DLT em campo FIFA 105m×68m**), Camada 2 analítica determinística em Python e Camada 3 síntese via *Tool Use* (**Ollama Local / Gemini BYOK / OpenAI BYOK**) com revisão humana obrigatória.
- **Painel Web Local (`api/` + `ui/`):**
  - React 19 + TypeScript + Tailwind CSS v4 + Apache ECharts servido diretamente pelo FastAPI em `127.0.0.1:8765`.

## Início Rápido

- **Linux / WSL:** `./iniciar.sh --serve` (ou `./iniciar.sh` para diagnóstico no terminal)
- **macOS:** `./iniciar.command --serve`
- **Windows:** `iniciar.bat --serve`

### Desenvolvimento, Build da UI e Testes

```bash
# Backend + Testes de Segurança & Estatística (35/35)
uv venv .venv
uv pip install --python .venv/bin/python duckdb pyarrow numpy scipy fastapi uvicorn httpx python-multipart pytest
.venv/bin/pytest -v

# Frontend SPA (React + TypeScript + Tailwind + Apache ECharts)
cd ui && npm install && npm run build
```

Documentação técnica detalhada: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap — 100% Concluído

- [x] **Fase 1:** Reestruturação limpa (`src/`, `tests/`), `core/security`, `core/hardware`, `core/onboarding`, `models/catalog.json` e lançadores de 1 clique.
- [x] **Fase 2:** Data Lakehouse Local (`core/data` — Parquet + DuckDB + BR/ES/EN + StatsBomb).
- [x] **Fase 3:** Motor Estatístico & Matemático (`core/modeling`).
- [x] **Fase 4:** Produto 1 Híbrido (`products/tactical_video` + Ollama/Gemini/OpenAI + Camada 2 Determinística + Tool Use).
- [x] **Fase 5:** Gateway FastAPI + SPA React/Tailwind/ECharts com os 3 produtos e Onboarding Autônomo.
- [x] **Fase 6:** CV Local (`ByteTrackLite` + Clustering de Uniformes + Homografia 2D), Hardening de Pentest e Documentação de Portfólio.
