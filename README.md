# Football Intelligence Hub

<p align="center">
  <strong>🌐 Language / Idioma:</strong>
  <a href="README.md"><strong>🇬🇧 English</strong></a> ·
  <a href="README.pt-BR.md">🇧🇷 Português (Brasil)</a> ·
  <a href="README.es.md">🇪🇸 Español</a>
</p>

A **local-first** football intelligence, quantitative analytics, and tactical analysis platform — designed both for **everyday football fans** (one-click launch, no terminal required) and **technical recruiters** (Software Engineering, Data Engineering, Data Science, and Applied AI).

## Core Architecture & Features

- **Security & Privacy by Design (`core/security`):**
  - Loopback-only FastAPI gateway (`127.0.0.1`) with ephemeral anti-CSRF tokens, strict `Host` header validation (anti-DNS rebinding), and full HTTP security headers (CSP, `X-Frame-Options: DENY`, `Cache-Control: no-store`);
  - BYOK `SecretVault` backed by native OS keyring with volatile memory-only fallback (plaintext keys are never written to disk);
  - Explicit **Privacy Gate** (HTTP `428` confirmation before any external AI API call; raw video files never leave the machine);
  - Strict path sanitization (`Path.resolve()`), SHA-256 verification, anti-SSRF redirect guards, POSIX `0700`/`0600` permissions, and automatic media retention cleanup.
- **Autonomous Hardware Onboarding (`core/hardware` + `core/onboarding` + `models/catalog.json`):**
  - Cross-platform detection (Windows/Linux/macOS, NVIDIA, AMD ROCm, Apple Silicon Metal, CPU-only);
  - Deterministic **Tier 0–3** classification with plain-language explanations and optional technical diagnostics;
  - Local Ollama integration (health check, streaming pull progress, smoke test, and graceful degradation).
- **Local Data Lakehouse (`core/data`):**
  - **Bronze → Silver → Gold** layers powered by **Parquet (PyArrow/Zstd) + DuckDB**;
  - Allowlisted HTTPS connectors for **Football-Data.co.uk** (Brazil, England, Spain + 1X2 odds), **football-data.org v4** (`BSA`/`PL`/`PD`), and **StatsBomb Open Data** (shots & xG).
- **Statistical & Mathematical Engine (`core/modeling`):**
  - **Dynamic Dixon-Coles** (time-decayed MLE with low-score correlation $\tau$);
  - **Hierarchical Bayesian State-Space Model** (sequential Poisson-Laplace filtering with 95% credible intervals);
  - **Championship Simulator** using **Quasi-Monte Carlo (Sobol) + Antithetic Variates + Exact Discrete Convolution** and **What-If** scenarios;
  - **Walk-Forward Backtest** with zero temporal leakage (RPS, Brier Score, Log-Loss, ECE calibration);
  - **+EV & Fractional Kelly Criterion** + **Team Similarity (PCA via SVD + Cosine Similarity)**.
- **Hybrid Tactical Video Analysis (`products/tactical_video` + `core/video`):**
  - 3-layer anti-hallucination architecture: Layer 1 tier-progressive local CV (**ByteTrackLite + K-Means jersey clustering + 2D DLT Homography onto 105m×68m FIFA pitch**), Layer 2 deterministic Python analytics, and Layer 3 Tool-Use LLM synthesis (**Local Ollama / Gemini BYOK / OpenAI BYOK**) with mandatory human review.
- **Local Web SPA (`api/` + `ui/`):**
  - React 19 + TypeScript + Tailwind CSS v4 + Apache ECharts served directly by FastAPI on `127.0.0.1:8765`.

## Quickstart

- **Linux / WSL:** `./iniciar.sh --serve` (or `./iniciar.sh` for CLI diagnostics)
- **macOS:** `./iniciar.command --serve`
- **Windows:** `iniciar.bat --serve`

### Development, UI Build & Tests

```bash
# Backend + Security & Statistical Test Suite (35/35)
uv venv .venv
uv pip install --python .venv/bin/python duckdb pyarrow numpy scipy fastapi uvicorn httpx python-multipart pytest
.venv/bin/pytest -v

# Frontend SPA (React + TypeScript + Tailwind + Apache ECharts)
cd ui && npm install && npm run build
```

Detailed technical architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap — 100% Complete

- [x] **Phase 1:** Clean repository layout (`src/`, `tests/`), `core/security`, `core/hardware`, `core/onboarding`, `models/catalog.json`, and one-click launchers.
- [x] **Phase 2:** Local Data Lakehouse (`core/data` — Parquet + DuckDB + BR/ES/EN + StatsBomb).
- [x] **Phase 3:** Statistical & Mathematical Engine (`core/modeling`).
- [x] **Phase 4:** Hybrid Tactical Analysis (`products/tactical_video` + Ollama/Gemini/OpenAI + Layer 2 Deterministic Analytics + Tool Use).
- [x] **Phase 5:** FastAPI Gateway + React/Tailwind/ECharts SPA across all 3 products & Autonomous Onboarding.
- [x] **Phase 6:** Local CV (`ByteTrackLite` + Jersey Clustering + 2D Homography), Senior Pentest Hardening, and Portfolio Documentation.
