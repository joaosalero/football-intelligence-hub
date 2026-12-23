# Football Intelligence Hub — Architecture & Engineering Notes

## 1. System Overview

```mermaid
flowchart LR
    UI["React + Tailwind + ECharts SPA"] -->|X-Football-Hub-Token + 127.0.0.1| API["FastAPI Local Gateway"]
    API --> SEC["core/security (CSRF, Vault, Privacy Gate, Retention)"]
    API --> ONB["core/hardware + core/onboarding + models/catalog.json"]
    API --> P1["products/tactical_video (3-Layer Anti-Hallucination)"]
    API --> P2["products/quant_bi"]
    API --> P3["products/playground"]
    P2 --> DATA["core/data (Bronze -> Silver -> Gold Parquet + DuckDB)"]
    P2 --> MOD["core/modeling (Dixon-Coles, Bayesian State-Space, QMC Sobol, Backtest, Kelly, PCA)"]
    P1 --> CV["core/video (ByteTrackLite + K-Means + DLT 2D Homography)"]
    P1 -->|Local 127.0.0.1| OLL["Ollama Local"]
    P1 -->|Explicit Privacy Gate| CLOUD["BYOK Gemini / OpenAI"]
```

## 2. Anti-Hallucination 3-Layer Decoupling (Product 1)
1. **Layer 1 (`core/video`):** Progressive local CV adapting to `HardwareTier` (Tier 0 qualitative sampling; Tiers 1–3 `ByteTrackLite` multi-object tracking + deterministic K-Means jersey clustering + 4-point DLT SVD homography onto `105m x 68m` FIFA pitch coordinates).
2. **Layer 2 (`products/tactical_video/deterministic_analytics.py`):** Pure Python/NumPy deterministic aggregation over StatsBomb Open Data or 2D CV tracks (xG, big chances, line height, compactness, final-third presence).
3. **Layer 3 (`products/tactical_video/tactical_analyst.py`):** Tool-Use / Function-Calling synthesis over Ollama (local), Gemini (BYOK), or OpenAI (BYOK). Every output enforces `human_review_required = True` and degrades gracefully to deterministic Layer 2 when offline.

## 3. Security & Privacy Controls (`core/security`)
- **Loopback-only binding:** FastAPI runs exclusively on `127.0.0.1`, with an ephemeral per-process anti-CSRF token injected into the served HTML shell and validated alongside `Origin` on every `/api/*` endpoint.
- **BYOK SecretVault:** Uses native OS keyring with a volatile memory-only fallback — plaintext API keys are never persisted to disk.
- **Explicit Privacy Gate:** External AI requests return HTTP `428 Precondition Required` with full `PrivacyDisclosure` until the user explicitly confirms; raw video egress is unconditionally blocked.
- **Data Ingestion Hygiene:** External connectors enforce an HTTPS host allowlist, bounded download sizes, SHA-256 Bronze lineage, atomic Parquet writes, and `0700`/`0600` POSIX permissions.
