# Football Intelligence Hub

<p align="center">
  <strong>🌐 Idioma / Language:</strong>
  <a href="README.md">🇬🇧 English</a> ·
  <a href="README.pt-BR.md">🇧🇷 Português (Brasil)</a> ·
  <a href="README.es.md"><strong>🇪🇸 Español</strong></a>
</p>

Plataforma **local-first** de inteligencia, estadística cuantitativa y análisis táctico de fútbol — diseñada tanto para **aficionados al fútbol** (inicio con 1 clic, sin terminal) como para **reclutadores técnicos** (Ingeniería de Software, Ingeniería de Datos, Ciencia de Datos e IA Aplicada).

## Arquitectura y Módulos Principales

- **Seguridad y Privacidad por Diseño (`core/security`):**
  - Gateway FastAPI exclusivamente en `127.0.0.1` con token efímero anti-CSRF, validación estricta del encabezado `Host` (protección anti-DNS Rebinding) y cabeceras HTTP de seguridad (CSP, `X-Frame-Options: DENY`, `Cache-Control: no-store`);
  - Bóveda BYOK (`SecretVault`) con `keyring` nativo del sistema operativo y respaldo volátil solo en memoria (las claves nunca se guardan en texto plano);
  - **Privacy Gate** explícito (HTTP `428` antes de cualquier llamada externa de IA; el video original nunca sale del equipo);
  - Sanitización estricta de rutas (`Path.resolve()`), verificación SHA-256, bloqueo de SSRF mediante redirecciones, permisos POSIX `0700`/`0600` y limpieza automática de archivos temporales.
- **Onboarding Autónomo (`core/hardware` + `core/onboarding` + `models/catalog.json`):**
  - Detección multiplataforma (Windows/Linux/macOS, NVIDIA, AMD ROCm, Apple Silicon Metal y CPU);
  - Clasificación determinista en **Tiers 0–3** con diagnóstico en lenguaje humano y detalles técnicos opcionales;
  - Integración local con Ollama (comprobación de estado, descarga con progreso, smoke test y degradación elegante).
- **Data Lakehouse Local (`core/data`):**
  - Capas **Bronze → Silver → Gold** sobre **Parquet (PyArrow/Zstd) + DuckDB**;
  - Conectores HTTPS con lista blanca estricta para **Football-Data.co.uk** (Brasil, Inglaterra y España + cuotas 1X2), **football-data.org v4** (`BSA`/`PL`/`PD`) y **StatsBomb Open Data** (eventos y xG).
- **Motor Estadístico y Matemático (`core/modeling`):**
  - **Dixon-Coles Dinámico** (MLE con decaimiento temporal exponencial y ajuste $\tau$ para marcadores bajos);
  - **Modelo Jerárquico Bayesiano + State-Space** (filtro secuencial Poisson-Laplace con intervalos de credibilidad del 95%);
  - **Simulador de Ligas** con **Quasi-Monte Carlo (Sobol) + Variables Antitéticas + Convolución Exacta** y escenarios **What-If**;
  - **Walk-Forward Backtest** cronológico sin fuga temporal (RPS, Brier Score, Log-Loss, calibración ECE);
  - **+EV y Criterio de Kelly Fraccionado** + **Similitud de Equipos (PCA vía SVD + Similitud Coseno)**.
- **Análisis Táctico Híbrido (`products/tactical_video` + `core/video`):**
  - Arquitectura anti-alucinación en 3 capas: Capa 1 visión por computador local progresiva (**ByteTrackLite + K-Means de camisetas + Homografía 2D DLT sobre campo FIFA 105m×68m**), Capa 2 analítica determinista en Python y Capa 3 síntesis mediante *Tool Use* (**Ollama Local / Gemini BYOK / OpenAI BYOK**) con revisión humana obligatoria.
- **Interfaz Web Local (`api/` + `ui/`):**
  - React 19 + TypeScript + Tailwind CSS v4 + Apache ECharts servido directamente por FastAPI en `127.0.0.1:8765`.

## Inicio Rápido

- **Linux / WSL:** `./iniciar.sh --serve` (o `./iniciar.sh` para diagnóstico en terminal)
- **macOS:** `./iniciar.command --serve`
- **Windows:** `iniciar.bat --serve`

### Desarrollo, Compilación UI y Pruebas

```bash
# Backend + Suite de Pruebas de Seguridad y Estadística (35/35)
uv venv .venv
uv pip install --python .venv/bin/python duckdb pyarrow numpy scipy fastapi uvicorn httpx python-multipart pytest
.venv/bin/pytest -v

# Frontend SPA (React + TypeScript + Tailwind + Apache ECharts)
cd ui && npm install && npm run build
```

Documentación técnica detallada: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Hoja de Ruta — 100% Completada

- [x] **Fase 1:** Estructura limpia (`src/`, `tests/`), `core/security`, `core/hardware`, `core/onboarding`, `models/catalog.json` y lanzadores de 1 clic.
- [x] **Fase 2:** Data Lakehouse Local (`core/data` — Parquet + DuckDB + BR/ES/EN + StatsBomb).
- [x] **Fase 3:** Motor Estadístico y Matemático (`core/modeling`).
- [x] **Fase 4:** Producto 1 Híbrido (`products/tactical_video` + Ollama/Gemini/OpenAI + Capa 2 Determinista + Tool Use).
- [x] **Fase 5:** Gateway FastAPI + SPA React/Tailwind/ECharts con los 3 productos y Onboarding Autónomo.
- [x] **Fase 6:** Visión por Computador Local (`ByteTrackLite` + Clustering de Camisetas + Homografía 2D), Hardening de Pentest y Documentación de Portafolio.
