import { useEffect, useState } from "react";
import { ApiError, apiRequest } from "./api";
import { EChartBox } from "./components/EChartBox";

type TabId = "onboarding" | "bi" | "tactical" | "playground";

interface StandingsRow {
  position: number;
  team: string;
  played: number;
  wins: number;
  draws: number;
  losses: number;
  goal_diff: number;
  points: number;
  ppg: number;
}

const SAMPLE_SHOTS = [
  { event_id: "sb-1", team: "Flamengo", player: "Pedro", minute: 18, x: 111.0, y: 39.0, statsbomb_xg: 0.42, is_goal: true, outcome: "Goal" },
  { event_id: "sb-2", team: "Flamengo", player: "Arrascaeta", minute: 41, x: 103.5, y: 34.0, statsbomb_xg: 0.14, is_goal: false, outcome: "Saved" },
  { event_id: "sb-3", team: "Palmeiras", player: "Estevao", minute: 62, x: 109.0, y: 44.0, statsbomb_xg: 0.31, is_goal: false, outcome: "Saved" },
];

export default function App() {
  const [tab, setTab] = useState<TabId>("bi");
  const [showTech, setShowTech] = useState(false);

  // Onboarding & Security state
  const [plan, setPlan] = useState<Record<string, any> | null>(null);
  const [vault, setVault] = useState<Record<string, any> | null>(null);
  const [vaultProvider, setVaultProvider] = useState("gemini");
  const [vaultKey, setVaultKey] = useState("");
  const [vaultMsg, setVaultMsg] = useState("");

  // Quant BI state
  const [league, setLeague] = useState<"BRA" | "ENG" | "ESP">("BRA");
  const [standingsData, setStandingsData] = useState<Record<string, any> | null>(null);
  const [homeTeam, setHomeTeam] = useState("");
  const [awayTeam, setAwayTeam] = useState("");
  const [prediction, setPrediction] = useState<Record<string, any> | null>(null);
  const [simulation, setSimulation] = useState<Record<string, any> | null>(null);
  const [similarity, setSimilarity] = useState<Record<string, any> | null>(null);
  const [backtest, setBacktest] = useState<Record<string, any> | null>(null);

  // Tactical Analyst state
  const [tacticalQuestion, setTacticalQuestion] = useState("Analise a qualidade das finalizações e grandes chances criadas.");
  const [tacticalProvider, setTacticalProvider] = useState("deterministic");
  const [tacticalResult, setTacticalResult] = useState<Record<string, any> | null>(null);
  const [privacyPrompt, setPrivacyPrompt] = useState<Record<string, any> | null>(null);

  // Playground state
  const [lamH, setLamH] = useState(1.65);
  const [lamA, setLamA] = useState(1.1);
  const [rho, setRho] = useState(-0.05);
  const [sandbox, setSandbox] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    apiRequest<Record<string, any>>("/api/onboarding/plan").then(setPlan).catch(() => {});
    apiRequest<Record<string, any>>("/api/security/vault").then(setVault).catch(() => {});
  }, []);

  useEffect(() => {
    apiRequest<Record<string, any>>(`/api/bi/standings/${league}`).then((data) => {
      setStandingsData(data);
      const teams: StandingsRow[] = data.standings ?? [];
      if (teams.length >= 2) {
        setHomeTeam(teams[0].team);
        setAwayTeam(teams[1].team);
      }
    }).catch(() => {});
    apiRequest<Record<string, any>>(`/api/bi/similarity/${league}`).then(setSimilarity).catch(() => {});
    apiRequest<Record<string, any>>(`/api/bi/backtest/${league}`).then(setBacktest).catch(() => {});
    apiRequest<Record<string, any>>("/api/bi/simulate", {
      method: "POST",
      body: JSON.stringify({ league, n_simulations: 1024 }),
    }).then(setSimulation).catch(() => {});
  }, [league]);

  useEffect(() => {
    if (!homeTeam || !awayTeam || homeTeam === awayTeam) return;
    apiRequest<Record<string, any>>("/api/bi/predict", {
      method: "POST",
      body: JSON.stringify({ league, home_team: homeTeam, away_team: awayTeam }),
    }).then(setPrediction).catch(() => {});
  }, [league, homeTeam, awayTeam]);

  useEffect(() => {
    apiRequest<Record<string, any>>("/api/playground/poisson", {
      method: "POST",
      body: JSON.stringify({ lambda_home: lamH, lambda_away: lamA, rho }),
    }).then(setSandbox).catch(() => {});
  }, [lamH, lamA, rho]);

  async function runTactical(confirmEgress = false) {
    setPrivacyPrompt(null);
    try {
      const res = await apiRequest<Record<string, any>>("/api/tactical/analyze", {
        method: "POST",
        body: JSON.stringify({
          question: tacticalQuestion,
          provider: tacticalProvider,
          user_confirmed_egress: confirmEgress,
          shot_events: SAMPLE_SHOTS,
        }),
      });
      setTacticalResult(res);
    } catch (err) {
      if (err instanceof ApiError && err.status === 428) {
        setPrivacyPrompt((err.detail as Record<string, any>)?.decision ?? null);
      }
    }
  }

  async function saveVaultKey() {
    setVaultMsg("");
    try {
      const updated = await apiRequest<Record<string, any>>("/api/security/vault", {
        method: "POST",
        body: JSON.stringify({ provider: vaultProvider, api_key: vaultKey }),
      });
      setVault(updated);
      setVaultKey("");
      setVaultMsg("Chave salva com segurança no cofre.");
    } catch (err) {
      setVaultMsg(err instanceof Error ? err.message : "Erro ao salvar chave.");
    }
  }

  async function forgetVaultKey(provider: string) {
    const res = await apiRequest<Record<string, any>>(`/api/security/vault/${provider}`, {
      method: "DELETE",
    });
    setVault(res.vault);
    setVaultMsg(`Chave ${provider} removida.`);
  }

  const pcaPoints: Array<{ team: string; pc1: number; pc2: number }> = similarity?.pca?.points ?? [];
  const pcaOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "item" as const, formatter: (p: any) => `${p.data[2]} (PC1: ${p.data[0]}, PC2: ${p.data[1]})` },
    xAxis: { name: "PC1", type: "value" as const },
    yAxis: { name: "PC2", type: "value" as const },
    series: [
      {
        type: "scatter" as const,
        symbolSize: 12,
        data: pcaPoints.map((pt) => [pt.pc1, pt.pc2, pt.team]),
      },
    ],
  };

  const sandboxOption = {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" as const },
    legend: { data: ["Mandante", "Visitante"] },
    xAxis: { type: "category" as const, data: ["0", "1", "2", "3", "4", "5", "6", "7", "8"] },
    yAxis: { type: "value" as const, name: "Prob." },
    series: [
      { name: "Mandante", type: "bar" as const, data: sandbox?.home_goal_dist ?? [] },
      { name: "Visitante", type: "bar" as const, data: sandbox?.away_goal_dist ?? [] },
    ],
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 px-6 py-4">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-emerald-400">
              Football Intelligence Hub
            </h1>
            <p className="text-xs text-slate-400">
              100% Local-First (127.0.0.1) • Zero Telemetria • Anti-Alucinação em 3 Camadas
            </p>
          </div>
          <nav className="flex flex-wrap gap-2">
            {(
              [
                ["bi", "BI Quantitativo & Simulador"],
                ["tactical", "Análise Tática (Produto 1)"],
                ["playground", "Playground Estatístico"],
                ["onboarding", "Onboarding & Segurança"],
              ] as [TabId, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                  tab === id
                    ? "bg-emerald-500 text-slate-950"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 p-6">
        {tab === "bi" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900 p-4">
              <div className="flex gap-2">
                {(["BRA", "ENG", "ESP"] as const).map((code) => (
                  <button
                    key={code}
                    onClick={() => setLeague(code)}
                    className={`rounded-md px-3 py-1.5 text-sm font-semibold ${
                      league === code ? "bg-emerald-500 text-slate-950" : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {code === "BRA" ? "Brasileirão" : code === "ENG" ? "Premier League" : "La Liga"}
                  </button>
                ))}
              </div>
              {backtest && (
                <div className="flex flex-wrap gap-4 text-xs text-slate-300">
                  <span>Walk-Forward RPS: <strong className="text-emerald-400">{backtest.mean_rps}</strong></span>
                  <span>Brier: <strong>{backtest.mean_brier}</strong></span>
                  <span>Log-Loss: <strong>{backtest.mean_log_loss}</strong></span>
                  <span>ECE Calibração: <strong>{backtest.calibration_ece}</strong></span>
                </div>
              )}
            </div>

            <div className="grid gap-6 lg:grid-cols-2">
              <section className="rounded-xl border border-slate-800 bg-slate-900 p-4">
                <h2 className="mb-3 text-base font-semibold">Classificação & Simulador QMC Sobol</h2>
                <div className="max-h-96 overflow-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2">#</th>
                        <th>Clube</th>
                        <th>Pts</th>
                        <th>E[Pts]</th>
                        <th>Título</th>
                        <th>G4</th>
                        <th>Z4</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(simulation?.standings_forecast ?? []).map((row: any, idx: number) => (
                        <tr key={row.team} className="border-b border-slate-800/60">
                          <td className="py-1.5 text-slate-400">{idx + 1}</td>
                          <td className="font-medium">{row.team}</td>
                          <td>{row.current_points}</td>
                          <td className="text-emerald-400">{row.expected_points}</td>
                          <td>{(row.title_prob * 100).toFixed(1)}%</td>
                          <td>{(row.top_k_prob * 100).toFixed(1)}%</td>
                          <td className="text-rose-400">{(row.relegation_prob * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-4">
                <h2 className="text-base font-semibold">Previsão de Confronto (Dixon-Coles vs. Bayesiano)</h2>
                <div className="grid grid-cols-2 gap-3">
                  <select
                    value={homeTeam}
                    onChange={(e) => setHomeTeam(e.target.value)}
                    className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
                  >
                    {(standingsData?.standings ?? []).map((r: StandingsRow) => (
                      <option key={r.team} value={r.team}>{r.team}</option>
                    ))}
                  </select>
                  <select
                    value={awayTeam}
                    onChange={(e) => setAwayTeam(e.target.value)}
                    className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
                  >
                    {(standingsData?.standings ?? []).map((r: StandingsRow) => (
                      <option key={r.team} value={r.team}>{r.team}</option>
                    ))}
                  </select>
                </div>
                {prediction && (
                  <div className="grid grid-cols-3 gap-3 text-center">
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-xs text-slate-400">Mandante (1)</div>
                      <div className="text-lg font-bold text-emerald-400">
                        {(prediction.dixon_coles.prob_home * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-400">λ = {prediction.dixon_coles.lambda_home}</div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-xs text-slate-400">Empate (X)</div>
                      <div className="text-lg font-bold text-amber-300">
                        {(prediction.dixon_coles.prob_draw * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-400">Placar: {prediction.dixon_coles.most_likely_score}</div>
                    </div>
                    <div className="rounded-lg bg-slate-950 p-3">
                      <div className="text-xs text-slate-400">Visitante (2)</div>
                      <div className="text-lg font-bold text-sky-400">
                        {(prediction.dixon_coles.prob_away * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-400">λ = {prediction.dixon_coles.lambda_away}</div>
                    </div>
                  </div>
                )}
                <div>
                  <h3 className="mb-1 text-sm font-medium text-slate-300">Similaridade de Times (PCA)</h3>
                  <EChartBox option={pcaOption} height={220} />
                </div>
              </section>
            </div>
          </div>
        )}

        {tab === "tactical" && (
          <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold">Análise Tática Híbrida (3 Camadas Anti-Alucinação)</h2>
              <span className="rounded-full bg-amber-500/20 px-3 py-1 text-xs text-amber-300">
                Revisão humana obrigatória
              </span>
            </div>
            <div className="grid gap-3 md:grid-cols-4">
              <input
                value={tacticalQuestion}
                onChange={(e) => setTacticalQuestion(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm md:col-span-3"
              />
              <select
                value={tacticalProvider}
                onChange={(e) => setTacticalProvider(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
              >
                <option value="deterministic">Camada 2 Determinística (Offline)</option>
                <option value="ollama">Ollama Local (127.0.0.1)</option>
                <option value="gemini">Google Gemini (BYOK + Privacy Gate)</option>
                <option value="openai">OpenAI (BYOK + Privacy Gate)</option>
              </select>
            </div>
            <button
              onClick={() => runTactical(false)}
              className="rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-emerald-400"
            >
              Executar Análise Tática
            </button>

            {privacyPrompt && (
              <div className="rounded-lg border border-amber-500/50 bg-amber-950/40 p-4 text-sm">
                <p className="font-semibold text-amber-300">Privacy Gate — Confirmação Explícita Obrigatória</p>
                <p className="mt-1 text-slate-200">{privacyPrompt.disclosure?.human_summary}</p>
                <div className="mt-3 flex gap-2">
                  <button
                    onClick={() => runTactical(true)}
                    className="rounded-md bg-amber-400 px-3 py-1.5 text-xs font-semibold text-slate-950"
                  >
                    Autorizar este envio
                  </button>
                  <button
                    onClick={() => setPrivacyPrompt(null)}
                    className="rounded-md bg-slate-800 px-3 py-1.5 text-xs text-slate-200"
                  >
                    Cancelar (ficar 100% local)
                  </button>
                </div>
              </div>
            )}

            {tacticalResult && (
              <pre className="whitespace-pre-wrap rounded-lg bg-slate-950 p-4 text-xs text-slate-200">
                {tacticalResult.narrative}
              </pre>
            )}
          </section>
        )}

        {tab === "playground" && (
          <section className="grid gap-6 rounded-xl border border-slate-800 bg-slate-900 p-5 lg:grid-cols-2">
            <div className="space-y-4">
              <h2 className="text-base font-semibold">Playground Poisson / Dixon-Coles</h2>
              <label className="block text-xs text-slate-300">
                Gols Esperados Mandante (λH = {lamH.toFixed(2)})
                <input type="range" min={0.2} max={4.0} step={0.05} value={lamH} onChange={(e) => setLamH(Number(e.target.value))} className="w-full" />
              </label>
              <label className="block text-xs text-slate-300">
                Gols Esperados Visitante (λA = {lamA.toFixed(2)})
                <input type="range" min={0.2} max={4.0} step={0.05} value={lamA} onChange={(e) => setLamA(Number(e.target.value))} className="w-full" />
              </label>
              <label className="block text-xs text-slate-300">
                Correlação Dixon-Coles (ρ = {rho.toFixed(2)})
                <input type="range" min={-0.18} max={0.18} step={0.01} value={rho} onChange={(e) => setRho(Number(e.target.value))} className="w-full" />
              </label>
              {sandbox?.prediction && (
                <div className="grid grid-cols-3 gap-2 text-center text-xs">
                  <div className="rounded bg-slate-950 p-2">1: <strong>{(sandbox.prediction.prob_home * 100).toFixed(1)}%</strong></div>
                  <div className="rounded bg-slate-950 p-2">X: <strong>{(sandbox.prediction.prob_draw * 100).toFixed(1)}%</strong></div>
                  <div className="rounded bg-slate-950 p-2">2: <strong>{(sandbox.prediction.prob_away * 100).toFixed(1)}%</strong></div>
                </div>
              )}
            </div>
            <div>
              <EChartBox option={sandboxOption} height={280} />
            </div>
          </section>
        )}

        {tab === "onboarding" && (
          <div className="grid gap-6 lg:grid-cols-2">
            <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold">Diagnóstico do Computador</h2>
                <button
                  onClick={() => setShowTech((v) => !v)}
                  className="rounded bg-slate-800 px-2.5 py-1 text-xs text-slate-300"
                >
                  {showTech ? "Ocultar detalhes técnicos" : "Modo Recrutador / Técnico"}
                </button>
              </div>
              {plan && (
                <>
                  <div className="rounded-lg bg-emerald-500/10 p-3 text-sm text-emerald-300">
                    <strong>{plan.assessment.label_human}</strong> (Tier {plan.assessment.tier})
                  </div>
                  <p className="text-sm text-slate-300">{plan.assessment.summary_human}</p>
                  <ul className="list-disc space-y-1 pl-5 text-xs text-slate-300">
                    {(plan.human_next_steps ?? []).map((s: string) => (
                      <li key={s}>{s}</li>
                    ))}
                  </ul>
                  {showTech && (
                    <pre className="overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-300">
                      {JSON.stringify(plan.assessment.technical_details, null, 2)}
                    </pre>
                  )}
                </>
              )}
            </section>

            <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5">
              <h2 className="text-base font-semibold">Cofre BYOK (Chaves Nunca Gravadas em Texto Puro)</h2>
              {vault && (
                <p className="text-xs text-slate-400">
                  Backend ativo: <strong className="text-emerald-400">{vault.backend}</strong>
                </p>
              )}
              <div className="flex gap-2">
                <select
                  value={vaultProvider}
                  onChange={(e) => setVaultProvider(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
                >
                  <option value="gemini">Gemini</option>
                  <option value="openai">OpenAI</option>
                  <option value="football_data_org">football-data.org</option>
                </select>
                <input
                  type="password"
                  placeholder="Cole sua chave API..."
                  value={vaultKey}
                  onChange={(e) => setVaultKey(e.target.value)}
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
                />
                <button
                  onClick={saveVaultKey}
                  className="rounded-lg bg-emerald-500 px-3 py-2 text-xs font-semibold text-slate-950"
                >
                  Salvar
                </button>
              </div>
              {vaultMsg && <p className="text-xs text-emerald-400">{vaultMsg}</p>}
              <div className="space-y-1">
                {(vault?.configured_providers ?? []).map((p: string) => (
                  <div key={p} className="flex items-center justify-between rounded bg-slate-950 px-3 py-1.5 text-xs">
                    <span>{p}</span>
                    <button onClick={() => forgetVaultKey(p)} className="text-rose-400 hover:underline">
                      Esquecer chave
                    </button>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
