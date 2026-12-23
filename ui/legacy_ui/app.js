"use strict";

const token = document.querySelector('meta[name="upload-token"]').content;
const $ = (selector) => document.querySelector(selector);
const form = $("#analysis-form");
const fileInput = $("#video");
const dropzone = $("#dropzone");
const prompt = $("#prompt");
let currentJob = "";

function bytes(value) {
  if (!Number.isFinite(value)) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let number = value;
  let index = 0;
  while (number >= 1024 && index < units.length - 1) { number /= 1024; index += 1; }
  return `${number.toFixed(index > 2 ? 2 : 1)} ${units[index]}`;
}

function duration(value) {
  if (!value) return "—";
  const total = Math.round(value);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  return h ? `${h}h ${m}min` : `${m}min`;
}

function setProgress(percent, stage, detail) {
  const safe = Math.max(0, Math.min(100, Number(percent) || 0));
  $("#job-percent").textContent = `${Math.round(safe)}%`;
  $("#progress-fill").style.width = `${safe}%`;
  $("#job-stage").textContent = stage;
  $("#job-detail").textContent = detail;
}

function showJob() {
  $("#empty-state").hidden = true;
  $("#job-view").hidden = false;
}

function selectedMode() {
  return form.querySelector('input[name="analysis_mode"]:checked').value;
}

function buildPrompt() {
  const teams = [$("#home-team").value.trim(), $("#away-team").value.trim()].filter(Boolean);
  const context = [$("#competition").value.trim(), $("#match-context").value.trim()].filter(Boolean);
  const focuses = [...form.querySelectorAll('.chips input:checked')].map((item) => item.value);
  const lines = [prompt.value.trim()];
  if (teams.length) lines.push(`Times informados pelo usuário: ${teams.join(" x ")}.`);
  if (context.length) lines.push(`Contexto informado: ${context.join(" · ")}.`);
  if (focuses.length) lines.push(`Focos solicitados: ${focuses.join("; ")}.`);
  lines.push("Separe observação visual, inferência e incerteza. Cite timestamps e não invente identidades ou eventos invisíveis.");
  return lines.join("\n");
}

async function loadConfig() {
  try {
    const response = await fetch("/config", {headers: {"X-Upload-Token": token}, cache: "no-store"});
    if (!response.ok) throw new Error();
    const config = await response.json();
    $("#system-status").textContent = "Pronto para analisar";
    $("#capacity").textContent = `${bytes(config.free_bytes)} livres · até ${bytes(config.max_upload_bytes)} por vídeo`;
  } catch {
    $("#system-status").textContent = "Serviço indisponível";
    $("#capacity").textContent = "Reabra pelo atalho da área de trabalho";
  }
}

function chooseFile(file) {
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  $("#file-hint").textContent = `${file.name} · ${bytes(file.size)}`;
  $("#metric-file").textContent = bytes(file.size);
}

["dragenter", "dragover"].forEach((event) => dropzone.addEventListener(event, (e) => {
  e.preventDefault(); dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((event) => dropzone.addEventListener(event, (e) => {
  e.preventDefault(); dropzone.classList.remove("drag");
}));
dropzone.addEventListener("drop", (e) => chooseFile(e.dataTransfer.files[0]));
fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
prompt.addEventListener("input", () => { $("#prompt-count").textContent = `${prompt.value.length} / 4000`; });

async function watch(jobId) {
  try {
    const response = await fetch(`/jobs/${jobId}`, {headers: {"X-Upload-Token": token}, cache: "no-store"});
    const job = await response.json();
    if (!response.ok) throw new Error(job.detail || "Falha ao consultar análise.");
    const percent = job.progress || (job.status === "completed" ? 100 : 5);
    setProgress(percent, job.stage || "Processando", "Todo o processamento permanece local.");
    $("#job-badge").textContent = job.status === "completed" ? "Concluída" : job.status === "failed" ? "Atenção" : "Em andamento";
    $("#metric-frames").textContent = job.sampled_frames || job.frames_total || "—";
    $("#metric-duration").textContent = duration(job.duration_seconds);
    if (["queued", "processing"].includes(job.status)) {
      window.setTimeout(() => watch(jobId), 3000);
      return;
    }
    $("#submit").disabled = false;
    $("#submit span").textContent = "Iniciar outra análise";
    $("#result-panel").hidden = false;
    $("#result-disclosure").textContent = job.status === "completed"
      ? `Análise por amostragem · ${job.sampled_frames || 0} frames · RAG técnico ${job.rag_grounding ? "utilizado" : "indisponível"} · revisão humana recomendada`
      : "A análise não foi concluída. O vídeo permanece local e pode ser apagado.";
    $("#result-answer").textContent = job.answer || job.error || "Sem resultado.";
    $("#result-panel").scrollIntoView({behavior: "smooth", block: "start"});
  } catch (error) {
    setProgress(0, "Não foi possível acompanhar", error.message);
    $("#submit").disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  showJob();
  $("#result-panel").hidden = true;
  $("#submit").disabled = true;
  $("#submit span").textContent = "Enviando vídeo…";
  $("#metric-mode").textContent = {quick: "Rápida", balanced: "Equilibrada", detailed: "Detalhada"}[selectedMode()];
  setProgress(0, "Enviando o vídeo", "Você pode acompanhar sem manter esta página em primeiro plano.");

  const data = new FormData();
  data.append("video", file);
  data.append("prompt", buildPrompt());
  data.append("analysis_mode", selectedMode());
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/jobs");
  xhr.setRequestHeader("X-Upload-Token", token);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) setProgress((e.loaded / e.total) * 100, "Enviando o vídeo", `${bytes(e.loaded)} de ${bytes(e.total)}`);
  };
  xhr.onload = () => {
    if (xhr.status >= 300) {
      let message = "O upload não foi aceito.";
      try { message = JSON.parse(xhr.responseText).detail || message; } catch {}
      setProgress(0, "Upload interrompido", message);
      $("#submit").disabled = false;
      return;
    }
    const job = JSON.parse(xhr.responseText);
    currentJob = job.job_id;
    setProgress(1, "Upload concluído", "A análise local começou.");
    watch(currentJob);
  };
  xhr.onerror = () => {
    setProgress(0, "Falha no envio", "Verifique se o serviço continua aberto.");
    $("#submit").disabled = false;
  };
  xhr.send(data);
});

$("#delete-job").addEventListener("click", async () => {
  if (!currentJob || !window.confirm("Apagar definitivamente o vídeo, os frames e a análise local?")) return;
  const response = await fetch(`/jobs/${currentJob}`, {method: "DELETE", headers: {"X-Upload-Token": token}});
  if (response.ok) {
    currentJob = "";
    $("#result-panel").hidden = true;
    $("#job-view").hidden = true;
    $("#empty-state").hidden = false;
    form.reset();
    $("#file-hint").textContent = "MP4, MKV, MOV, WebM ou AVI";
  }
});

loadConfig();
