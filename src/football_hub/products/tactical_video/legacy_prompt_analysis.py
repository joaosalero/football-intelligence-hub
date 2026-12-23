from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from .utils import utc_now, write_json


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "prompt_analysis"
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://127.0.0.1:11434/api/chat")
VISION_MODEL = os.getenv("FOOTBALL_VISION_MODEL", "qwen3.5:9b")
REQUEST_TIMEOUT = max(30, min(int(os.getenv("FOOTBALL_VISION_TIMEOUT_SECONDS", "180")), 600))
RAG_API_URL = os.getenv("FOOTBALL_RAG_API_URL", "http://127.0.0.1:8010/ask")
RAG_TIMEOUT = max(10, min(int(os.getenv("FOOTBALL_RAG_TIMEOUT_SECONDS", "120")), 300))


def _bounded_mode_max(name: str, default: int, minimum: int) -> int:
    try:
        configured = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(configured, 96))


ANALYSIS_MODE_LIMITS = {
    "quick": {
        "minimum": 10,
        "maximum": _bounded_mode_max("FOOTBALL_QUICK_MAX_FRAMES", 16, 10),
        "interval_seconds": 600,
    },
    "balanced": {
        "minimum": 18,
        "maximum": _bounded_mode_max("FOOTBALL_BALANCED_MAX_FRAMES", 36, 18),
        "interval_seconds": 300,
    },
    "detailed": {
        "minimum": 28,
        "maximum": _bounded_mode_max("FOOTBALL_DETAILED_MAX_FRAMES", 64, 28),
        "interval_seconds": 180,
    },
}


def _sample_frames(video_path: Path, output_dir: Path, count: int) -> tuple[list[dict[str, Any]], float]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("O vídeo não pôde ser aberto.")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if total_frames <= 0 or fps <= 0:
        capture.release()
        raise ValueError("O vídeo não possui duração ou taxa de quadros válidas.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.chmod(0o700)
    positions = sorted({int(index * (total_frames - 1) / max(count - 1, 1)) for index in range(count)})
    frames = []
    for sequence, position in enumerate(positions):
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        if not ok:
            continue
        frame_path = output_dir / f"frame_{sequence:03d}_{position / fps:.2f}s.jpg"
        cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        frame_path.chmod(0o600)
        frames.append(
            {
                "sequence": sequence,
                "timestamp_seconds": round(position / fps, 3),
                "path": str(frame_path.resolve()),
            }
        )
    capture.release()
    if not frames:
        raise ValueError("Nenhum frame pôde ser extraído.")
    return frames, total_frames / fps


def _adaptive_frame_count(duration_seconds: float, analysis_mode: str) -> int:
    profile = ANALYSIS_MODE_LIMITS.get(analysis_mode, ANALYSIS_MODE_LIMITS["balanced"])
    duration_target = int(duration_seconds / profile["interval_seconds"]) + 1
    return max(profile["minimum"], min(duration_target, profile["maximum"]))


def _ollama_chat(
    prompt: str,
    images: list[Path] | None = None,
    *,
    num_predict: int = 900,
) -> str:
    message: dict[str, Any] = {"role": "user", "content": prompt}
    if images:
        message["images"] = [base64.b64encode(path.read_bytes()).decode("ascii") for path in images]
    payload = {
        "model": VISION_MODEL,
        "messages": [message],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 24576,
            "num_predict": num_predict,
        },
    }
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Falha no modelo visual local: {exc}") from exc
    return str(body.get("message", {}).get("content", "")).strip()


def _football_rag_context(prompt: str) -> str:
    payload = {
        "question": (
            "Forneça um quadro metodológico curto e baseado na base técnica para orientar uma análise "
            f"visual de partida. Não afirme nada sobre o jogo ainda. Pedido: {prompt[:2500]}"
        ),
        "domain": "football",
        "use_memory": False,
        "use_profile": False,
        "remember": False,
    }
    request = urllib.request.Request(
        RAG_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=RAG_TIMEOUT) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return ""
    return str(body.get("answer", ""))[:6000].strip()


def analyze_video(
    video_path: str | Path,
    prompt: str,
    job_id: str = "",
    *,
    analysis_mode: str = "balanced",
    progress_callback: Callable[..., None] | None = None,
) -> dict[str, Any]:
    progress = progress_callback or (lambda *_args, **_kwargs: None)
    source = Path(video_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    analysis_id = job_id or uuid4().hex
    output_dir = OUTPUT_ROOT / analysis_id
    progress("Lendo duração e estrutura do vídeo", 8)
    initial_frames, duration_seconds = _sample_frames(source, output_dir / "frames", 2)
    for frame in initial_frames:
        Path(frame["path"]).unlink(missing_ok=True)
    frame_count = _adaptive_frame_count(duration_seconds, analysis_mode)
    frames, duration_seconds = _sample_frames(source, output_dir / "frames", frame_count)
    progress(
        "Amostragem temporal concluída",
        16,
        frames_total=len(frames),
        duration_seconds=round(duration_seconds, 2),
    )

    observations = []
    for start in range(0, len(frames), 4):
        batch = frames[start : start + 4]
        timestamps = ", ".join(f"{item['timestamp_seconds']:.2f}s" for item in batch)
        instruction = (
            "Você é um analista de futebol. Observe somente as imagens fornecidas, na ordem indicada. "
            "Não invente jogadores, bola, placar ou eventos invisíveis. Diferencie observação de inferência. "
            f"Pedido do usuário: {prompt}\nTimestamps: {timestamps}\n"
            "Retorne JSON com observacoes_por_timestamp, evidencias, inferencias, incertezas."
        )
        observations.append(
            {
                "timestamps": [item["timestamp_seconds"] for item in batch],
                "model_response": _ollama_chat(
                    instruction,
                    [Path(item["path"]) for item in batch],
                    num_predict=700,
                )[:3000],
            }
        )
        batches = (len(frames) + 3) // 4
        completed_batch = (start // 4) + 1
        progress(
            f"Observando lote {completed_batch} de {batches}",
            16 + round((completed_batch / batches) * 62),
            frames_total=len(frames),
            frames_analyzed=min(start + len(batch), len(frames)),
        )

    progress("Consultando a base técnica de futebol e Barça", 82)
    rag_context = _football_rag_context(prompt)
    progress("Construindo a resposta com evidências", 90)
    synthesis_prompt = (
        "Sintetize as observações abaixo para responder ao pedido do usuário. "
        "Não transforme incertezas em fatos. Cite timestamps em cada conclusão e informe que a análise usa "
        "amostragem, não todos os frames. O contexto RAG é teoria/metodologia e jamais evidência desta partida. "
        "Responda em português com: resumo executivo, respostas ao pedido, evidências temporais, padrões "
        "táticos observáveis, incertezas, limitações e próximos recortes recomendados.\n"
        f"Pedido: {prompt}\nContexto técnico RAG: {rag_context or 'indisponível'}\n"
        f"Observações visuais: {json.dumps(observations, ensure_ascii=False)}"
    )
    stored_frames = [
        {
            "sequence": frame["sequence"],
            "timestamp_seconds": frame["timestamp_seconds"],
            "ref": str(Path(frame["path"]).relative_to(output_dir)),
        }
        for frame in frames
    ]
    result = {
        "schema_version": "football_prompt_video_analysis_v1",
        "analysis_id": analysis_id,
        "created_at": utc_now(),
        "video": {
            "analysis_id": analysis_id,
            "local_source": True,
            "duration_seconds": round(duration_seconds, 3),
        },
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "model": VISION_MODEL,
        "analysis_mode": analysis_mode,
        "rag_grounding": bool(rag_context),
        "sampled_frames": stored_frames,
        "observations": observations,
        "answer": _ollama_chat(synthesis_prompt, num_predict=2200),
        "local_only": True,
        "sampling_disclosure": True,
        "human_review_recommended": True,
    }
    report_path = write_json(output_dir / "analysis.json", result)
    report_path.chmod(0o600)
    result["report_path"] = str(report_path.resolve())
    return result
