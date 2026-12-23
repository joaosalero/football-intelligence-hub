from __future__ import annotations

import json
import os
import shutil
import threading
import time
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from uuid import uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .upload_security import (
    authorized_upload,
    safe_video_name,
    valid_job_id,
    validated_max_bytes,
    validated_prompt,
    validated_retention_hours,
    validated_upload_token,
)
from .utils import utc_now, write_json


ROOT = Path(__file__).resolve().parent
UI_ROOT = ROOT / "football_ui"
UPLOAD_ROOT = Path(os.getenv("FOOTBALL_UPLOAD_DIR", str(ROOT / "outputs" / "uploads"))).expanduser().resolve()
JOB_ROOT = ROOT / "outputs" / "upload_jobs"
ANALYSIS_ROOT = ROOT / "outputs" / "prompt_analysis"
MAX_UPLOAD_BYTES = validated_max_bytes(os.getenv("FOOTBALL_MAX_UPLOAD_BYTES", 20 * 1024**3))
MIN_FREE_BYTES = validated_max_bytes(os.getenv("FOOTBALL_MIN_FREE_BYTES", 5 * 1024**3), 5 * 1024**3)
UPLOAD_RETENTION_HOURS = validated_retention_hours(os.getenv("FOOTBALL_UPLOAD_RETENTION_HOURS", "24"), 24)
JOB_RETENTION_HOURS = validated_retention_hours(os.getenv("FOOTBALL_JOB_RETENTION_HOURS", "168"), 168)
CONFIGURED_UPLOAD_TOKEN = os.getenv("FOOTBALL_UPLOAD_TOKEN", "").strip()
UPLOAD_ACCESS_TOKEN = validated_upload_token(CONFIGURED_UPLOAD_TOKEN) if CONFIGURED_UPLOAD_TOKEN else token_urlsafe(32)
CHUNK_BYTES = 8 * 1024**2
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
worker_lock = threading.Lock()
app = FastAPI(title="Análise local de vídeos de futebol", docs_url=None, redoc_url=None)


def _require_token(supplied: str) -> None:
    if not authorized_upload(supplied, UPLOAD_ACCESS_TOKEN):
        raise HTTPException(status_code=403, detail="Acesso local não autorizado.")


def _private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)


def _remove_job_artifacts(job_id: str) -> None:
    if not valid_job_id(job_id):
        return
    for root in (UPLOAD_ROOT, ANALYSIS_ROOT):
        candidate = root / job_id
        if candidate.is_dir():
            shutil.rmtree(candidate)
    (JOB_ROOT / f"{job_id}.json").unlink(missing_ok=True)


def purge_expired_artifacts(now: float | None = None) -> dict[str, int]:
    current_time = time.time() if now is None else now
    with jobs_lock:
        active = {
            job_id
            for job_id, job in jobs.items()
            if job.get("status") in {"queued", "processing"}
        }
    removed = {"uploads": 0, "analyses": 0, "jobs": 0}
    for label, root, hours in (
        ("uploads", UPLOAD_ROOT, UPLOAD_RETENTION_HOURS),
        ("analyses", ANALYSIS_ROOT, JOB_RETENTION_HOURS),
    ):
        if not root.is_dir():
            continue
        cutoff = current_time - (hours * 3600)
        for candidate in root.iterdir():
            if candidate.is_dir() and valid_job_id(candidate.name) and candidate.name not in active:
                if candidate.stat().st_mtime < cutoff:
                    shutil.rmtree(candidate)
                    removed[label] += 1
    if JOB_ROOT.is_dir():
        cutoff = current_time - (JOB_RETENTION_HOURS * 3600)
        for candidate in JOB_ROOT.glob("*.json"):
            if valid_job_id(candidate.stem) and candidate.stem not in active and candidate.stat().st_mtime < cutoff:
                candidate.unlink()
                removed["jobs"] += 1
    return removed


def _set_job(record_id: str, **values) -> dict:
    with jobs_lock:
        jobs.setdefault(record_id, {}).update(values)
        snapshot = dict(jobs[record_id])
    _private_directory(JOB_ROOT)
    path = write_json(JOB_ROOT / f"{record_id}.json", snapshot)
    path.chmod(0o600)
    return snapshot


def _analyze(job_id: str, video_path: Path, prompt: str, analysis_mode: str) -> None:
    with worker_lock:
        _set_job(
            job_id,
            status="processing",
            stage="Preparando o vídeo",
            progress=5,
            started_at=utc_now(),
        )
        try:
            from .prompt_video_analysis import analyze_video

            def progress(stage: str, percent: int, **details) -> None:
                _set_job(job_id, stage=stage, progress=percent, **details)

            result = analyze_video(
                video_path,
                prompt,
                job_id,
                analysis_mode=analysis_mode,
                progress_callback=progress,
            )
            _set_job(
                job_id,
                status="completed",
                stage="Análise concluída",
                progress=100,
                completed_at=utc_now(),
                answer=result["answer"],
                analysis_id=result["analysis_id"],
                sampled_frames=len(result["sampled_frames"]),
                duration_seconds=result["video"]["duration_seconds"],
                rag_grounding=result["rag_grounding"],
                model=result["model"],
            )
        except Exception:
            _set_job(
                job_id,
                status="failed",
                stage="Não foi possível concluir",
                completed_at=utc_now(),
                error="A análise local falhou. O vídeo foi preservado para uma nova tentativa.",
            )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    purge_expired_artifacts()
    page = (UI_ROOT / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(
        page.replace("__UPLOAD_TOKEN__", UPLOAD_ACCESS_TOKEN),
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
        },
    )


@app.get("/assets/styles.css")
def styles() -> FileResponse:
    return FileResponse(UI_ROOT / "styles.css", media_type="text/css")


@app.get("/assets/app.js")
def script() -> FileResponse:
    return FileResponse(UI_ROOT / "app.js", media_type="application/javascript")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "local_only": True}


@app.get("/config")
def config(x_upload_token: str = Header(default="", alias="X-Upload-Token")) -> dict:
    _require_token(x_upload_token)
    _private_directory(UPLOAD_ROOT)
    free_bytes = shutil.disk_usage(UPLOAD_ROOT).free
    return {
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "free_bytes": free_bytes,
        "reserved_free_bytes": MIN_FREE_BYTES,
        "upload_retention_hours": UPLOAD_RETENTION_HOURS,
        "job_retention_hours": JOB_RETENTION_HOURS,
        "analysis_modes": ["quick", "balanced", "detailed"],
        "local_only": True,
    }


@app.post("/jobs")
async def create_job(
    video: UploadFile = File(...),
    prompt: str = Form(...),
    analysis_mode: str = Form(default="balanced"),
    x_upload_token: str = Header(default="", alias="X-Upload-Token"),
) -> dict:
    _require_token(x_upload_token)
    purge_expired_artifacts()
    try:
        filename = safe_video_name(video.filename or "")
        clean_prompt = validated_prompt(prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if analysis_mode not in {"quick", "balanced", "detailed"}:
        raise HTTPException(status_code=422, detail="Modo de análise inválido.")

    _private_directory(UPLOAD_ROOT)
    free_bytes = shutil.disk_usage(UPLOAD_ROOT).free
    writable_limit = min(MAX_UPLOAD_BYTES, max(0, free_bytes - MIN_FREE_BYTES))
    if writable_limit < 1024**2:
        raise HTTPException(status_code=507, detail="Espaço livre insuficiente para receber o vídeo.")

    job_id = uuid4().hex
    destination_dir = UPLOAD_ROOT / job_id
    destination_dir.mkdir(parents=True, exist_ok=False)
    destination_dir.chmod(0o700)
    destination = destination_dir / filename
    temporary = destination.with_suffix(destination.suffix + ".part")
    written = 0
    try:
        with temporary.open("xb") as output:
            while chunk := await video.read(CHUNK_BYTES):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="O vídeo excede o limite configurado.")
                if written > writable_limit:
                    raise HTTPException(status_code=507, detail="O upload foi interrompido para preservar espaço livre.")
                output.write(chunk)
        temporary.replace(destination)
        destination.chmod(0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        destination_dir.rmdir()
        raise
    finally:
        await video.close()

    job = _set_job(
        job_id,
        job_id=job_id,
        status="queued",
        stage="Na fila local",
        progress=1,
        created_at=utc_now(),
        size_bytes=written,
        analysis_mode=analysis_mode,
        prompt_sha256=sha256(clean_prompt.encode("utf-8")).hexdigest(),
        local_only=True,
        retention_hours=UPLOAD_RETENTION_HOURS,
    )
    threading.Thread(
        target=_analyze,
        args=(job_id, destination, clean_prompt, analysis_mode),
        daemon=True,
    ).start()
    return job


@app.get("/jobs/{job_id}")
def get_job(job_id: str, x_upload_token: str = Header(default="", alias="X-Upload-Token")) -> dict:
    _require_token(x_upload_token)
    if not valid_job_id(job_id):
        raise HTTPException(status_code=404, detail="Trabalho não encontrado.")
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        path = JOB_ROOT / f"{job_id}.json"
        if path.is_file():
            job = json.loads(path.read_text(encoding="utf-8"))
    if not job:
        raise HTTPException(status_code=404, detail="Trabalho não encontrado.")
    return job


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str, x_upload_token: str = Header(default="", alias="X-Upload-Token")) -> dict:
    _require_token(x_upload_token)
    if not valid_job_id(job_id):
        raise HTTPException(status_code=404, detail="Trabalho não encontrado.")
    with jobs_lock:
        job = jobs.get(job_id)
        if job and job.get("status") in {"queued", "processing"}:
            raise HTTPException(status_code=409, detail="Aguarde o término da análise antes de apagar.")
        jobs.pop(job_id, None)
    _remove_job_artifacts(job_id)
    return {"status": "deleted", "job_id": job_id}
