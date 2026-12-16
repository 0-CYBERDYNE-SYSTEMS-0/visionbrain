#!/usr/bin/env python3
"""VisionBrain Web UI — FastAPI ground control server.

Launch: python -m visionbrain ui
        or: uvicorn visionbrain.web_app:app --port 7860
"""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import math
import platform
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import service
from .live_engine import (
    configure as _live_configure,
    router as _live_router,
    sanitize_clip_name as _sanitize_clip_name,
)

app = FastAPI(title="VisionBrain — Aerial Ground Control", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.state.started_at = time.time()


# ── Shared-token auth (VB_TOKEN; off by default) ──────────────────────────────
@app.middleware("http")
async def _token_auth(request: Request, call_next) -> Response:
    """Enforce the shared token on /api/* (except /api/healthz) when enabled.

    Token sources, in order: the X-Auth-Token header, then the ?token= query
    parameter. WebSocket scopes never pass through HTTP middleware, so the
    live WebSocket route enforces the same token in-handler (?token=,
    close 4401 before accept) — see DEPLOY.md ("Auth (shared token)").
    """
    if service.token_enabled():
        path = request.url.path
        if (
            (path.startswith("/api/") and path != "/api/healthz")
            or path.startswith("/uploads/")
        ):
            provided = request.headers.get("x-auth-token") or request.query_params.get("token")
            if not service.check_token(provided):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)


# ── Job queue (VB_MAX_JOBS heavy-subprocess slot limiter) ─────────────────────
_job_queue: Optional[service.JobQueue] = None


def _queue() -> service.JobQueue:
    """Lazily-built queue singleton so VB_MAX_JOBS is read at first use."""
    global _job_queue
    if _job_queue is None:
        _job_queue = service.JobQueue(service.max_jobs())
    return _job_queue

# ── Directories ────────────────────────────────────────────────────────────────
WORK_DIR   = Path(tempfile.gettempdir()) / "visionbrain_ui"
UPLOADS    = WORK_DIR / "uploads"
RESULTS    = WORK_DIR / "results"
CLIPS      = WORK_DIR / "clips"
for d in (WORK_DIR, UPLOADS, RESULTS, CLIPS):
    d.mkdir(exist_ok=True)

PYTHON     = sys.executable          # same env that launched us
STATIC_DIR = Path(__file__).parent / "static"

# ── Local live engine (SAM 3.1 streamed over /api/live/ws) ────────────────────
_live_configure(UPLOADS, CLIPS)
app.include_router(_live_router)

# ── Job store ──────────────────────────────────────────────────────────────────
_jobs: dict[str, dict] = {}
_MAX_JOBS_REMEMBERED = 200  # finished jobs evicted (oldest first) past this cap
_MAX_JOB_OUTPUT_LINES = 2000  # per-job stdout cap to bound memory
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming upload chunks
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _notify_job(job: dict) -> None:
    """Wake all SSE stream listeners watching *job* (broadcast event swap)."""
    ev = job.get("_event")
    job["_event"] = asyncio.Event()
    if ev is not None:
        ev.set()


def _append_job_output(job: dict, line: str) -> None:
    """Append a stdout line to *job*, keeping memory bounded at 2,000 lines."""
    out = job["output"]
    out.append(line)
    overflow = len(out) - _MAX_JOB_OUTPUT_LINES
    if overflow > 0:
        del out[:overflow]
        job["_output_dropped"] = job.get("_output_dropped", 0) + overflow
    _notify_job(job)


def _new_job(kind: str) -> dict:
    jid = uuid.uuid4().hex[:12]
    now = time.time()
    job = dict(id=jid, kind=kind, status="pending",
                ts=now, started_at=None, ended_at=None,
                last_heartbeat_at=now, last_output_at=None, phase="pending",
                output=[], results={}, error=None,
                _event=asyncio.Event(), _output_dropped=0)
    _jobs[jid] = job
    _prune_jobs()
    return job


def _prune_jobs() -> None:
    """Keep the job store bounded — full stdout logs otherwise accumulate
    for the life of a long-running hub. Never evicts unfinished jobs."""
    excess = len(_jobs) - _MAX_JOBS_REMEMBERED
    if excess <= 0:
        return
    finished = sorted(
        (j for j in _jobs.values() if j.get("status") in ("done", "error")),
        key=lambda j: j.get("ts", 0.0),
    )
    for job in finished[:excess]:
        _jobs.pop(job["id"], None)


async def _exec(job: dict, cmd: list[str], outputs: dict[str, str]) -> None:
    """Run a job's subprocess, mapping every failure into job state.

    A launch error (spawn failure, cancelled task) must leave the job in
    ``error`` — an exception escaping here would strand the job as
    ``running`` forever, heartbeating an SSE stream that never ends.
    """
    try:
        await _exec_run(job, cmd, outputs)
    except Exception as exc:  # noqa: BLE001 — job state is the error channel
        job["status"] = "error"
        job["phase"] = "error"
        job["ended_at"] = time.time()
        job["last_heartbeat_at"] = time.time()
        job["error"] = f"launch failed: {exc}"
        _notify_job(job)


async def _exec_run(job: dict, cmd: list[str], outputs: dict[str, str]) -> None:
    """Run CLI command async; stream stdout into job.output[]."""
    now = time.time()
    job["status"] = "running"
    job["started_at"] = now
    job["last_heartbeat_at"] = now
    job["phase"] = "running"
    _notify_job(job)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    while True:
        job["last_heartbeat_at"] = time.time()
        if proc.stdout is None:
            break
        try:
            raw = await asyncio.wait_for(proc.stdout.readline(), timeout=1.0)
        except asyncio.TimeoutError:
            if proc.returncode is not None:
                break
            continue
        if not raw:
            if proc.returncode is not None:
                break
            continue
        job["last_output_at"] = time.time()
        _append_job_output(job, raw.decode("utf-8", errors="replace").rstrip())

    await proc.wait()
    job["last_heartbeat_at"] = time.time()
    job["ended_at"] = time.time()
    if proc.returncode == 0:
        job["status"] = "done"
        job["phase"] = "done"
        for k, p in outputs.items():
            if p and Path(p).exists():
                job["results"][k] = p
    else:
        job["status"] = "error"
        job["phase"] = "error"
        job["error"] = f"exit {proc.returncode}"
    _notify_job(job)


async def _run_queued(job: dict, cmd: list[str], outputs: dict[str, str]) -> int:
    """Acquire a queue slot for *job*, then run its subprocess in background.

    The handler awaits this only until a slot is granted, so the launch
    response can report the submit-time queue position (returned); the
    subprocess itself keeps running via create_task and releases the slot
    in a done-callback, so a client disconnect never leaks the slot.
    """
    queue = _queue()
    job["phase"] = "queued"
    _notify_job(job)
    position = await queue.acquire(job["id"])
    job["queue_position"] = position
    _notify_job(job)
    task = asyncio.create_task(_exec(job, cmd, outputs))
    task.add_done_callback(lambda _t: queue.release(job["id"]))
    return position


def _launch_payload(job: dict, position: int) -> dict:
    """Standard response body for a job-launch endpoint."""
    return {"job_id": job["id"], "created_at": job["ts"],
            "queued": position > 0, "queue_position": position}


def _job_queue_position(job: dict) -> Optional[int]:
    """Live line spot while *job* still waits, else its submit-time position.

    While queued the recorded submit-time value goes stale as jobs ahead
    finish, so poll the queue; once a slot is granted the recorded value
    is returned (real _exec flips the phase to running immediately).
    """
    if job.get("phase") == "queued" and job.get("queue_position") is None:
        return _queue().wait_position(job["id"])
    return job.get("queue_position")


# ── Status ─────────────────────────────────────────────────────────────────────
@app.get("/api/status")
async def api_status():
    from .loader import all_records
    from .gemma_inference import available_backend, custom_backend_configured

    # all_records() stats multi-GB model dirs; available_backend() does network
    # probes. Both are blocking — keep them off the event loop. One
    # available_backend() call feeds both the gemma flag and the vlm dict.
    def _backend_status() -> tuple[bool, dict]:
        backend = available_backend()
        return (
            backend is not None,
            {"backend": backend or "none", "custom_configured": custom_backend_configured()},
        )

    recs, (gemma_ok, vlm) = await asyncio.gather(
        asyncio.to_thread(all_records),
        asyncio.to_thread(_backend_status),
    )
    return {
        "models": [
            dict(id=r.hf_id, name=r.hf_id.split("/")[-1],
                 ready=r.can_load, cached=r.is_cached,
                 gb=r.disk_gb, note=r.note)
            for r in recs
        ],
        "gemma_remote": gemma_ok,
        "vlm": vlm,
    }

@app.get("/api/healthz")
async def api_healthz():
    now = time.time()
    running_jobs = sum(1 for j in _jobs.values() if j.get("status") == "running")
    return {
        "ok": True,
        "server_time": now,
        "uptime_s": round(now - app.state.started_at, 3),
        "running_jobs": running_jobs,
    }


# ── VLM settings (custom OpenAI-compatible backend) ───────────────────────────
def _settings_payload() -> dict:
    """Redacted view of the saved VLM settings — the api_key never leaves here."""
    from .gemma_inference import custom_backend_configured, load_vlm_settings

    settings = load_vlm_settings()
    return {
        "configured": custom_backend_configured(),
        "base_url": settings["base_url"],
        "model": settings["model"],
        "has_key": bool(settings["api_key"]),
    }


@app.get("/api/settings")
async def api_get_settings() -> dict:
    return _settings_payload()


@app.post("/api/settings")
async def api_set_settings(request: Request) -> dict:
    from .gemma_inference import save_vlm_settings

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON body must be an object")

    fields = {
        "base_url": body.get("base_url", ""),
        "model": body.get("model", ""),
        "api_key": body.get("api_key", ""),
    }
    for name, value in fields.items():
        if not isinstance(value, str):
            raise HTTPException(400, f"'{name}' must be a string")
    clear_key = body.get("clear_key", False)
    if not isinstance(clear_key, bool):
        raise HTTPException(400, "'clear_key' must be a boolean")

    save_vlm_settings(
        base_url=fields["base_url"],
        model=fields["model"],
        api_key=fields["api_key"],
        clear_key=clear_key,
    )
    return _settings_payload()


# ── File upload ────────────────────────────────────────────────────────────────
@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    fid  = uuid.uuid4().hex[:8]
    suf  = Path(file.filename or "file").suffix
    dest = UPLOADS / f"{fid}{suf}"
    total = 0
    fh = await asyncio.to_thread(dest.open, "wb")
    try:
        while True:
            chunk = await file.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            await asyncio.to_thread(fh.write, chunk)
    except Exception:
        await asyncio.to_thread(fh.close)
        await asyncio.to_thread(dest.unlink, True)
        raise
    await asyncio.to_thread(fh.close)
    return {"file_id": fid, "name": file.filename, "size": total, "suffix": suf}


def _find_upload(fid: str) -> Path:
    """Resolve a file_id to its uploaded file, never a sidecar directory.

    ``{fid}*`` can match more than the upload itself: the analyze pipeline
    writes a ``{fid}_stills`` directory beside the video. Skip directories
    (scandir order is arbitrary, so ``matches[0]`` was a coin flip between
    the media file and the stills dir) and prefer the shortest name when
    several files share the prefix (``{fid}.mp4`` beats ``{fid}_small.mp4``).
    """
    files = [p for p in UPLOADS.glob(f"{fid}*") if p.is_file()]
    if not files:
        raise HTTPException(404, "Upload not found")
    return min(files, key=lambda p: (len(p.name), p.name))


# ── Analyze ────────────────────────────────────────────────────────────────────
@app.post("/api/job/analyze")
async def job_analyze(
    file_id:        str   = Form(...),
    query:          str   = Form("people and vehicles"),
    question:       str   = Form(""),
    prompts:        str   = Form("person vehicle animal"),
    threshold:      float = Form(0.05),
    resolution:     int   = Form(512),
    every:          int   = Form(5),
    backbone_every: int   = Form(1),
    opacity:        float = Form(0.6),
    report:         bool  = Form(True),
    report_type:    str   = Form("field"),
    falcon_refine:  bool  = Form(False),
    falcon_frames:  int   = Form(6),
    max_tokens:     int   = Form(512),
    include_video:  bool  = Form(True),   # UI plays/downloads the annotated mp4
    # ── Fast-path + adaptive ────────────────────────────────
    fast:           bool  = Form(False),
    fast_output:    str   = Form(""),
    adaptive:       bool  = Form(False),
    motion_threshold: float = Form(0.03),
    propagate:      int   = Form(0),
    relevance_filter: bool = Form(False),
    parallel_falcon: bool = Form(True),
    # ── Chunking (large video support) ──────────────────────────
    chunk_duration: int  = Form(0),     # 0 = auto-detect
    chunk_overlap:  int  = Form(3),
):
    src = _find_upload(file_id)
    job = _new_job("analyze")
    jid = job["id"]
    out_v = str(RESULTS / f"{jid}_analyzed.mp4")
    out_j = str(RESULTS / f"{jid}_detections.json")
    out_r = str(RESULTS / f"{jid}_report.txt")
    out_f = str(RESULTS / f"{jid}_fast.json") if fast or fast_output else ""

    cmd = [PYTHON, "-u", "-m", "visionbrain", "analyze",
           "--video", str(src),
           "--query", query,
           "--prompts", *prompts.split(),
           "--output", out_v,
           "--json-output", out_j,
           "--report-output", out_r,
           "--threshold", str(threshold),
           "--every", str(every),
           "--backbone-every", str(backbone_every),
           "--resolution", str(resolution),
           "--opacity", str(opacity),
           "--report-type", report_type,
           "--max-tokens", str(max_tokens)]
    if report:
        cmd.append("--report")
    if include_video:
        cmd.append("--include-video")
    if falcon_refine:
        cmd += ["--falcon-refine", "--falcon-frames", str(falcon_frames)]
    if fast:
        cmd.append("--fast")
        if out_f:
            cmd += ["--fast-output", out_f]
    if adaptive:
        cmd.append("--adaptive")
    if motion_threshold != 0.03:
        cmd += ["--motion-threshold", str(motion_threshold)]
    if propagate > 0:
        cmd += ["--propagate", str(propagate)]
    if relevance_filter:
        cmd.append("--relevance-filter")
    if not parallel_falcon:
        cmd.append("--sequential-falcon")
    if question.strip():
        cmd += ["--question", question]
    if chunk_duration != 0:
        cmd += ["--chunk-duration", str(chunk_duration)]
    if chunk_overlap != 3:
        cmd += ["--chunk-overlap", str(chunk_overlap)]

    position = await _run_queued(job, cmd, {"video": out_v, "json": out_j, "report": out_r,
                                            "fast_json": out_f if out_f else ""})
    return _launch_payload(job, position)


# ── FastScan ──────────────────────────────────────────────────────────────────
@app.post("/api/job/fastscan")
async def job_fastscan(
    file_id:       str   = Form(...),
    query:         str   = Form("person"),
    every:         float = Form(5.0),
    max_frames:    int   = Form(60),
    resolution:    int   = Form(360),
    min_relevance: float = Form(0.2),
):
    src = _find_upload(file_id)
    job = _new_job("fastscan")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_fast.json")

    cmd = [PYTHON, "-u", "-m", "visionbrain", "fastscan",
           "--video", str(src),
           "--query", query,
           "--every", str(every),
           "--max-frames", str(max_frames),
           "--resolution", str(resolution),
           "--min-relevance", str(min_relevance),
           "--output", out]

    position = await _run_queued(job, cmd, {"fast_json": out})
    return _launch_payload(job, position)


# ── Detect ─────────────────────────────────────────────────────────────────────
@app.post("/api/job/detect")
async def job_detect(
    file_id:    str = Form(...),
    query:      str = Form("person"),
    max_tokens: int = Form(200),
):
    src = _find_upload(file_id)
    job = _new_job("detect")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_detected.jpg")
    cmd = [PYTHON, "-u", "-m", "visionbrain", "detect",
           "--image", str(src), "--query", query,
           "--max-tokens", str(max_tokens), "--output", out]
    asyncio.create_task(_exec(job, cmd, {"image": out}))
    return {"job_id": jid, "created_at": job["ts"]}


# ── Segment ────────────────────────────────────────────────────────────────────
@app.post("/api/job/segment")
async def job_segment(
    file_id:    str = Form(...),
    query:      str = Form("person"),
    max_tokens: int = Form(2048),
):
    src = _find_upload(file_id)
    job = _new_job("segment")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_segmented.jpg")
    cmd = [PYTHON, "-u", "-m", "visionbrain", "segment",
           "--image", str(src), "--query", query,
           "--max-tokens", str(max_tokens), "--output", out]
    asyncio.create_task(_exec(job, cmd, {"image": out}))
    return {"job_id": jid, "created_at": job["ts"]}


# ── OCR ────────────────────────────────────────────────────────────────────────
@app.post("/api/job/ocr")
async def job_ocr(
    file_id:  str = Form(...),
    question: str = Form("read all text in the image"),
):
    src = _find_upload(file_id)
    job = _new_job("ocr")
    jid = job["id"]
    cmd = [PYTHON, "-u", "-m", "visionbrain", "ocr",
           "--image", str(src), "--question", question]
    asyncio.create_task(_exec(job, cmd, {}))
    return {"job_id": jid, "created_at": job["ts"]}


# ── Track ──────────────────────────────────────────────────────────────────────
@app.post("/api/job/track")
async def job_track(
    file_id:          str   = Form(...),
    prompts:          str   = Form("person"),
    threshold:        float = Form(0.15),
    every:            int   = Form(2),
    resolution:       int   = Form(1008),
    opacity:          float = Form(0.6),
    backbone_every:   int   = Form(1),
    json_output:      bool  = Form(False),
    supervision:      bool  = Form(False),
    persistent_ids:   bool  = Form(False),
    adaptive_motion:  bool  = Form(False),
    motion_threshold: float = Form(0.03),
    propagate:        int   = Form(0),
):
    src = _find_upload(file_id)
    job = _new_job("track")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_tracked.mp4")
    out_j = str(RESULTS / f"{jid}_detections.json")
    cmd = [PYTHON, "-u", "-m", "visionbrain", "track",
           "--video", str(src),
           "--prompts", *prompts.split(),
           "--output", out,
           "--threshold", str(threshold),
           "--every", str(every),
           "--resolution", str(resolution),
           "--opacity", str(opacity),
           "--backbone-every", str(backbone_every)]
    if json_output:
        cmd += ["--json-output", out_j]
    if supervision:
        cmd.append("--supervision")
    if persistent_ids:
        cmd.append("--persistent-ids")
    if adaptive_motion:
        cmd.append("--adaptive-motion")
        if motion_threshold != 0.03:
            cmd += ["--motion-threshold", str(motion_threshold)]
    if propagate > 0:
        cmd += ["--propagate", str(propagate)]
    position = await _run_queued(job, cmd, {"video": out, "json": out_j if json_output else ""})
    return _launch_payload(job, position)


# ── SAM-3 ──────────────────────────────────────────────────────────────────────
@app.post("/api/job/sam3")
async def job_sam3(
    file_id:    str   = Form(...),
    prompts:    str   = Form("person"),
    task:       str   = Form("detect"),
    threshold:  float = Form(0.15),
    resolution: int   = Form(1008),
):
    src = _find_upload(file_id)
    job = _new_job("sam3")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_sam3.jpg")
    cmd = [PYTHON, "-u", "-m", "visionbrain", "sam3",
           "--image", str(src),
           "--prompts", *prompts.split(),
           "--task", task,
           "--threshold", str(threshold),
           "--resolution", str(resolution),
           "--output", out]
    asyncio.create_task(_exec(job, cmd, {"image": out}))
    return {"job_id": jid, "created_at": job["ts"]}


# ── Agent ──────────────────────────────────────────────────────────────────────
@app.post("/api/job/agent")
async def job_agent(
    file_id:  str = Form(...),
    question: str = Form("what do you see?"),
    api_key:  str = Form(""),
    model:    str = Form(""),
    base_url: str = Form(""),
) -> dict:
    src = _find_upload(file_id)
    job = _new_job("agent")
    jid = job["id"]
    out = str(RESULTS / f"{jid}_agent.jpg")
    # Form fields override saved settings; read the settings file only when a
    # form field is empty.
    if not (api_key and model and base_url):
        from .gemma_inference import load_vlm_settings

        stored = load_vlm_settings()
        api_key = api_key or stored["api_key"]
        model = model or stored["model"]
        base_url = base_url or stored["base_url"]
    cmd = [PYTHON, "-u", "-m", "visionbrain", "agent",
           "--image", str(src), "--question", question, "--output", out]
    if api_key:
        cmd += ["--api-key", api_key]
    if model:
        cmd += ["--model", model]
    if base_url:
        cmd += ["--base-url", base_url]
    position = await _run_queued(job, cmd, {"image": out})
    return _launch_payload(job, position)


# ── Job query & SSE ────────────────────────────────────────────────────────────
@app.get("/api/job/{jid}")
async def get_job(jid: str):
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404)
    payload = {k: v for k, v in job.items() if not k.startswith("_")}
    payload["queue_position"] = _job_queue_position(job)
    payload["queued"] = job.get("phase") == "queued"
    return payload


def _result_path(jid: str, kind: str) -> Path:
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404)
    path = job["results"].get(kind)
    if not path or not Path(path).exists():
        raise HTTPException(404, f"No result '{kind}'")
    return Path(path)


@app.get("/api/job/{jid}/detections")
async def get_detections(jid: str):
    path = _result_path(jid, "json")
    try:
        raw = await asyncio.to_thread(path.read_text)
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(500, f"Invalid detection JSON: {exc}") from exc


@app.get("/api/job/{jid}/report")
async def get_report(jid: str):
    path = _result_path(jid, "report")
    return {"text": await asyncio.to_thread(path.read_text)}


@app.get("/api/job/{jid}/fast")
async def get_fast(jid: str):
    path = _result_path(jid, "fast_json")
    try:
        raw = await asyncio.to_thread(path.read_text)
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(500, f"Invalid fast-scan JSON: {exc}") from exc


@app.get("/api/job/{jid}/stream")
async def stream_job(jid: str, request: Request):
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404)
    sent = 0
    last_hb_emit = 0.0

    async def gen() -> AsyncGenerator[str, None]:
        nonlocal sent, last_hb_emit
        while True:
            if await request.is_disconnected():
                break
            ev = job.get("_event")
            if ev is None:
                ev = asyncio.Event()
                job["_event"] = ev
            lines = job["output"]
            dropped = job.get("_output_dropped", 0)
            total = dropped + len(lines)
            if sent < dropped:
                sent = dropped
            if total > sent:
                for ln in lines[sent - dropped:]:
                    yield f"data: {json.dumps({'type':'log','msg':ln})}\n\n"
                sent = total
            now = time.time()
            if now - last_hb_emit >= 1.0:
                started_at = job.get("started_at") or now
                hb = {
                    "type": "heartbeat",
                    "status": job["status"],
                    "phase": job.get("phase", "running"),
                    "queue_position": _job_queue_position(job),
                    "queued": job.get("phase") == "queued",
                    "ts": now,
                    "last_heartbeat_at": job.get("last_heartbeat_at", now),
                    "last_output_at": job.get("last_output_at"),
                    "elapsed_s": round(max(0.0, now - started_at), 1),
                }
                yield f"data: {json.dumps(hb)}\n\n"
                last_hb_emit = now
            if job["status"] in ("done", "error"):
                yield f"data: {json.dumps({'type':'done','status':job['status'],'results':job['results'],'error':job['error']})}\n\n"
                break
            wait_s = max(0.05, 1.0 - (time.time() - last_hb_emit))
            try:
                await asyncio.wait_for(ev.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass

    return StreamingResponse(gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── v2 Privacy blur-on-export (pure PIL, zero AGPL) ───────────────────────────
DEFAULT_PRIVACY_BLUR_LABELS: tuple[str, ...] = (
    "person",
    "face",
    "license plate",
    "plate",
    "head",
)
_MAX_EXPORT_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB cap for optional inline image_b64


def _normalize_blur_label(label: Any) -> str:
    return re.sub(r"[_\-\s]+", " ", str(label or "").strip().lower()).strip()


def _label_matches_blur(label: Any, targets: Sequence[str]) -> bool:
    norm = _normalize_blur_label(label)
    if not norm:
        return False
    tokens = set(re.findall(r"[a-z0-9]+", norm))
    for raw_target in targets:
        target = _normalize_blur_label(raw_target)
        if not target:
            continue
        if norm == target:
            return True
        if " " not in target:
            if target in tokens:
                return True
        elif re.search(rf"(?<![a-z0-9]){re.escape(target)}(?![a-z0-9])", norm):
            return True
    return False


def _extract_blur_box(item: dict[str, Any], img_w: int, img_h: int) -> Optional[tuple[int, int, int, int]]:
    from_box_key = False
    raw_box = item.get("bbox_xyxy")
    if raw_box is None:
        raw_box = item.get("box")
        from_box_key = raw_box is not None
    if raw_box is None and all(k in item for k in ("x1", "y1", "x2", "y2")):
        raw_box = [item["x1"], item["y1"], item["x2"], item["y2"]]
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
        return None
    coords: list[float] = []
    for i in range(4):
        v = raw_box[i]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        coords.append(fv)
    bx1, by1, bx2, by2 = coords
    # Reject inverted or zero-area degenerate boxes without swapping or expanding them.
    if bx2 <= bx1 or by2 <= by1:
        return None
    # Normalized 0..1 coordinates (or slightly-overshooting fractional normalized 'box');
    # otherwise treat as pixel coordinates and clamp to image bounds.
    is_norm = max(img_w, img_h) > 1 and (
        all(0.0 <= v <= 1.0 for v in coords)
        or (
            from_box_key
            and all(-0.5 <= v <= 1.5 for v in coords)
            and any(not v.is_integer() for v in coords)
        )
    )
    if is_norm:
        bx1, bx2 = bx1 * img_w, bx2 * img_w
        by1, by2 = by1 * img_h, by2 * img_h
    ix1 = max(0, min(img_w, int(math.floor(bx1))))
    iy1 = max(0, min(img_h, int(math.floor(by1))))
    ix2 = max(0, min(img_w, int(math.ceil(bx2))))
    iy2 = max(0, min(img_h, int(math.ceil(by2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return (ix1, iy1, ix2, iy2)


_BLUR_SAFE_MODES: frozenset[str] = frozenset({"RGB", "RGBA", "L", "LA", "CMYK"})


def apply_privacy_blur(
    image_bytes: bytes,
    items: list[dict[str, Any]],
    *,
    blur_labels: Optional[Sequence[str]] = DEFAULT_PRIVACY_BLUR_LABELS,
) -> bytes:
    """Blur pixels strictly inside boxes matching ``blur_labels`` (pure PIL, zero AGPL).

    Decodes JPEG/PNG/WEBP bytes, locates items whose normalized label matches
    any entry in ``blur_labels`` (exact or word-token match), clamps normalized
    0-1 or pixel ``[x1, y1, x2, y2]`` boxes to image bounds, applies strong
    pixelation + Gaussian blur strictly inside each cropped ROI (leaving pixels
    outside completely untouched), and re-encodes in the source image format.
    """
    from PIL import Image, ImageFilter

    if not image_bytes:
        raise ValueError("image_bytes must not be empty")
    if blur_labels is None:
        effective_labels: Sequence[str] = DEFAULT_PRIVACY_BLUR_LABELS
    elif isinstance(blur_labels, (str, bytes, bytearray)):
        raise TypeError("blur_labels must be a sequence of strings, not a bare string/bytes")
    else:
        try:
            effective_labels = list(blur_labels)
        except TypeError as exc:
            raise TypeError("blur_labels must be a sequence of strings") from exc
        if not all(isinstance(x, str) for x in effective_labels):
            raise TypeError("all elements of blur_labels must be strings")
    normalized_targets = tuple(t for t in (_normalize_blur_label(x) for x in effective_labels) if t)
    if not items or not normalized_targets:
        return bytes(image_bytes)

    with Image.open(io.BytesIO(image_bytes)) as opened:
        orig_fmt = (opened.format or "JPEG").upper()
        img_w, img_h = opened.size
        boxes: list[tuple[int, int, int, int]] = []
        for det in items:
            if not isinstance(det, dict):
                continue
            if not _label_matches_blur(det.get("label"), normalized_targets):
                continue
            box = _extract_blur_box(det, img_w, img_h)
            if box is not None:
                boxes.append(box)
        if not boxes:
            return bytes(image_bytes)
        img = opened.copy()

    if img.mode not in _BLUR_SAFE_MODES:
        if img.mode in ("P", "1"):
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif img.mode.startswith("I;16"):
            import numpy as np

            img = Image.fromarray((np.asarray(img, dtype=np.uint16) >> 8).astype(np.uint8), mode="L")
        elif img.mode in ("I", "F"):
            import numpy as np

            arr = np.asarray(img, dtype=np.float32)
            hi = float(np.nanmax(arr)) if arr.size else 0.0
            lo = float(np.nanmin(arr)) if arr.size else 0.0
            if hi > 255.0 or lo < 0.0:
                span = hi - lo
                arr = ((arr - lo) / span * 255.0) if span > 0.0 else np.zeros_like(arr)
            img = Image.fromarray(np.clip(np.nan_to_num(arr), 0.0, 255.0).astype(np.uint8), mode="L")
        else:
            img = img.convert("RGBA" if ("A" in img.mode or "a" in img.mode) else "RGB")
    if orig_fmt in ("JPG", "JPEG") and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    resample_nearest = getattr(Image, "Resampling", Image).NEAREST
    for ix1, iy1, ix2, iy2 in boxes:
        bw = ix2 - ix1
        bh = iy2 - iy1
        roi = img.crop((ix1, iy1, ix2, iy2))
        px_w = max(1, min(bw, max(4, bw // 10)))
        px_h = max(1, min(bh, max(4, bh // 10)))
        blurred = roi.resize((px_w, px_h), resample_bilinear).resize((bw, bh), resample_nearest)
        radius = max(4.0, min(32.0, min(bw, bh) / 5.0))
        blurred = blurred.filter(ImageFilter.GaussianBlur(radius=radius))
        img.paste(blurred, (ix1, iy1))

    out = io.BytesIO()
    if orig_fmt == "PNG":
        img.save(out, format="PNG")
    elif orig_fmt == "WEBP":
        img.save(out, format="WEBP", quality=92)
    else:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(out, format="JPEG", quality=92)
    return out.getvalue()


def _collect_raw_blur_items(payload: dict[str, Any], target_frame_index: int) -> list[dict[str, Any]]:
    """Collect raw detections for *target_frame_index* (unfiltered by class/min_conf) for privacy redaction."""
    if isinstance(payload.get("frames"), list):
        for idx, fr in enumerate(payload["frames"]):
            if not isinstance(fr, dict):
                continue
            fi = int(fr.get("frame_index", idx))
            if fi == target_frame_index:
                return [d for d in (fr.get("detections") or fr.get("items") or []) if isinstance(d, dict)]
        for fr in payload["frames"]:
            if isinstance(fr, dict):
                return [d for d in (fr.get("detections") or fr.get("items") or []) if isinstance(d, dict)]
        return []
    if isinstance(payload.get("items"), list):
        out: list[dict[str, Any]] = []
        for item in payload["items"]:
            if isinstance(item, dict) and isinstance(item.get("detections"), list):
                out.extend(d for d in item["detections"] if isinstance(d, dict))
            elif isinstance(item, dict):
                out.append(item)
        return out
    return []


def _inspect_image_meta(image_bytes: bytes) -> tuple[str, int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        fmt = (opened.format or "JPEG").upper()
        w, h = opened.size
    ext = ".png" if fmt == "PNG" else ".webp" if fmt == "WEBP" else ".jpg"
    return ext, int(w), int(h)


# ── v2 Dataset export (CSV + Apache-2.0 RF-DETR COCO ZIP) ─────────────────────
def _parse_resolution(meta: dict[str, Any]) -> tuple[int, int]:
    res = meta.get("resolution")
    if isinstance(res, str) and "x" in res.lower():
        parts = res.lower().split("x", 1)
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w > 0 and h > 0:
                return w, h
        except ValueError:
            pass
    try:
        w = int(meta.get("width") or 0)
        h = int(meta.get("height") or 0)
        if w > 0 and h > 0:
            return w, h
    except (TypeError, ValueError):
        pass
    return 1280, 720


def _collect_export_rows(
    payload: dict[str, Any],
    min_conf: float,
    class_filter: set[str],
) -> tuple[list[dict[str, Any]], int, int]:
    img_w, img_h = _parse_resolution(payload)
    rows: list[dict[str, Any]] = []

    def _add_det(det: Any, frame_index: int, timestamp: float) -> None:
        if not isinstance(det, dict):
            return
        label = str(det.get("label") or "object").strip() or "object"
        try:
            score = float(det.get("score", 1.0))
        except (TypeError, ValueError):
            score = 1.0
        if score < min_conf:
            return
        if class_filter and label.lower() not in class_filter:
            return
        raw_box = det.get("bbox_xyxy")
        is_norm = False
        if raw_box is None:
            raw_box = det.get("box")
            is_norm = (
                isinstance(raw_box, (list, tuple))
                and len(raw_box) >= 4
                and all(isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 for v in raw_box[:4])
            )
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
            return
        try:
            bx1, by1, bx2, by2 = (float(raw_box[i]) for i in range(4))
        except (TypeError, ValueError):
            return
        if is_norm:
            bx1, bx2 = bx1 * img_w, bx2 * img_w
            by1, by2 = by1 * img_h, by2 * img_h
        x1, x2 = sorted((max(0.0, bx1), max(0.0, bx2)))
        y1, y2 = sorted((max(0.0, by1), max(0.0, by2)))
        seg: list[list[float]] = []
        poly_q16 = det.get("polygon_q16")
        poly = det.get("polygon")
        if isinstance(poly_q16, list) and len(poly_q16) >= 6:
            pts: list[float] = []
            for i in range(0, len(poly_q16) - 1, 2):
                pts.append(round((float(poly_q16[i]) / 65535.0) * img_w, 2))
                pts.append(round((float(poly_q16[i + 1]) / 65535.0) * img_h, 2))
            seg = [pts]
        elif isinstance(poly, list) and len(poly) >= 3:
            pts = []
            poly_norm = all(
                isinstance(p, (list, tuple)) and len(p) >= 2 and 0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0
                for p in poly
            )
            for p in poly:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    px = float(p[0]) * img_w if poly_norm else float(p[0])
                    py = float(p[1]) * img_h if poly_norm else float(p[1])
                    pts.extend((round(px, 2), round(py, 2)))
            if len(pts) >= 6:
                seg = [pts]
        rows.append({
            "frame_index": int(det.get("frame_index", frame_index)),
            "timestamp": round(float(det.get("timestamp", timestamp)), 3),
            "track_id": det.get("track_id", ""),
            "label": label,
            "score": round(score, 4),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
            "width": round(max(0.0, x2 - x1), 2),
            "height": round(max(0.0, y2 - y1), 2),
            "source": str(det.get("source") or ""),
            "segmentation": seg,
        })

    if isinstance(payload.get("frames"), list):
        for idx, fr in enumerate(payload["frames"]):
            if not isinstance(fr, dict):
                continue
            fi = int(fr.get("frame_index", idx))
            ts = float(fr.get("timestamp", 0.0))
            for det in fr.get("detections") or fr.get("items") or []:
                _add_det(det, fi, ts)
    elif isinstance(payload.get("items"), list):
        for idx, item in enumerate(payload["items"]):
            if isinstance(item, dict) and isinstance(item.get("detections"), list):
                fi = int(item.get("frame_index", idx))
                ts = float(item.get("timestamp", 0.0))
                for det in item["detections"]:
                    _add_det(det, fi, ts)
            else:
                _add_det(item, 0, 0.0)
    return rows, img_w, img_h


def _build_csv_export(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    cols = ["frame_index", "timestamp", "track_id", "label", "score",
            "x1", "y1", "x2", "y2", "width", "height", "source"]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _build_coco_zip_export(
    rows: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    stem: str,
    *,
    privacy_blur: bool = False,
    blur_labels: Sequence[str] = DEFAULT_PRIVACY_BLUR_LABELS,
    embedded_images: Optional[dict[int, tuple[str, bytes, int, int]]] = None,
) -> bytes:
    classes = sorted({r["label"] for r in rows})
    cat_map = {name: i + 1 for i, name in enumerate(classes)}
    categories = [{"id": cid, "name": name, "supercategory": "object"} for name, cid in cat_map.items()]

    embedded = embedded_images or {}
    frame_ids = sorted({r["frame_index"] for r in rows} | set(embedded.keys()))
    img_map = {fi: i + 1 for i, fi in enumerate(frame_ids)}
    images = []
    embedded_files: list[tuple[str, bytes]] = []
    for fi, iid in img_map.items():
        if fi in embedded:
            ext, img_bytes, ew, eh = embedded[fi]
            fname = f"frame_{fi:06d}{ext}"
            images.append({"id": iid, "file_name": fname, "width": ew, "height": eh})
            embedded_files.append((fname, img_bytes))
        else:
            images.append({"id": iid, "file_name": f"frame_{fi:06d}.jpg", "width": img_w, "height": img_h})

    annotations = []
    for idx, r in enumerate(rows, start=1):
        bw, bh = r["width"], r["height"]
        annotations.append({
            "id": idx,
            "image_id": img_map[r["frame_index"]],
            "category_id": cat_map[r["label"]],
            "bbox": [r["x1"], r["y1"], bw, bh],
            "area": round(bw * bh, 2),
            "iscrowd": 0,
            "score": r["score"],
            "segmentation": r["segmentation"],
        })

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    coco = {
        "info": {
            "description": f"VisionBrain v2 COCO export ({stem})",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "VisionBrain",
            "date_created": now_iso,
        },
        "licenses": [
            {"id": 1, "name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"}
        ],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    dataset_manifest: dict[str, Any] = {
        "classes": classes,
        "id_to_name": {str(cid): name for name, cid in cat_map.items()},
        "count": len(classes),
        "num_annotations": len(annotations),
        "num_images": len(images),
        "license": "Apache-2.0",
        "zero_agpl": True,
        "privacy_blur": bool(privacy_blur),
        "blur_labels": list(blur_labels) if privacy_blur else [],
    }
    if embedded_files:
        dataset_manifest["embedded_images"] = [fname for fname, _ in embedded_files]
    readme = (
        "VisionBrain v2 — Apache-2.0 RF-DETR Fine-Tuning Export (COCO 1.0)\n"
        "==================================================================\n\n"
        "Contents:\n"
        "  - _annotations.coco.json : Standard COCO 1.0 annotations\n"
        "  - class_names.json       : Flat JSON list of class names (RF-DETR compatible)\n"
        "  - dataset_manifest.json  : Category id map, counts, and license metadata\n\n"
        "Google Colab Quickstart (RF-DETR, Apache-2.0 licensed):\n"
        "  1. Extract this archive into dataset/train/ (and place matching\n"
        "     frame_XXXXXX.jpg images alongside _annotations.coco.json).\n"
        "  2. Install RF-DETR:\n"
        "       pip install -q rfdetr\n"
        "  3. Fine-tune:\n"
        "       from rfdetr import RFDETRBase\n"
        "       model = RFDETRBase()\n"
        "       model.train(dataset_dir='dataset', epochs=20, batch_size=4, lr=1e-4)\n"
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("_annotations.coco.json", json.dumps(coco, indent=2))
        zf.writestr("class_names.json", json.dumps(classes, indent=2))
        zf.writestr("dataset_manifest.json", json.dumps(dataset_manifest, indent=2))
        zf.writestr("README_COLAB.txt", readme)
        for fname, img_bytes in embedded_files:
            zf.writestr(fname, img_bytes)
    return out.getvalue()


def _resolve_contained_export_image(raw_img_ref: str, *, det_path: Optional[Path] = None) -> Optional[Path]:
    """Resolve *raw_img_ref* strictly inside RESULTS or det_path's parent, rejecting symlinks & oversized files."""
    cand = Path(raw_img_ref)
    if ".." in cand.parts:
        raise HTTPException(400, "Export image path must not contain parent traversal")
    if cand.is_symlink():
        raise HTTPException(400, "Export image path must not be a symlink")
    try:
        resolved = cand.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_file():
        return None
    allowed_roots = [RESULTS.resolve()]
    if det_path is not None:
        allowed_roots.append(det_path.resolve().parent)
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(400, "Export image path outside allowed results directory")
    # Reject symlinks on any component below the allowed root (never rejecting OS-level
    # ancestor symlinks such as macOS /var -> /private/var).
    raw_roots = [RESULTS] + ([det_path.parent] if det_path is not None else [])
    for raw_root in raw_roots:
        for base in (raw_root, raw_root.resolve()):
            if cand.is_relative_to(base):
                cur = base
                for part in cand.relative_to(base).parts:
                    cur = cur / part
                    if cur.is_symlink():
                        raise HTTPException(400, "Export image path must not traverse symlinks")
                break
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        raise HTTPException(400, "Unable to stat export image") from exc
    if size > _MAX_EXPORT_IMAGE_BYTES:
        raise HTTPException(400, "Export image exceeds maximum allowed size")
    return resolved


@app.post("/api/v2/export/dataset")
async def export_dataset_v2(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON body must be an object")

    fmt = str(body.get("format", "coco_zip")).strip().lower()
    if fmt not in ("coco_zip", "csv"):
        raise HTTPException(400, "format must be 'coco_zip' or 'csv'")

    try:
        min_conf = float(body.get("min_conf", 0.0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "min_conf must be a number") from exc
    if not (0.0 <= min_conf <= 1.0):
        raise HTTPException(400, "min_conf must be between 0.0 and 1.0")

    raw_classes = body.get("classes")
    class_filter: set[str] = set()
    if raw_classes is not None:
        if not isinstance(raw_classes, list) or not all(isinstance(c, str) for c in raw_classes):
            raise HTTPException(400, "classes must be a list of strings")
        class_filter = {c.strip().lower() for c in raw_classes if c.strip()}

    privacy_blur = body.get("privacy_blur", False)
    if not isinstance(privacy_blur, bool):
        raise HTTPException(400, "privacy_blur must be a boolean")

    raw_blur_labels = body.get("blur_labels")
    if raw_blur_labels is None:
        blur_labels = list(DEFAULT_PRIVACY_BLUR_LABELS)
    else:
        if not isinstance(raw_blur_labels, list) or not all(isinstance(c, str) for c in raw_blur_labels):
            raise HTTPException(400, "blur_labels must be a list of strings")
        blur_labels = [c.strip() for c in raw_blur_labels if c.strip()]

    job_id = body.get("job_id")
    job_image_path: Optional[Path] = None
    if job_id is not None:
        if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
            raise HTTPException(400, "Invalid job_id")
        det_path = _result_path(job_id, "json")
        job_rec = _jobs.get(job_id) or {}
        raw_img_ref = (job_rec.get("results") or {}).get("image")
        if fmt == "coco_zip" and isinstance(raw_img_ref, str) and raw_img_ref:
            job_image_path = _resolve_contained_export_image(raw_img_ref, det_path=det_path)
        try:
            raw = await asyncio.to_thread(det_path.read_text)
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(500, f"Invalid detection JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(500, "Detection JSON root must be an object")
        stem = f"visionbrain_{job_id}"
    elif "items" in body:
        if not isinstance(body["items"], list):
            raise HTTPException(400, "items must be a list")
        payload = body
        stem = "visionbrain_live"
    else:
        raise HTTPException(400, "Provide either 'job_id' or 'items'")

    inline_image_bytes: Optional[bytes] = None
    if fmt == "coco_zip" and body.get("image_b64") is not None:
        raw_b64 = body.get("image_b64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise HTTPException(400, "image_b64 must be a non-empty base64 string")
        max_b64_compact = (_MAX_EXPORT_IMAGE_BYTES * 4 // 3) + 4
        max_b64_raw = (_MAX_EXPORT_IMAGE_BYTES * 4 // 3) + 65536
        if len(raw_b64) > max_b64_raw + 128:
            raise HTTPException(400, "image_b64 exceeds allowed size")
        cleaned_b64 = raw_b64.split(",", 1)[1] if raw_b64.startswith("data:") and "," in raw_b64 else raw_b64
        if len(cleaned_b64) > max_b64_raw:
            raise HTTPException(400, "image_b64 exceeds allowed size")
        compact = "".join(cleaned_b64.split())
        if not compact or len(compact) > max_b64_compact:
            raise HTTPException(400, "image_b64 exceeds allowed size")
        try:
            if len(compact) > 65536:
                inline_image_bytes = await asyncio.to_thread(base64.b64decode, compact, validate=True)
            else:
                inline_image_bytes = base64.b64decode(compact, validate=True)
        except Exception as exc:
            raise HTTPException(400, "Invalid base64 image_b64") from exc
        if not inline_image_bytes or len(inline_image_bytes) > _MAX_EXPORT_IMAGE_BYTES:
            raise HTTPException(400, "image_b64 exceeds allowed size")

    rows, img_w, img_h = await asyncio.to_thread(
        _collect_export_rows, payload, min_conf, class_filter
    )
    if fmt == "csv":
        data = await asyncio.to_thread(_build_csv_export, rows)
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_detections.csv"'},
        )

    def _prepare_embedded_images() -> dict[int, tuple[str, bytes, int, int]]:
        raw_bytes: Optional[bytes] = inline_image_bytes
        if raw_bytes is None and job_image_path is not None:
            if job_image_path.is_symlink() or not job_image_path.is_file():
                raise ValueError("export image path unavailable")
            if job_image_path.stat().st_size > _MAX_EXPORT_IMAGE_BYTES:
                raise ValueError("export image exceeds allowed size")
            raw_bytes = job_image_path.read_bytes()
        if not raw_bytes:
            return {}
        target_fi = rows[0]["frame_index"] if rows else 0
        if isinstance(payload.get("frames"), list) and payload["frames"]:
            first_fr = payload["frames"][0]
            if isinstance(first_fr, dict):
                target_fi = int(first_fr.get("frame_index", 0))
        final_bytes = raw_bytes
        if privacy_blur:
            blur_items = _collect_raw_blur_items(payload, target_fi)
            final_bytes = apply_privacy_blur(raw_bytes, blur_items, blur_labels=blur_labels)
        ext, ew, eh = _inspect_image_meta(final_bytes)
        return {target_fi: (ext, final_bytes, ew, eh)}

    try:
        embedded_images = await asyncio.to_thread(_prepare_embedded_images)
    except Exception as exc:
        raise HTTPException(400, f"Invalid export image: {exc}") from exc

    data = await asyncio.to_thread(
        _build_coco_zip_export,
        rows,
        img_w,
        img_h,
        stem,
        privacy_blur=privacy_blur,
        blur_labels=blur_labels,
        embedded_images=embedded_images,
    )
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{stem}_coco_rfdetr.zip"'},
    )


# ── v2 Redacted Support Diagnostics (zero secrets, zero raw uploads/images) ───
_DIAG_SCHEMA_VERSION = "1.0"
_DIAG_REDACTED = "***"
_DIAG_SENSITIVE_KEYS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "key",
    "authorization",
    "cookie",
    "credential",
)
_DIAG_SAFE_BOOL_KEYS: frozenset[str] = frozenset({"has_key", "api_key_configured"})
_DIAG_MEDIA_KEYS: frozenset[str] = frozenset({
    "jpeg", "jpeg_b64", "jpeg_bytes", "image_b64", "image_bytes",
    "raw_frame", "frame_bytes", "pixel_data", "mask_data",
})
_DIAG_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>]+")
_DIAG_URL_SCHEME_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://")
_DIAG_FALLBACK_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/?#\s]+)@")
_DIAG_QUERY_SECRET_RE = re.compile(
    r"([?&][A-Za-z0-9_.-]*(?:token|secret|key|password|passwd|auth|cookie|credential|sig|signature)=)[^&#\s'\"]+",
    re.IGNORECASE,
)
_DIAG_QUOTED_HEADER_RE = re.compile(
    r"([\"'](?:set-cookie|cookie|authorization)[\"']\s*:\s*)(?:\"[^\"]*\"|'[^']*')",
    re.IGNORECASE,
)
_DIAG_UNQUOTED_HEADER_RE = re.compile(
    r"((?:^|[\r\n\s;])(?:set-cookie|cookie|authorization)\s*:\s*)[^\r\n]+",
    re.IGNORECASE,
)
_DIAG_AUTH_SCHEME_RE = re.compile(r"\b(Bearer|Basic|ApiKey|Token)\s+\S+", re.IGNORECASE)
_DIAG_INLINE_KV_RE = re.compile(
    r"([\"']?\b[A-Za-z0-9_.-]*(?:token|secret|password|passwd|api_key|apikey|credential|key)[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)",
    re.IGNORECASE,
)
_DIAG_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+", re.IGNORECASE)
_DIAG_B64_JPEG_RE = re.compile(r"(?<![A-Za-z0-9+/])/9j/[A-Za-z0-9+/=\r\n]{20,}")
_DIAG_ESCAPED_JPEG_RE = re.compile(r"\\xff\\xd8", re.IGNORECASE)


def _redact_diag_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        query = _DIAG_QUERY_SECRET_RE.sub(r"\1" + _DIAG_REDACTED, "?" + parts.query)[1:] if parts.query else ""
        if parts.username is not None or parts.password is not None:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = f":{parts.port}" if parts.port is not None else ""
            creds = "***:***" if parts.password is not None else "***"
            netloc = f"{creds}@{host}{port}"
        else:
            netloc = parts.netloc
        return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    except ValueError:
        def _mask(match: re.Match[str]) -> str:
            creds = "***:***" if ":" in match.group(2) else "***"
            return f"{match.group(1)}{creds}@"

        out = _DIAG_FALLBACK_USERINFO_RE.sub(_mask, url, count=1)
        return _DIAG_QUERY_SECRET_RE.sub(r"\1" + _DIAG_REDACTED, out)


def _redact_diag_string(text: str) -> str:
    raw = str(text)
    if "\xff\xd8" in raw or _DIAG_ESCAPED_JPEG_RE.search(raw):
        return "<redacted-binary-image>"
    out = _DIAG_DATA_URI_RE.sub("<redacted-image-data-uri>", raw)
    out = _DIAG_B64_JPEG_RE.sub("<redacted-jpeg-b64>", out)
    out = _DIAG_URL_RE.sub(lambda m: _redact_diag_url(m.group(0)), out)
    out = _DIAG_QUERY_SECRET_RE.sub(r"\1" + _DIAG_REDACTED, out)
    out = _DIAG_QUOTED_HEADER_RE.sub(r'\1"' + _DIAG_REDACTED + '"', out)
    out = _DIAG_UNQUOTED_HEADER_RE.sub(r"\1" + _DIAG_REDACTED, out)
    out = _DIAG_AUTH_SCHEME_RE.sub(lambda m: f"{m.group(1)} {_DIAG_REDACTED}", out)
    out = _DIAG_INLINE_KV_RE.sub(r"\1" + _DIAG_REDACTED, out)
    return out


def _redact_diag_value(obj: Any, *, _depth: int = 0) -> Any:
    if _depth >= 16:
        return "<redacted-depth-limit>"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return f"<redacted-bytes len={len(obj)}>"
    if isinstance(obj, str):
        return _redact_diag_string(obj)
    if isinstance(obj, Path):
        return _redact_diag_string(str(obj))
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            raw_key = str(k)
            low = raw_key.strip().lower()
            safe_key = _redact_diag_string(raw_key)
            if low in _DIAG_MEDIA_KEYS:
                cleaned[safe_key] = "<redacted-media>"
            elif low in _DIAG_SAFE_BOOL_KEYS and isinstance(v, bool):
                cleaned[safe_key] = v
            elif low and not _DIAG_URL_SCHEME_RE.match(low) and any(s in low for s in _DIAG_SENSITIVE_KEYS):
                cleaned[safe_key] = _DIAG_REDACTED
            else:
                cleaned[safe_key] = _redact_diag_value(v, _depth=_depth + 1)
        return cleaned
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_redact_diag_value(item, _depth=_depth + 1) for item in obj]
    return _redact_diag_string(repr(obj))


def _build_v2_diagnostics() -> dict[str, Any]:
    """Assemble a strictly redacted JSON-safe support diagnostics payload."""
    from . import __version__ as vb_version
    from . import gemma_inference as gi
    from .rfdetr_compat import APACHE_2_VARIANTS, mlx_vlm_rfdetr_available

    now = time.time()
    q = _queue()
    active_count = len(getattr(q, "_active", ()))
    queued_count = int(q.queued_count)
    capacity = int(getattr(q, "_capacity", service.max_jobs()))

    by_status: dict[str, int] = {}
    for job in list(_jobs.values()):
        st = str(job.get("status") or "unknown")
        by_status[st] = by_status.get(st, 0) + 1

    try:
        disk_root = WORK_DIR if WORK_DIR.exists() else Path.cwd()
        disk_free_mb = round(shutil.disk_usage(str(disk_root)).free / (1024.0 * 1024.0), 1)
    except OSError:
        disk_free_mb = 0.0

    try:
        vlm_settings = gi.load_vlm_settings()
        vlm_custom = gi.custom_backend_configured()
        # Never call gi.available_backend() here: its local fallback calls
        # loader.gemma4_record() -> _check_mlx(), which imports mlx/mlx_vlm and
        # probes network endpoints. Read only cached/config state instead.
        if vlm_custom:
            vlm_active = "custom"
        else:
            cached = getattr(gi, "_backend_cache", None)
            vlm_active = (cached[1] if cached and cached[1] else None) or "none"
    except Exception:
        vlm_settings = {"base_url": "", "model": "", "api_key": ""}
        vlm_custom = False
        vlm_active = "none"

    rf_mlx_ok = mlx_vlm_rfdetr_available()

    payload = {
        "schema_version": _DIAG_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_version": vb_version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "uptime_s": round(max(0.0, now - app.state.started_at), 3),
        "auth_enabled": service.token_enabled(),
        "queue": {
            "active": active_count,
            "queued": queued_count,
            "capacity": capacity,
            "total_jobs": len(_jobs),
            "by_status": by_status,
        },
        "disk_free_mb": disk_free_mb,
        "vlm_backend": {
            "backend": vlm_active,
            "custom_configured": vlm_custom,
            "base_url": vlm_settings.get("base_url", ""),
            "model": vlm_settings.get("model", ""),
            "has_key": bool(vlm_settings.get("api_key")),
        },
        "rfdetr_compat": {
            "mlx_vlm_available": rf_mlx_ok,
            "backend": "mlx_vlm" if rf_mlx_ok else "standalone_compat",
            "apache2_variants": sorted(APACHE_2_VARIANTS),
            "zero_agpl": True,
        },
    }
    return _redact_diag_value(payload)


def _build_v2_diagnostics_zip(bundle: dict[str, Any]) -> bytes:
    diag_json = json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False)
    readme = "\n".join(
        [
            "VisionBrain Support Diagnostics Bundle",
            "======================================",
            f"Schema Version : {bundle.get('schema_version', _DIAG_SCHEMA_VERSION)}",
            f"Generated (UTC): {bundle.get('timestamp_utc', '')}",
            f"Platform       : {bundle.get('platform', '')}",
            "",
            "Contents:",
            "- diagnostics.json : Redacted service health, queue stats, VLM & RF-DETR compat.",
            "- README.txt       : Bundle metadata and privacy guarantee.",
            "",
            "Privacy & Redaction Guarantee:",
            "- All tokens, API keys, secrets, passwords, cookies, and Authorization",
            "  headers are scrubbed (VB_TOKEN never leaves the server).",
            "- No uploaded files, raw images, or job stdout logs are included.",
            "",
        ]
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostics.json", diag_json.encode("utf-8"))
        zf.writestr("README.txt", readme.encode("utf-8"))
    return out.getvalue()


@app.get("/api/v2/diagnostics")
async def diagnostics_v2(format: str = "json") -> Response:
    fmt = str(format or "json").strip().lower()
    if fmt not in ("json", "zip"):
        raise HTTPException(400, "format must be 'json' or 'zip'")
    bundle = await asyncio.to_thread(_build_v2_diagnostics)
    if fmt == "zip":
        data = await asyncio.to_thread(_build_v2_diagnostics_zip, bundle)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="visionbrain-diagnostics.zip"'},
        )
    return JSONResponse(bundle)


# ── File serving ───────────────────────────────────────────────────────────────
@app.get("/api/job/{jid}/file/{kind}")
async def serve_file(jid: str, kind: str):
    return FileResponse(_result_path(jid, kind))


@app.get("/uploads/{fid}")
async def serve_upload(fid: str):
    # _find_upload skips sidecar directories and prefers the shortest name —
    # the raw matches[0] here once served the {fid}_stills dir as a 500.
    return FileResponse(str(_find_upload(fid)))


@app.get("/api/clips/{name}")
async def serve_clip(name: str) -> FileResponse:
    # sanitize_clip_name allows only [A-Za-z0-9_.-] + ".mp4" — no path
    # separators, no traversal; anything else is a 404.
    clean = _sanitize_clip_name(name)
    if clean is None:
        raise HTTPException(404)
    path = CLIPS / clean
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(str(path))


# ── Static + root ──────────────────────────────────────────────────────────────
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    p = STATIC_DIR / "index.html"
    if p.exists():
        # FileResponse streams from the threadpool; read_text() blocked the loop.
        return FileResponse(str(p), media_type="text/html")
    return HTMLResponse("<h1>VisionBrain</h1><p>index.html not found.</p>")


# ── Dev runner ─────────────────────────────────────────────────────────────────
def run(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    import threading
    import webbrowser
    import uvicorn

    if open_browser:
        def _open() -> None:
            time.sleep(1.4)
            webbrowser.open(f"http://{host}:{port}")
        threading.Thread(target=_open, daemon=True).start()

    app.state.started_at = time.time()
    uvicorn.run(app, host=host, port=port, log_level="warning")
