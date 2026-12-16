"""Gemma 4 inference — consolidated reasoning layer for VisionBrain.

Auto-selects across four backends:
  1. Custom OpenAI-compatible endpoint (~/.visionbrain/settings.json)
  2. Ollama (gemma4:e2b) — localhost
  3. Remote server (VB_REMOTE_GEMMA_URL, default http://100.72.41.118:8080)
  4. Local MLX (gemma-4-26b-a4b-it-4bit)
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import loader

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_MODEL = "gemma4:e2b"
OLLAMA_STOP_TOKENS = ["<end_of_turn>", "<eos>"]

_DEFAULT_REMOTE_BASE = "http://100.72.41.118:8080"
REMOTE_ENDPOINT = (
    f"{os.environ.get('VB_REMOTE_GEMMA_URL', _DEFAULT_REMOTE_BASE).strip().rstrip('/') or _DEFAULT_REMOTE_BASE}"
    "/v1/chat/completions"
)
REMOTE_MODEL = "mlx-community/gemma-4-26b-a4b-it-4bit"
LOCAL_HF_REPO = "mlx-community/gemma-4-26b-a4b-it-4bit"

OLLAMA_PROBE_TIMEOUT = 0.5
REMOTE_PROBE_TIMEOUT = 1.5
BACKEND_CACHE_TTL = 15.0
SETTINGS_DIR = Path.home() / ".visionbrain"

SYSTEM_PROMPT = (
    "You are a visual intelligence assistant helping operators analyze drone and camera "
    "footage. You have access to structured object detection data from vision AI models: "
    "bounding boxes with confidence scores, pixel-level segmentation masks with area fractions, "
    "object tracks across video frames (track IDs, centroid positions), and class labels "
    "(e.g. 'person', 'vehicle', 'building', 'animal'). Be specific, practical, and actionable. "
    "Focus on: activity and behavior patterns (unusual movement, loitering, isolation), site and "
    "infrastructure conditions (damage, obstruction, wear), terrain and environmental indicators, "
    "and anomalies requiring human attention. Keep reports concise but detailed enough to act on."
)

REPORT_STYLES: dict[str, str] = {
    "field": (
        "Write a detailed field report an operator can act on. Include: overview, key findings, "
        "objects/areas of concern with severity, and recommended actions. Be specific about "
        "locations, counts, and urgency."
    ),
    "brief": (
        "Write a one-paragraph summary suitable for a text message or phone call "
        "to the site manager. Include the most critical finding."
    ),
    "json": (
        "Write a structured JSON report with fields: overview (string), "
        "findings (list of {severity: string, description: string, location: string}), "
        "and actions (list of string). Output ONLY the JSON, no markdown."
    ),
}

_backend_cache: Optional[tuple[float, Optional[str]]] = None
_gemma_cache: dict = {}


# ── Custom backend settings ──────────────────────────────────────────────────

def settings_path() -> Path:
    return SETTINGS_DIR / "settings.json"


def load_vlm_settings(path: Optional[Path] = None) -> dict:
    settings = {"base_url": "", "model": "", "api_key": ""}
    p = path if path is not None else settings_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in settings:
                val = data.get(key, "")
                settings[key] = val if isinstance(val, str) else ""
    except (OSError, ValueError):
        pass
    return settings


def invalidate_backend_cache() -> None:
    global _backend_cache
    _backend_cache = None


def save_vlm_settings(
    base_url: str = "", model: str = "", api_key: str = "",
    clear_key: bool = False, path: Optional[Path] = None,
) -> dict:
    p = path if path is not None else settings_path()
    current = load_vlm_settings(path=p)
    if base_url:
        current["base_url"] = base_url
    if model:
        current["model"] = model
    if clear_key:
        current["api_key"] = ""
    elif api_key:
        current["api_key"] = api_key
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    invalidate_backend_cache()
    return {"base_url": current["base_url"], "model": current["model"], "api_key": ""}


def custom_backend_configured() -> bool:
    s = load_vlm_settings()
    return bool(s["base_url"].strip()) and bool(s["model"].strip())


# ── Backend probing (15s TTL cache + tight timeouts) ─────────────────────────

def _remote_base_url() -> str:
    env_url = os.environ.get("VB_REMOTE_GEMMA_URL", "").strip().rstrip("/")
    if env_url:
        return env_url[:-3] if env_url.endswith("/v1") else env_url
    return REMOTE_ENDPOINT.rsplit("/v1", 1)[0]


def _http_get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _probe_ollama() -> Optional[list[str]]:
    try:
        data = _http_get_json(f"{OLLAMA_BASE_URL}/api/tags", OLLAMA_PROBE_TIMEOUT)
        names = [m.get("name", "") for m in data.get("models", [])]
        if OLLAMA_MODEL in names or "gemma4:latest" in names:
            return names
    except Exception:
        pass
    return None


def _probe_remote() -> Optional[list[str]]:
    try:
        data = _http_get_json(f"{_remote_base_url()}/v1/models", REMOTE_PROBE_TIMEOUT)
        models = [m.get("id") for m in data.get("data", []) if m.get("id")]
        if any("gemma" in m.lower() for m in models):
            return models
    except Exception:
        pass
    return None


def available_backend(*, use_cache: bool = True) -> Optional[str]:
    """Check which Gemma backend is available (custom -> ollama -> remote -> local)."""
    global _backend_cache
    if custom_backend_configured():
        return "custom"
    now = time.monotonic()
    if use_cache and _backend_cache is not None and (now - _backend_cache[0]) < BACKEND_CACHE_TTL:
        return _backend_cache[1]
    found: Optional[str] = (
        "ollama" if _probe_ollama() is not None
        else "remote" if _probe_remote() is not None
        else "local" if loader.gemma4_record().is_cached
        else None
    )
    _backend_cache = (now, found)
    return found


def gemma_available() -> bool:
    return available_backend() is not None


def test_connection() -> dict:
    """Smoke test the active backend. Returns status dict."""
    backend = available_backend(use_cache=False)
    if backend == "custom":
        s = load_vlm_settings()
        return {
            "backend": "custom", "status": "configured",
            "base_url": s["base_url"], "model": s["model"], "has_key": bool(s["api_key"]),
            "note": "custom OpenAI-compatible endpoint saved; no network probe performed",
        }
    if backend == "ollama":
        names = _probe_ollama()
        if names is None:
            return {"backend": "ollama", "status": "error", "message": "Ollama unreachable"}
        return {
            "backend": "ollama", "status": "connected", "ollama_models": names,
            "gemma_ready": OLLAMA_MODEL in names or "gemma4:latest" in names,
        }
    if backend == "remote":
        models = _probe_remote()
        return (
            {"backend": "remote", "status": "connected", "models": models}
            if models is not None
            else {"backend": "remote", "status": "error", "message": "Remote unreachable"}
        )
    if backend == "local":
        return {"backend": "local", "status": "connected", "note": "local MLX weights"}
    return {"backend": None, "status": "unavailable"}


# ── Types, stats & prompt builders ───────────────────────────────────────────

@dataclass
class GemmaStats:
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    decode_ms: float


@dataclass
class GemmaResponse:
    text: str
    stats: GemmaStats


def _build_stats(
    prompt_tokens: int, generation_tokens: int, decode_ms: float, *,
    prompt_tps: Optional[float] = None, generation_tps: Optional[float] = None,
) -> GemmaStats:
    secs = decode_ms / 1000.0
    p_tok, g_tok = int(prompt_tokens or 0), int(generation_tokens or 0)
    return GemmaStats(
        prompt_tokens=p_tok, generation_tokens=g_tok,
        prompt_tps=round(prompt_tps, 1) if prompt_tps is not None else (round(p_tok / secs, 1) if secs > 0 else 0.0),
        generation_tps=round(generation_tps, 1) if generation_tps is not None else (round(g_tok / secs, 1) if secs > 0 else 0.0),
        decode_ms=round(decode_ms, 1),
    )


def _serialize_detections(detections: list[dict], compact: bool = True) -> str:
    if not detections:
        return "No detections available."
    parts = []
    for d in detections:
        lbl, sc = d.get("label", "?"), d.get("score", 0)
        tid = d.get("track_id", d.get("id", "?"))
        cx, cy = d.get("centroid_norm", {}).get("x", 0), d.get("centroid_norm", {}).get("y", 0)
        if compact:
            parts.append(f"{tid}/{lbl}/{sc:.2f}/({cx:.2f},{cy:.2f})")
        else:
            parts.append(
                f"  [{tid}] {lbl} | conf={sc:.2f} | centroid=({cx:.2f}, {cy:.2f}) "
                f"| area={d.get('area_fraction', 0):.3f} | region={d.get('image_region', 'unknown')}"
            )
    return ("[" + "], [".join(parts) + "]") if compact else "\n".join(parts)


def _serialize_frame_history(frames: list[dict], compact: bool = True) -> str:
    if not frames:
        return "No frame history."
    lines = []
    for frame in frames:
        fid, ts, dets = frame.get("frame_index", "?"), frame.get("timestamp", "?"), frame.get("detections", [])
        if not dets:
            lines.append(f"Frame {fid} (t={ts}s): no detections")
            continue
        objs = [
            (f"{d.get('track_id', d.get('id', '?'))}/{d.get('label', '?')}/"
             f"({d.get('centroid_norm', {}).get('x', 0):.2f},{d.get('centroid_norm', {}).get('y', 0):.2f})")
            if compact else
            (f"{d.get('track_id', d.get('id', '?'))}({d.get('label', 'unknown')}): "
             f"({d.get('centroid_norm', {}).get('x', 0):.2f},{d.get('centroid_norm', {}).get('y', 0):.2f})")
            for d in dets
        ]
        joined = ", ".join(objs)
        lines.append(f"Frame {fid} (t={ts}s): [{joined}]" if compact else f"Frame {fid} (t={ts}s): {joined}")
    return "\n".join(lines)


def _build_ask_prompt(
    question: str, *, detections: Optional[list[dict]] = None, frame_history: Optional[list[dict]] = None,
    image_path: Optional[str] = None, compact: bool = False, include_image_note: bool = True,
) -> str:
    sections = []
    if detections:
        sections.append(f"## Detections\n{_serialize_detections(detections, compact=compact)}")
    if frame_history:
        sections.append(f"## Frame tracking data\n{_serialize_frame_history(frame_history, compact=compact)}")
    if image_path and include_image_note:
        sections.append(f"## Image\n(image at {image_path} — analyze if provided)")
    sections.append(f"## Question\n{question}")
    return "\n\n".join(sections)


def _build_report_prompt(summary_text: str, report_type: str = "field") -> str:
    return f"## Analysis summary\n{summary_text}\n\n## Task\n{REPORT_STYLES.get(report_type, REPORT_STYLES['field'])}"


# ── Thin transport adapters ──────────────────────────────────────────────────

def _ollama_chat(messages: list[dict], *, max_tokens: int, temperature: float) -> tuple[str, dict, float]:
    t0 = time.perf_counter()
    payload = json.dumps({
        "model": OLLAMA_MODEL, "messages": messages, "stream": False, "think": False,
        "options": {"num_predict": max_tokens, "temperature": temperature, "stop": OLLAMA_STOP_TOKENS},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_ENDPOINT, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to connect to Ollama at {OLLAMA_ENDPOINT}: {e}") from e
    decode_ms = (time.perf_counter() - t0) * 1000.0
    msg = result.get("message", {})
    text = (msg.get("content") or "").strip()
    if not text:
        text = re.sub(
            r"^thinking process:?\s*", "",
            (msg.get("reasoning") or msg.get("reasoning_content") or "").strip(), flags=re.IGNORECASE,
        )
    usage = {"prompt_tokens": result.get("prompt_eval_count", 0), "completion_tokens": result.get("eval_count", 0)}
    return text, usage, decode_ms


def _openai_chat(
    url: str, model: str, messages: list[dict], *,
    max_tokens: int, temperature: float, api_key: str = "", label: str = "VLM endpoint",
) -> tuple[str, dict, float]:
    t0 = time.perf_counter()
    payload = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        snippet = (err_body or str(e.reason))[:200].replace("\n", " ")
        raise RuntimeError(f"{label} {url} returned HTTP {e.code}: {snippet}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to connect to {label} at {url}: {e}") from e
    latency_s = time.perf_counter() - t0
    try:
        result = json.loads(body)
        text = result["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Malformed response from {label} {url}: {e} — body: {body[:200].replace(chr(10), ' ')}") from e
    return (text or ""), result, latency_s


def _custom_chat(messages: list[dict], *, max_tokens: int, temperature: float) -> tuple[str, dict, float]:
    s = load_vlm_settings()
    base_url = s["base_url"].strip().rstrip("/")
    if not base_url or not s["model"].strip():
        raise RuntimeError(
            "Custom VLM backend not configured. Save base_url and model via save_vlm_settings() or POST /api/settings."
        )
    return _openai_chat(
        f"{base_url}/chat/completions", s["model"], messages,
        max_tokens=max_tokens, temperature=temperature, api_key=s["api_key"], label="Custom VLM endpoint",
    )


def _ensure_local_gemma(kv_bits: float = 3.5, kv_quant_scheme: str = "turboquant") -> dict:
    if "model" not in _gemma_cache:
        from mlx_vlm.utils import load as vlm_load
        from .mlx_compat import apply_all

        apply_all()
        print(f"Loading Gemma 4 26B ({LOCAL_HF_REPO}) via MLX...")
        t0 = time.perf_counter()
        model, processor = vlm_load(LOCAL_HF_REPO)
        print(f"  Loaded in {time.perf_counter() - t0:.1f}s")
        _gemma_cache.update(
            model=model, processor=processor,
            kv_config={"kv_bits": kv_bits, "kv_quant_scheme": kv_quant_scheme},
        )
    return _gemma_cache


def _dispatch_chat(
    backend: Optional[str], prompt_text: str, *, max_tokens: int, temperature: float,
    image_path: Optional[str] = None, kv_bits: float = 3.5, kv_quant_scheme: str = "turboquant",
) -> GemmaResponse:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}]
    if backend == "custom":
        text, res, lat_s = _custom_chat(messages, max_tokens=max_tokens, temperature=temperature)
        u = res.get("usage", {}) or {}
        return GemmaResponse(text, _build_stats(u.get("prompt_tokens", u.get("input_tokens", 0)),
                                                u.get("completion_tokens", u.get("output_tokens", 0)), lat_s * 1000.0))
    if backend == "ollama":
        text, u, decode_ms = _ollama_chat(messages, max_tokens=max_tokens, temperature=temperature)
        return GemmaResponse(text, _build_stats(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), decode_ms))
    if backend == "remote":
        text, res, lat_s = _openai_chat(
            f"{_remote_base_url()}/v1/chat/completions", REMOTE_MODEL, messages,
            max_tokens=max_tokens, temperature=temperature, label="Gemma 4 server",
        )
        u = res.get("usage", {}) or {}
        return GemmaResponse(text, _build_stats(
            u.get("input_tokens", u.get("prompt_tokens", 0)),
            u.get("output_tokens", u.get("completion_tokens", 0)),
            lat_s * 1000.0, prompt_tps=u.get("prompt_tps"), generation_tps=u.get("generation_tps"),
        ))
    if backend == "local":
        from mlx_vlm.generate import generate

        cache = _ensure_local_gemma(kv_bits=kv_bits, kv_quant_scheme=kv_quant_scheme)
        images = [image_path] if image_path and Path(image_path).exists() else None
        t0 = time.perf_counter()
        res = generate(
            cache["model"], cache["processor"], prompt_text,
            image=images, max_tokens=max_tokens, temperature=temperature, **cache["kv_config"],
        )
        return GemmaResponse(res.text, _build_stats(
            res.prompt_tokens, res.generation_tokens, (time.perf_counter() - t0) * 1000.0,
            prompt_tps=res.prompt_tps, generation_tps=res.generation_tps,
        ))
    raise RuntimeError(
        "No Gemma backend available. Configure a custom endpoint via save_vlm_settings(), "
        "or install Ollama, or ensure the remote server is reachable, or cache local Gemma 4 weights."
    )


# ── Public API ───────────────────────────────────────────────────────────────

def ask(
    question: str, *, detections: Optional[list[dict]] = None, frame_history: Optional[list[dict]] = None,
    image_path: Optional[str] = None, max_tokens: int = 512, temperature: float = 0.7,
    kv_bits: float = 3.5, kv_quant_scheme: str = "turboquant",
) -> GemmaResponse:
    """Ask a question about structured detection data or an image."""
    backend = available_backend()
    prompt = _build_ask_prompt(
        question, detections=detections, frame_history=frame_history, image_path=image_path,
        compact=(backend == "ollama"), include_image_note=(backend != "local"),
    )
    return _dispatch_chat(
        backend, prompt, max_tokens=max_tokens, temperature=temperature,
        image_path=image_path, kv_bits=kv_bits, kv_quant_scheme=kv_quant_scheme,
    )


def generate_report(
    summary_text: str, *, report_type: str = "field", max_tokens: int = 768,
    temperature: float = 0.7, kv_bits: float = 3.5, kv_quant_scheme: str = "turboquant",
) -> GemmaResponse:
    """Generate a written field report from analysis summary data."""
    backend = available_backend()
    return _dispatch_chat(
        backend, _build_report_prompt(summary_text, report_type=report_type),
        max_tokens=max_tokens, temperature=temperature, kv_bits=kv_bits, kv_quant_scheme=kv_quant_scheme,
    )


def unload_gemma() -> None:
    """Release Gemma 4 from model cache to free RAM (local MLX backend only)."""
    _gemma_cache.clear()
    try:
        import mlx.core as mx
        mx.metal.reset()
    except ImportError:
        pass
    print("Gemma 4 unloaded, memory freed.")
