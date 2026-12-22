import os
import re
import json
import time
import uuid
import base64
import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from urllib.parse import quote

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def load_dotenv(path: Path) -> None:
    """Tiny .env loader (no external dependency). Existing env vars win."""
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception as exc:  # pragma: no cover
        logging.warning("Failed to load .env: %s", exc)


ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

TAILSCALE_IP = os.getenv("TAILSCALE_IP", "0.0.0.0")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY", "")

NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
GEMINI_NATIVE_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_BASE = "https://api.groq.com/openai/v1"
POLLINATIONS_TEXT_URL = "https://text.pollinations.ai/openai"
KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KILO_API_KEY = os.getenv("KILO_API_KEY", "")
FREEAI_BASE = "https://api.free.ai/v1"

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_OWNER = os.getenv("GITHUB_OWNER", "KohirLyakajiNikhil")
GITHUB_REPO_APP = os.getenv("GITHUB_REPO_APP", "target-android-app")
GITHUB_REPO_WEB = os.getenv("GITHUB_REPO_WEB", "web-dashboard")
GITHUB_REPO_CONTROLLER = os.getenv("GITHUB_REPO_CONTROLLER", "zero-pc-app")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
WEB_DIR = Path(os.getenv("WEB_DIR", str(Path.home() / "web-dashboard")))
DEV_REPOS = [
    r.strip()
    for r in os.getenv("DEV_REPOS", f"{GITHUB_REPO_APP},{GITHUB_REPO_CONTROLLER}").split(",")
    if r.strip()
]
HUB_VERSION = "3.4"

# GitHub status is polled every 5 s by the app's Build tab. Cache it so a single
# poll doesn't fan out into five GitHub API calls per client, and use a much
# longer cache when there is no token (unauthenticated GitHub = 60 req/hour).
STATUS_CACHE_SECONDS = float(os.getenv("STATUS_CACHE_SECONDS", "10"))
STATUS_CACHE_SECONDS_ANON = float(os.getenv("STATUS_CACHE_SECONDS_ANON", "600"))
MODELS_CACHE_SECONDS = float(os.getenv("MODELS_CACHE_SECONDS", "300"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("zero-pc-hub")

app = FastAPI(title="Zero-PC Hub", version=HUB_VERSION)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    client = request.client
    client_str = f"{client.host}:{client.port}" if client else "unknown"
    try:
        response = await call_next(request)
        dur_ms = int((time.time() - start) * 1000)
        log.info(
            "HTTP %s %s -> %s in %sms client=%s",
            request.method,
            request.url.path,
            response.status_code,
            dur_ms,
            client_str,
        )
        return response
    except Exception as exc:
        dur_ms = int((time.time() - start) * 1000)
        log.error(
            "HTTP %s %s -> ERROR %s in %sms client=%s",
            request.method,
            request.url.path,
            type(exc).__name__,
            dur_ms,
            client_str,
        )
        raise

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

_thread_local = threading.local()


def http() -> requests.Session:
    """One keep-alive requests.Session per worker thread."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _thread_local.session = sess
    return sess


def update_env_file(updates: Dict[str, str]) -> None:
    """Update keys in .env preserving other content."""
    lines: List[str] = []
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    new_lines: List[str] = []
    for raw in lines:
        if "=" in raw and not raw.strip().startswith("#"):
            key = raw.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(raw)
    for key, value in remaining.items():
        new_lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, 0o600)
    except Exception:
        pass


def error_text(resp: requests.Response, limit: int = 700) -> str:
    """Pull the most useful human message out of an upstream error response."""
    try:
        data = resp.json()
    except Exception:
        text = (resp.text or "").strip()
        return text[:limit] or f"HTTP {resp.status_code}"
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or err
            return str(msg)[:limit]
        if isinstance(err, list) and err:
            first = err[0]
            if isinstance(first, dict):
                inner = first.get("error") if isinstance(first.get("error"), dict) else first
                return str(inner.get("message") or inner)[:limit]
            return str(first)[:limit]
        if isinstance(err, str) and err:
            return err[:limit]
        for key in ("detail", "message"):
            val = data.get(key)
            if isinstance(val, str) and val:
                return val[:limit]
            if isinstance(val, (dict, list)) and val:
                return str(val)[:limit]
    if isinstance(data, list) and data and isinstance(data[0], dict):
        first = data[0]
        inner = first.get("error") if isinstance(first.get("error"), dict) else first
        return str(inner.get("message") or inner)[:limit]
    return str(data)[:limit]


def github_headers() -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def github_request(method: str, url: str, **kwargs) -> requests.Response:
    timeout = kwargs.pop("timeout", 25)
    return http().request(method, url, headers=github_headers(), timeout=timeout, **kwargs)


def github_error_detail(resp: requests.Response) -> str:
    return error_text(resp)


def nvidia_error_detail(resp: requests.Response) -> str:
    return error_text(resp)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def extract_assistant(data: Dict[str, Any]) -> Dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        return {"content": "", "reasoning": "", "finish_reason": None}
    choice = choices[0] or {}
    msg = choice.get("message") or {}
    content = _content_text(msg.get("content"))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
    }


# ----------------------------------------------------------------------------
# LLM providers
# ----------------------------------------------------------------------------

def post_llm(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int, label: str) -> Dict[str, Any]:
    try:
        resp = http().post(url, headers=headers, json=payload, timeout=timeout)
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail=f"{label} API timed out. Try again or pick a smaller model.")
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"{label} API request failed: {exc}")
    if resp.status_code != 200:
        detail = error_text(resp)
        code = resp.status_code if 400 <= resp.status_code < 500 else 502
        raise HTTPException(status_code=code, detail=f"{label}: {detail}")
    try:
        data = resp.json()
    except Exception:
        raise HTTPException(status_code=502, detail=f"Invalid JSON from {label} API")
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail=f"Unexpected response from {label} API")
    return data


def call_nvidia_chat(payload: Dict[str, Any], timeout: int = 180) -> Dict[str, Any]:
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=400, detail="NVIDIA API key is not configured on the server. Open Settings and add it.")
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Accept": "application/json"}
    return post_llm(f"{NVIDIA_BASE}/chat/completions", payload, headers, timeout, "NVIDIA")


def call_pollinations_chat(payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    p = dict(payload)
    p["model"] = "openai-fast"
    headers = {"Accept": "application/json"}
    if POLLINATIONS_API_KEY:
        headers["Authorization"] = f"Bearer {POLLINATIONS_API_KEY}"
    # Pollinations' anonymous pool occasionally routes to a backend with a
    # broken model alias ("Invalid model or alias"); a quick retry usually
    # lands on a healthy one.
    last_exc: Optional[HTTPException] = None
    for attempt in range(3):
        try:
            return post_llm(POLLINATIONS_TEXT_URL, p, headers, timeout, "Pollinations")
        except HTTPException as exc:
            last_exc = exc
            msg = str(exc.detail)
            if "Invalid model or alias" not in msg:
                raise
            time.sleep(0.6)
    raise last_exc or HTTPException(status_code=502, detail="Pollinations API failed")


def call_openrouter_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="OpenRouter API key is not configured. Create a free key at openrouter.ai/keys and add it in Settings.",
        )
    p = dict(payload)
    p["model"] = model
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://github.com/KohirLyakajiNikhil/zero-pc-hub",
        "X-Title": "Zero-PC Hub",
    }
    return post_llm(f"{OPENROUTER_BASE}/chat/completions", p, headers, timeout, "OpenRouter")


def call_gemini_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="Google Gemini API key is not configured. Get a free key at aistudio.google.com/apikey and add it in Settings.",
        )
    p = dict(payload)
    p["model"] = model
    headers = {"Authorization": f"Bearer {GEMINI_API_KEY}"}
    return post_llm(f"{GEMINI_BASE}/chat/completions", p, headers, timeout, "Gemini")


def call_groq_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="Groq API key is not configured. Create a free key at console.groq.com/keys and add it in Settings.",
        )
    p = dict(payload)
    p["model"] = model
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    return post_llm(f"{GROQ_BASE}/chat/completions", p, headers, timeout, "Groq")


def call_freeai_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    p = dict(payload)
    p["model"] = model
    headers = {"Accept": "application/json"}
    return post_llm(f"{FREEAI_BASE}/chat/completions", p, headers, timeout, "Free.ai")


def call_kilo_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    p = dict(payload)
    p["model"] = model
    headers = {"Accept": "application/json"}
    if KILO_API_KEY:
        headers["Authorization"] = f"Bearer {KILO_API_KEY}"
    return post_llm(f"{KILO_BASE}/chat/completions", p, headers, timeout, "Kilo Gateway")


def dispatch_chat(payload: Dict[str, Any], model: str, timeout: int = 180) -> Dict[str, Any]:
    """Route a chat request to the right provider based on the model id prefix.

    NVIDIA model ids have no Zero-PC prefix (e.g. nvidia/nemotron-3.5-super-vl-120b-a12b),
    so anything without one of the provider prefixes below goes to NVIDIA.
    """
    m = (model or "").strip()
    if m.startswith("pollinations/"):
        return call_pollinations_chat(payload, timeout=timeout)
    if m.startswith("openrouter/"):
        return call_openrouter_chat(payload, m.split("/", 1)[1], timeout=timeout)
    if m.startswith("gemini/"):
        return call_gemini_chat(payload, m.split("/", 1)[1], timeout=timeout)
    if m.startswith("groq/"):
        return call_groq_chat(payload, m.split("/", 1)[1], timeout=timeout)
    if m.startswith("kilo/"):
        return call_kilo_chat(payload, m.split("/", 1)[1], timeout=timeout)
    if m.startswith("freeai/"):
        return call_freeai_chat(payload, m.split("/", 1)[1], timeout=timeout)
    return call_nvidia_chat(payload, timeout=timeout)


def apply_effort(payload: Dict[str, Any], effort: Optional[str]) -> Dict[str, Any]:
    """Attach a reasoning-effort hint to the payload for providers that support it.

    NVIDIA Build and OpenRouter both accept `reasoning_effort` (none/low/medium/high).
    Other providers ignore unknown fields gracefully.
    """
    if effort and effort != "none":
        p = dict(payload)
        p["reasoning_effort"] = effort
        return p
    return payload


def trigger_workflow(repo: str, workflow: str) -> Dict[str, Any]:
    if not GITHUB_TOKEN:
        raise HTTPException(status_code=400, detail="GitHub token is not configured on the server. Open Settings and add a PAT with Actions + Contents read/write.")
    url = f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/actions/workflows/{workflow}/dispatches"
    try:
        resp = github_request("POST", url, json={"ref": "main"})
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"GitHub request failed: {exc}")
    if resp.status_code == 204:
        invalidate_status_cache()
        return {"ok": True, "repo": repo, "workflow": workflow, "url": f"https://github.com/{GITHUB_OWNER}/{repo}/actions"}
    if resp.status_code in (401, 403):
        raise HTTPException(
            status_code=resp.status_code,
            detail=(
                "GitHub rejected the token (HTTP %s): %s. Update the GitHub PAT in Settings "
                "(needs Actions: Read and write + Contents: Read and write)." % (resp.status_code, github_error_detail(resp))
            ),
        )
    raise HTTPException(status_code=resp.status_code if resp.status_code >= 400 else 502, detail=github_error_detail(resp))


# ----------------------------------------------------------------------------
# Models catalog (NVIDIA + free providers)
# ----------------------------------------------------------------------------

NON_CHAT_HINTS = (
    "embed", "rerank", "clip", "detector", "pii", "decider", "decision",
    "guard", "safety", "nemoretriever", "calibrat", "translate",
    "topic-control", "nvclip",
)

# Put models known to answer quickly near the top of the picker. This is only
# an ordering preference — nothing is pruned here. Whether a model is usable is
# decided dynamically by the ping sweep ("Ping & refresh" in the app / hub UI),
# which records per-model health and hides unreachable models from `chat` until
# a later ping succeeds again.
_NVIDIA_CHAT_FIRST = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "thinkingmachines/inkling-2-mini",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
]

_NVIDIA_FALLBACK_CHAT = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "thinkingmachines/inkling-2-mini",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
]

_OPENROUTER_FALLBACK_FREE = [
    "prime-intellect/intellect-4:free",
    "scaledown/toolcall-fast:free",
    "~recursive/flint-latest:free",
    "recursive/flint-v1.1:free",
    "scaledown/toolcall:free",
    "liquid/lfm-3-1.7b:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "~z-ai/glm-latest:free",
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]

_GEMINI_FALLBACK_CHAT = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
]

_GROQ_FALLBACK_CHAT = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "moonshotai/kimi-k2-instruct",
]

# Keyless free providers. Like everything else in the catalog these are only
# fallbacks if the provider's live /models endpoint is unreachable; live ping
# results decide which ones actually appear in the chat list.
_KILO_FALLBACK_FREE = [
    "kilo-auto/free",
    "upstage/solar-mini-4-5-free",
    "prime-intellect/intellect-4:free",
    "~recursive/flint-latest:free",
    "recursive/flint-v1.1:free",
    "liquid/lfm-3-1.7b:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "openrouter/free",
    "reflection/beam-contributor",
    "stealth/glyph-cluster",
]

_FREEAI_FALLBACK_CHAT = ["auto", "auto-coding", "auto-reasoning"]

_models_lock = threading.Lock()
_models_cache: Dict[str, Any] = {"ts": 0.0, "data": None}

# ----------------------------------------------------------------------------
# Model health (ping sweep) — models are added/removed from the chat list based
# on their ping result, persisted in model_health.json across restarts.
# ----------------------------------------------------------------------------

HEALTH_FILE = BASE_DIR / "model_health.json"
PING_TIMEOUT = float(os.getenv("MODEL_PING_TIMEOUT", "20"))
PING_WORKERS = int(os.getenv("MODEL_PING_WORKERS", "6"))

_health_lock = threading.RLock()
_health: Dict[str, Any] = {
    "running": False,
    "started_at": 0.0,
    "finished_at": 0.0,
    "total": 0,
    "done": 0,
    "results": {},  # model id -> {"ok": bool, "ms": int, "checked_at": float, "error": str}
}


def _load_health() -> None:
    if not HEALTH_FILE.exists():
        return
    try:
        raw = json.loads(HEALTH_FILE.read_text(encoding="utf-8"))
        results = raw.get("results") if isinstance(raw, dict) else raw
        if not isinstance(results, dict):
            return
        clean: Dict[str, Dict[str, Any]] = {}
        for mid, r in results.items():
            if not isinstance(r, dict):
                continue
            clean[str(mid)] = {
                "ok": bool(r.get("ok")),
                "ms": int(r.get("ms") or 0),
                "checked_at": float(r.get("checked_at") or 0.0),
                "error": str(r.get("error") or "")[:240],
            }
        with _health_lock:
            _health["results"] = clean
            _health["finished_at"] = max((r["checked_at"] for r in clean.values()), default=0.0)
    except Exception as exc:
        log.warning("Could not load model health file: %s", exc)


def _save_health_locked() -> None:
    """Write health results to disk. Caller must hold _health_lock."""
    try:
        payload = {"results": _health["results"]}
        tmp = HEALTH_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(HEALTH_FILE)
    except Exception as exc:
        log.warning("Could not save model health file: %s", exc)


def _health_snapshot() -> Dict[str, Any]:
    with _health_lock:
        results = {k: dict(v) for k, v in _health["results"].items()}
        checked = max((r["checked_at"] for r in results.values()), default=0.0)
        return {
            "running": bool(_health["running"]),
            "done": int(_health["done"]),
            "total": int(_health["total"]),
            "started_at": float(_health["started_at"]),
            "finished_at": float(_health["finished_at"]),
            "checked_at": float(checked),
            "results": results,
        }


def _ping_one(entry: Dict[str, Any]) -> Dict[str, Any]:
    mid = entry["id"]
    started = time.time()
    payload = {
        "model": mid,
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": False,
    }
    try:
        data = dispatch_chat(payload, mid, timeout=PING_TIMEOUT)
        if not isinstance(data.get("choices"), list) or not data.get("choices"):
            raise HTTPException(status_code=502, detail="upstream returned no choices")
        res = {"ok": True, "ms": int((time.time() - started) * 1000), "checked_at": time.time(), "error": ""}
    except HTTPException as exc:
        res = {"ok": False, "ms": int((time.time() - started) * 1000), "checked_at": time.time(), "error": str(exc.detail)[:240]}
    except Exception as exc:
        res = {"ok": False, "ms": int((time.time() - started) * 1000), "checked_at": time.time(), "error": str(exc)[:240]}
    log.info("ping %s -> %s in %sms%s", mid, "ok" if res["ok"] else "FAIL", res["ms"], "" if res["ok"] else " (" + res["error"][:120] + ")")
    return res


def _run_health_sweep(entries: List[Dict[str, Any]]) -> None:
    try:
        with ThreadPoolExecutor(max_workers=max(1, PING_WORKERS), thread_name_prefix="ping") as pool:
            futs = {pool.submit(_ping_one, e): e["id"] for e in entries}
            for fut in as_completed(futs):
                mid = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # pragma: no cover
                    res = {"ok": False, "ms": 0, "checked_at": time.time(), "error": str(exc)[:240]}
                with _health_lock:
                    _health["results"][mid] = res
                    _health["done"] = int(_health["done"]) + 1
                    _save_health_locked()
    finally:
        with _health_lock:
            _health["running"] = False
            _health["finished_at"] = time.time()
        invalidate_models_cache()
        log.info("model ping sweep finished")


def start_health_sweep() -> Dict[str, Any]:
    snapshot = _health_snapshot()
    if snapshot["running"]:
        return snapshot
    catalog = fetch_catalog(force=True)
    entries = [e for e in catalog.get("entries", []) if e.get("chat", True)]
    with _health_lock:
        if _health["running"]:
            return _health_snapshot()
        _health["running"] = True
        _health["started_at"] = time.time()
        _health["finished_at"] = 0.0
        _health["done"] = 0
        _health["total"] = len(entries)
    log.info("model ping sweep started for %d models (timeout %ss, %d workers)", len(entries), PING_TIMEOUT, PING_WORKERS)
    threading.Thread(target=_run_health_sweep, args=(entries,), name="model-ping", daemon=True).start()
    return _health_snapshot()


def reset_health() -> Dict[str, Any]:
    with _health_lock:
        _health["results"] = {}
        _health["finished_at"] = 0.0
        _health["done"] = 0
        _health["total"] = 0
        _save_health_locked()
    invalidate_models_cache()
    return _health_snapshot()


_load_health()


def is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(hint in low for hint in NON_CHAT_HINTS)


def _entry(mid: str, provider: str, label: str, free: bool = False, chat: bool = True,
           note: str = "", context: Optional[int] = None) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": mid,
        "provider": provider,
        "label": label or mid,
        "free": bool(free),
        "chat": bool(chat),
    }
    if note:
        row["note"] = note
    if context:
        row["context"] = int(context)
    return row


def fetch_nvidia_entries() -> List[Dict[str, Any]]:
    if not NVIDIA_API_KEY:
        return []
    ids: List[str] = []
    try:
        r = http().get(
            f"{NVIDIA_BASE}/models",
            headers={"Authorization": f"Bearer {NVIDIA_API_KEY}", "Accept": "application/json"},
            timeout=25,
        )
        if r.status_code == 200:
            ids = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
        else:
            log.warning("NVIDIA models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("NVIDIA models list error: %s", exc)
    if not ids:
        ids = list(_NVIDIA_FALLBACK_CHAT)
    # Put verified-fast models at the top of the picker, then the rest.
    ordered = [mid for mid in _NVIDIA_CHAT_FIRST if mid in ids]
    ordered += [mid for mid in ids if mid not in ordered]
    return [_entry(mid, "nvidia", mid, free=False, chat=is_chat_model(mid)) for mid in ordered]


def fetch_openrouter_entries() -> List[Dict[str, Any]]:
    if not OPENROUTER_API_KEY:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        r = http().get(f"{OPENROUTER_BASE}/models", headers={"Accept": "application/json"}, timeout=25)
        if r.status_code == 200:
            for m in r.json().get("data", []):
                mid = m.get("id") or ""
                if not mid.endswith(":free"):
                    continue
                arch = m.get("architecture") or {}
                outs = [str(x).lower() for x in (arch.get("output_modalities") or [])]
                if outs and "text" not in outs:
                    continue
                rows.append(_entry(
                    f"openrouter/{mid}", "openrouter", m.get("name") or mid,
                    free=True, context=m.get("context_length"),
                ))
        else:
            log.warning("OpenRouter models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("OpenRouter models list error: %s", exc)
    if not rows:
        rows = [_entry(f"openrouter/{mid}", "openrouter", mid, free=True) for mid in _OPENROUTER_FALLBACK_FREE]
    return rows


def _is_gemini_chat_model(mid: str, methods: List[str]) -> bool:
    low = mid.lower()
    if "generatecontent" not in [str(x).lower() for x in methods]:
        return False
    exclude = ("embedding", "aqa", "imagen", "veo", "tts", "audio", "live", "learnlm", "image")
    return not any(x in low for x in exclude)


def fetch_gemini_entries() -> List[Dict[str, Any]]:
    if not GEMINI_API_KEY:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        r = http().get(
            f"{GEMINI_NATIVE_BASE}/models",
            params={"key": GEMINI_API_KEY, "pageSize": 200},
            timeout=25,
        )
        if r.status_code == 200:
            for m in r.json().get("models", []):
                name = m.get("name") or ""
                mid = name.split("/", 1)[1] if name.startswith("models/") else name
                if not mid or not _is_gemini_chat_model(mid, m.get("supportedGenerationMethods") or []):
                    continue
                rows.append(_entry(
                    f"gemini/{mid}", "gemini", m.get("displayName") or mid,
                    free=True, context=m.get("inputTokenLimit"),
                ))
        else:
            log.warning("Gemini models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("Gemini models list error: %s", exc)
    if not rows:
        rows = [_entry(f"gemini/{mid}", "gemini", mid, free=True) for mid in _GEMINI_FALLBACK_CHAT]
    return rows


def _is_groq_chat_model(mid: str) -> bool:
    low = mid.lower()
    if not low:
        return False
    exclude = ("whisper", "tts", "playai", "guard", "embed", "rerank", "safety", "moderation", "prompt-guard")
    return not any(x in low for x in exclude)


def fetch_groq_entries() -> List[Dict[str, Any]]:
    if not GROQ_API_KEY:
        return []
    rows: List[Dict[str, Any]] = []
    try:
        r = http().get(
            f"{GROQ_BASE}/models",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Accept": "application/json"},
            timeout=25,
        )
        if r.status_code == 200:
            for m in r.json().get("data", []):
                mid = m.get("id") or ""
                if not mid or not _is_groq_chat_model(mid):
                    continue
                if m.get("active") is False:
                    continue
                rows.append(_entry(
                    f"groq/{mid}", "groq", mid, free=True,
                    context=m.get("context_window") or m.get("context_length"),
                ))
        else:
            log.warning("Groq models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("Groq models list error: %s", exc)
    if not rows:
        rows = [_entry(f"groq/{mid}", "groq", mid, free=True) for mid in _GROQ_FALLBACK_CHAT]
    return rows


def fetch_kilo_entries() -> List[Dict[str, Any]]:
    """Keyless free models on Kilo Gateway (ai-gateway.kilo.ai)."""
    rows: List[Dict[str, Any]] = []
    try:
        headers = {"Accept": "application/json"}
        if KILO_API_KEY:
            headers["Authorization"] = f"Bearer {KILO_API_KEY}"
        r = http().get(f"{KILO_BASE}/models", headers=headers, timeout=25)
        if r.status_code == 200:
            for m in r.json().get("data", []):
                mid = m.get("id") or ""
                if not mid or not m.get("isFree"):
                    continue
                low = mid.lower()
                # scaledown/toolcall* only exists to emit tool calls and rejects normal chat.
                if "toolcall" in low:
                    continue
                arch = m.get("architecture") or {}
                ins = [str(x).lower() for x in (arch.get("input_modalities") or [])]
                outs = [str(x).lower() for x in (arch.get("output_modalities") or [])]
                if outs and "text" not in outs:
                    continue
                if ins and "text" not in ins:
                    continue
                rows.append(_entry(
                    f"kilo/{mid}", "kilo", m.get("name") or mid, free=True,
                    context=m.get("context_length"),
                    note="Kilo Gateway free tier (keyless; ~200 requests/hour per IP)",
                ))
        else:
            log.warning("Kilo models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("Kilo models list error: %s", exc)
    if not rows:
        rows = [
            _entry(f"kilo/{mid}", "kilo", mid, free=True, note="Kilo Gateway free tier (keyless)")
            for mid in _KILO_FALLBACK_FREE
        ]
    return rows


_FREEAI_LABELS = {
    "auto": "Free.ai Auto (Qwen4 35B · general chat)",
    "auto-coding": "Free.ai Auto Coding (Qwen4 35B · code & agents)",
    "auto-reasoning": "Free.ai Auto Reasoning (Qwen4 35B Thinking)",
}


def fetch_freeai_entries() -> List[Dict[str, Any]]:
    """Keyless free models on Free.ai. Its /models endpoint lists many aliases of
    the same free Qwen4 35B engine, so expose the three useful distinct selectors."""
    available: Dict[str, Dict[str, Any]] = {}
    try:
        r = http().get(f"{FREEAI_BASE}/models", headers={"Accept": "application/json"}, timeout=25)
        if r.status_code == 200:
            for m in r.json().get("data", []):
                mid = m.get("id") or ""
                if mid:
                    available[mid] = m
        else:
            log.warning("Free.ai models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("Free.ai models list error: %s", exc)
    ids = [mid for mid in _FREEAI_FALLBACK_CHAT if (not available or mid in available)]
    if not ids:
        ids = list(_FREEAI_FALLBACK_CHAT)
    return [
        _entry(
            f"freeai/{mid}", "freeai", _FREEAI_LABELS.get(mid, mid), free=True,
            context=(available.get(mid) or {}).get("context_length"),
            note="Free.ai keyless free tier (Qwen4 35B engine)",
        )
        for mid in ids
    ]


def build_catalog() -> Dict[str, Any]:
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="catalog") as pool:
        futs = [
            pool.submit(fetch_nvidia_entries),
            pool.submit(fetch_openrouter_entries),
            pool.submit(fetch_gemini_entries),
            pool.submit(fetch_groq_entries),
            pool.submit(fetch_kilo_entries),
            pool.submit(fetch_freeai_entries),
        ]
        nv, orows, gmrow, grq, krows, farows = [f.result() for f in futs]

    poll_note = (
        "No key needed. Anonymous tier: ~1 reply every 45 seconds per network; "
        "a free Pollinations API key raises the limit."
    )
    if POLLINATIONS_API_KEY:
        poll_note = "Free via Pollinations with your API key."
    poll_rows = [
        _entry("pollinations/openai-fast", "pollinations", "OpenAI Fast (GPT-6 Luna) · Pollinations", free=True, note=poll_note),
    ]

    # Keyless free providers come first so they are visible without pinging,
    # followed by the configured key-based providers and NVIDIA.
    entries: List[Dict[str, Any]] = krows + farows + poll_rows + orows + gmrow + grq + nv

    # Apply ping-based health: a model whose last ping failed is removed from
    # `chat` (but stays in `all`); pinged-and-healthy models are ordered by
    # latency, then never-pinged models in catalog order. Because the sweep
    # pings every chat-capable entry (including unhealthy ones), a model that
    # recovers is automatically re-added on the next ping.
    health = _health_snapshot()
    results = health["results"]
    for e in entries:
        h = results.get(e["id"])
        if h is not None:
            e["healthy"] = bool(h["ok"])
            e["ping_ms"] = int(h["ms"])
            if not h["ok"] and h.get("error"):
                e["ping_error"] = h["error"]

    candidates = [e for e in entries if e.get("chat", True)]
    healthy = [e for e in candidates if results.get(e["id"], {}).get("ok") is True]
    healthy.sort(key=lambda e: int(results[e["id"]].get("ms") or 0))
    unchecked = [e for e in candidates if e["id"] not in results]
    unhealthy_ids = [e["id"] for e in candidates if results.get(e["id"], {}).get("ok") is False]

    chat_entries = healthy + unchecked
    chat_ids = [e["id"] for e in chat_entries]
    all_ids = [e["id"] for e in entries]
    default = DEFAULT_MODEL if DEFAULT_MODEL in chat_ids else (chat_ids[0] if chat_ids else DEFAULT_MODEL)

    providers = [
        {
            "id": "nvidia", "label": "NVIDIA Build", "configured": bool(NVIDIA_API_KEY),
            "free": False, "chat_count": sum(1 for e in nv if e.get("chat", True)),
            "note": "Uses the NVIDIA Build API key (nvapi-...).",
        },
        {
            "id": "openrouter", "label": "OpenRouter free models", "configured": bool(OPENROUTER_API_KEY),
            "free": True, "chat_count": len(orows),
            "note": "Free key at openrouter.ai/keys. Free models allow 20 req/min with a daily cap.",
        },
        {
            "id": "gemini", "label": "Google Gemini", "configured": bool(GEMINI_API_KEY),
            "free": True, "chat_count": len(gmrow),
            "note": "Free key at aistudio.google.com/apikey. Free tier has per-minute and daily quotas.",
        },
        {
            "id": "groq", "label": "Groq", "configured": bool(GROQ_API_KEY),
            "free": True, "chat_count": len(grq),
            "note": "Free key at console.groq.com/keys. Very fast open-source models with a generous free tier.",
        },
        {
            "id": "pollinations", "label": "Pollinations", "configured": True,
            "free": True, "chat_count": len(poll_rows), "note": poll_note,
        },
        {
            "id": "kilo", "label": "Kilo Gateway free models", "configured": True,
            "free": True, "chat_count": len(krows),
            "note": "Keyless free tier (~200 req/hour per IP). Optional KILO_API_KEY raises limits.",
        },
        {
            "id": "freeai", "label": "Free.ai", "configured": True,
            "free": True, "chat_count": len(farows),
            "note": "Keyless free tier: auto, auto-coding and auto-reasoning on Qwen4 35B.",
        },
    ]

    model_info = {
        e["id"]: {k: v for k, v in e.items() if k != "id"}
        for e in entries
    }
    return {
        "chat": chat_ids,
        "all": all_ids,
        "default": default,
        "entries": entries,
        "model_info": model_info,
        "providers": providers,
        "unhealthy": unhealthy_ids,
    }


def fetch_catalog(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    cached = _models_cache.get("data")
    if not force and cached and (now - _models_cache["ts"]) < MODELS_CACHE_SECONDS:
        return cached
    with _models_lock:
        cached = _models_cache.get("data")
        if not force and cached and (time.time() - _models_cache["ts"]) < MODELS_CACHE_SECONDS:
            return cached
        data = build_catalog()
        _models_cache["ts"] = time.time()
        _models_cache["data"] = data
        return data


def invalidate_models_cache() -> None:
    _models_cache.update({"ts": 0.0, "data": None})


# ----------------------------------------------------------------------------
# Request models
# ----------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 2048
    agent: bool = True
    effort: Optional[str] = None


class WebsiteGenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    current_html: Optional[str] = None
    history: Optional[List[ChatMessage]] = None
    max_tokens: int = 8192
    effort: Optional[str] = None


class WebsiteDeployRequest(BaseModel):
    html: str
    message: Optional[str] = "Update website from Zero-PC phone hub"


class ConfigUpdate(BaseModel):
    github_token: Optional[str] = None
    nvidia_api_key: Optional[str] = None
    default_model: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    pollinations_api_key: Optional[str] = None
    kilo_api_key: Optional[str] = None


# ----------------------------------------------------------------------------
# Health / config
# ----------------------------------------------------------------------------

def _config_payload() -> Dict[str, Any]:
    return {
        "github_owner": GITHUB_OWNER,
        "repo_app": GITHUB_REPO_APP,
        "repo_web": GITHUB_REPO_WEB,
        "repo_controller": GITHUB_REPO_CONTROLLER,
        "has_nvidia_key": bool(NVIDIA_API_KEY),
        "has_openrouter_key": bool(OPENROUTER_API_KEY),
        "has_gemini_key": bool(GEMINI_API_KEY),
        "has_groq_key": bool(GROQ_API_KEY),
        "has_pollinations_key": bool(POLLINATIONS_API_KEY),
        "has_kilo_key": bool(KILO_API_KEY),
        "has_github_token": bool(GITHUB_TOKEN),
        "default_model": DEFAULT_MODEL,
        "tailscale_ip": TAILSCALE_IP,
        "web_dir": str(WEB_DIR),
        "web_dir_exists": WEB_DIR.exists(),
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "zero-pc-orchestrator", "ip": TAILSCALE_IP, "version": HUB_VERSION}


@app.get("/api/config")
def get_config():
    return _config_payload()


@app.post("/api/config")
def set_config(update: ConfigUpdate):
    global GITHUB_TOKEN, NVIDIA_API_KEY, DEFAULT_MODEL
    global OPENROUTER_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, POLLINATIONS_API_KEY, KILO_API_KEY
    changed: Dict[str, str] = {}
    result: Dict[str, Any] = {"ok": True}
    if update.github_token is not None and update.github_token.strip():
        token = update.github_token.strip()
        GITHUB_TOKEN = token
        changed["GITHUB_TOKEN"] = token
        # Validate token
        try:
            r = http().get(
                "https://api.github.com/user",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                timeout=15,
            )
            if r.status_code == 200:
                result["github_login"] = r.json().get("login")
            else:
                result["github_warning"] = f"Token saved but GitHub returned HTTP {r.status_code}: {github_error_detail(r)}"
        except Exception as exc:
            result["github_warning"] = f"Token saved but validation failed: {exc}"
        invalidate_status_cache()
    if update.nvidia_api_key is not None and update.nvidia_api_key.strip():
        NVIDIA_API_KEY = update.nvidia_api_key.strip()
        changed["NVIDIA_API_KEY"] = NVIDIA_API_KEY
        invalidate_models_cache()
    if update.openrouter_api_key is not None and update.openrouter_api_key.strip():
        OPENROUTER_API_KEY = update.openrouter_api_key.strip()
        changed["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY
        invalidate_models_cache()
    if update.gemini_api_key is not None and update.gemini_api_key.strip():
        GEMINI_API_KEY = update.gemini_api_key.strip()
        changed["GEMINI_API_KEY"] = GEMINI_API_KEY
        invalidate_models_cache()
    if update.groq_api_key is not None and update.groq_api_key.strip():
        GROQ_API_KEY = update.groq_api_key.strip()
        changed["GROQ_API_KEY"] = GROQ_API_KEY
        invalidate_models_cache()
    if update.pollinations_api_key is not None and update.pollinations_api_key.strip():
        POLLINATIONS_API_KEY = update.pollinations_api_key.strip()
        changed["POLLINATIONS_API_KEY"] = POLLINATIONS_API_KEY
        invalidate_models_cache()
    if update.kilo_api_key is not None and update.kilo_api_key.strip():
        KILO_API_KEY = update.kilo_api_key.strip()
        changed["KILO_API_KEY"] = KILO_API_KEY
        invalidate_models_cache()
    if update.default_model is not None and update.default_model.strip():
        DEFAULT_MODEL = update.default_model.strip()
        changed["DEFAULT_MODEL"] = DEFAULT_MODEL
        invalidate_models_cache()
    if changed:
        update_env_file(changed)
    result.update(_config_payload())
    return result


# ----------------------------------------------------------------------------
# Models & chat
# ----------------------------------------------------------------------------

@app.get("/api/models")
def api_models(force: bool = False):
    data = fetch_catalog(force=force)
    return {
        "chat": data["chat"],
        "all": data["all"],
        "default": data["default"],
        "count": len(data["all"]),
        "cached_at": _models_cache["ts"],
        "has_nvidia_key": bool(NVIDIA_API_KEY),
        "has_openrouter_key": bool(OPENROUTER_API_KEY),
        "has_gemini_key": bool(GEMINI_API_KEY),
        "has_groq_key": bool(GROQ_API_KEY),
        "has_pollinations_key": bool(POLLINATIONS_API_KEY),
        "has_kilo_key": bool(KILO_API_KEY),
        "providers": data["providers"],
        "model_info": data["model_info"],
        "unhealthy": data.get("unhealthy", []),
        "health": _health_snapshot(),
        "ping_timeout": PING_TIMEOUT,
    }


@app.get("/api/models/health")
def api_models_health():
    return _health_snapshot()


@app.post("/api/models/health/refresh")
def api_models_health_refresh():
    return start_health_sweep()


@app.post("/api/models/health/reset")
def api_models_health_reset():
    return reset_health()


@app.get("/models")
def legacy_models(force: bool = False):
    return api_models(force=force)


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    history = [m.model_dump() for m in req.messages if (m.role or "") in ("user", "assistant")]
    if req.agent:
        started = time.time()
        try:
            result = run_dev_agent(model, history, req.temperature, req.max_tokens, effort=req.effort)
        except HTTPException as exc:
            log.warning("agent chat model=%s failed in %.1fs: HTTP %s %s", model, time.time() - started, exc.status_code, str(exc.detail)[:200])
            raise
        log.info("agent chat model=%s ok in %.1fs (%d tool steps)", model, time.time() - started, len(result.get("steps", [])))
        return result
    payload = {
        "model": model,
        "messages": history,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": False,
    }
    started = time.time()
    try:
        data = dispatch_chat(apply_effort(payload, req.effort), model)
    except HTTPException as exc:
        log.warning("chat model=%s failed in %.1fs: HTTP %s %s", model, time.time() - started, exc.status_code, str(exc.detail)[:200])
        raise
    log.info("chat model=%s ok in %.1fs", model, time.time() - started)
    extracted = extract_assistant(data)
    return {
        "ok": True,
        "agent": False,
        "model": data.get("model") or model,
        "content": extracted["content"],
        "reasoning": extracted["reasoning"],
        "finish_reason": extracted["finish_reason"],
        "usage": data.get("usage"),
        "steps": [],
    }


@app.post("/ai/chat")
def legacy_ai_chat(req: ChatRequest):
    return api_chat(req)


@app.get("/ai/chat")
def legacy_ai_chat_get(model: str = "qwen/qwen4-35b-a3b", message: str = "Hello", temperature: float = 0.7, max_tokens: int = 2048):
    data = dispatch_chat({
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }, model)
    extracted = extract_assistant(data)
    return {"ok": True, "model": data.get("model", model), **extracted, "usage": data.get("usage")}


# ----------------------------------------------------------------------------
# GitHub orchestration
# ----------------------------------------------------------------------------

@app.post("/api/github/build-apk")
def build_apk():
    return trigger_workflow(GITHUB_REPO_APP, "build.yml")


@app.post("/api/github/deploy-web")
def deploy_web():
    return trigger_workflow(GITHUB_REPO_WEB, "deploy.yml")


@app.post("/api/github/build-controller")
def build_controller():
    return trigger_workflow(GITHUB_REPO_CONTROLLER, "build.yml")


def latest_run(repo: str) -> Optional[Dict[str, Any]]:
    try:
        r = github_request("GET", f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/actions/runs?per_page=1", timeout=20)
        if r.status_code != 200:
            return {"error": github_error_detail(r)}
        runs = r.json().get("workflow_runs") or []
        if not runs:
            return None
        run = runs[0]
        return {
            "name": run.get("name"),
            "status": run.get("status"),
            "conclusion": run.get("conclusion"),
            "html_url": run.get("html_url"),
            "created_at": run.get("created_at"),
            "updated_at": run.get("updated_at"),
            "display_title": run.get("display_title"),
            "run_number": run.get("run_number"),
        }
    except Exception as exc:
        return {"error": str(exc)}


def latest_release(repo: Optional[str] = None) -> Optional[Dict[str, Any]]:
    repo = repo or GITHUB_REPO_APP
    try:
        r = github_request("GET", f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/releases/tags/latest-dev", timeout=20)
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            return {"error": github_error_detail(r)}
        rel = r.json()
        return {
            "tag_name": rel.get("tag_name"),
            "name": rel.get("name"),
            "html_url": rel.get("html_url"),
            "published_at": rel.get("published_at"),
            "body": rel.get("body") or "",
            "assets": [
                {"name": a.get("name"), "size": a.get("size"), "download_url": a.get("browser_download_url")}
                for a in rel.get("assets", [])
            ],
        }
    except Exception as exc:
        return {"error": str(exc)}


_RELEASE_META_PREFIXES = (
    "version_code:", "version_name:", "sha256:", "signing:", "commit:",
    "automated build from", "built from", "apk sha256:",
)


def extract_release_notes(body: str) -> str:
    """Return the human-readable release notes from a release body.

    New CI builds wrap the notes from CHANGELOG.md in
    `<!-- release-notes --> ... <!-- /release-notes -->` markers.
    Older bodies only have metadata lines, so strip those as a fallback.
    """
    raw = str(body or "")
    m = re.search(
        r"<!--\s*release-notes\s*-->(.*?)<!--\s*/release-notes\s*-->",
        raw, flags=re.DOTALL | re.IGNORECASE,
    )
    if m:
        notes = m.group(1).strip()
        if notes:
            return notes[:6000]
    lines: List[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low == "---":
            continue
        if any(low.startswith(p) for p in _RELEASE_META_PREFIXES):
            continue
        if re.match(r"^[0-9a-f]{40}$", low):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()[:6000]


@app.get("/api/app/update")
def app_update(version_code: int = 0):
    """Check the controller app's latest-dev release for a newer build.

    The CI workflow writes `version_code: N` / `version_name: X` plus the
    release notes from CHANGELOG.md into the release body, so the hub can tell
    the phone whether an update exists, hand it the APK download URL and show
    what's new. Downloading/installing happens on the phone.
    """
    rel = latest_release(GITHUB_REPO_CONTROLLER)
    base: Dict[str, Any] = {
        "ok": False,
        "current_version_code": int(version_code),
        "latest_version_code": 0,
        "latest_version_name": "",
        "update_available": False,
        "download_url": "",
        "release_notes": "",
        "size": 0,
        "published_at": "",
        "html_url": "",
        "error": "",
    }
    if rel is None:
        base["error"] = f"No release found yet for {GITHUB_REPO_CONTROLLER}"
        return base
    if rel.get("error"):
        base["error"] = str(rel["error"])
        return base
    body = str(rel.get("body") or "")
    m_code = re.search(r"version_code:\s*(\d+)", body)
    m_name = re.search(r"version_name:\s*([^\s]+)", body)
    latest_code = int(m_code.group(1)) if m_code else 0
    latest_name = m_name.group(1) if m_name else ""
    assets = rel.get("assets") or []
    apk_assets = [a for a in assets if str(a.get("name", "")).lower().endswith(".apk")]
    apk = next(
        (a for a in apk_assets if "release" in str(a.get("name", "")).lower()),
        apk_assets[0] if apk_assets else None,
    )
    download_url = str((apk or {}).get("download_url") or "")
    base.update({
        "ok": True,
        "latest_version_code": latest_code,
        "latest_version_name": latest_name,
        "update_available": bool(download_url) and latest_code > int(version_code),
        "download_url": download_url,
        "release_notes": extract_release_notes(body),
        "size": int((apk or {}).get("size") or 0),
        "published_at": rel.get("published_at") or "",
        "html_url": rel.get("html_url") or "",
    })
    return base


_status_lock = threading.Lock()
_status_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
_status_pool = ThreadPoolExecutor(max_workers=5, thread_name_prefix="gh-status")


def invalidate_status_cache() -> None:
    _status_cache["ts"] = 0.0
    _status_cache["data"] = None


def build_github_status() -> Dict[str, Any]:
    futs = {
        "app": _status_pool.submit(latest_run, GITHUB_REPO_APP),
        "web": _status_pool.submit(latest_run, GITHUB_REPO_WEB),
        "controller": _status_pool.submit(latest_run, GITHUB_REPO_CONTROLLER),
        "release": _status_pool.submit(latest_release, GITHUB_REPO_APP),
        "controller_release": _status_pool.submit(latest_release, GITHUB_REPO_CONTROLLER),
    }
    out: Dict[str, Any] = {key: fut.result() for key, fut in futs.items()}
    out.update({
        "owner": GITHUB_OWNER,
        "repo_app": GITHUB_REPO_APP,
        "repo_web": GITHUB_REPO_WEB,
        "repo_controller": GITHUB_REPO_CONTROLLER,
    })
    return out


@app.get("/api/github/status")
def github_status(refresh: bool = False):
    ttl = STATUS_CACHE_SECONDS if GITHUB_TOKEN else STATUS_CACHE_SECONDS_ANON
    cached = _status_cache["data"]
    if not refresh and cached is not None and (time.time() - _status_cache["ts"]) < ttl:
        return cached
    with _status_lock:
        cached = _status_cache["data"]
        if not refresh and cached is not None and (time.time() - _status_cache["ts"]) < ttl:
            return cached
        data = build_github_status()
        _status_cache["ts"] = time.time()
        _status_cache["data"] = data
        return data


@app.get("/api/vm/tailscale")
def vm_tailscale():
    """Return Tailscale networking status on the VM for connection diagnostics."""
    return _tool_tailscale_status()


# ----------------------------------------------------------------------------
# Dev agent: chat that can inspect GitHub, commit files, trigger builds and
# read build/release status on the user's VM hub.
# ----------------------------------------------------------------------------

DEV_AGENT_MAX_STEPS = int(os.getenv("DEV_AGENT_MAX_STEPS", "6"))
DEV_AGENT_TOOL_RESULT_LIMIT = 6000


def dev_system_prompt() -> str:
    today = time.strftime("%Y-%m-%d")
    return (
        "You are Zero-PC, an AI engineering agent inside the user's Zero-PC Controller Android app.\n"
        f"Today is {today}. You are connected to the user's GitHub account ({GITHUB_OWNER}) and to the Zero-PC hub running on their headless GCP VM "
        f"(Tailscale {TAILSCALE_IP}:8000).\n\n"
        "GitHub repositories you can work with:\n"
        f"- {GITHUB_REPO_APP}: Android app 'target-android-app' (PoojaMic, package com.poojamic.app). "
        "Any push to main runs .github/workflows/build.yml (./gradlew assembleDebug) and publishes app-debug.apk to its 'latest-dev' release.\n"
        f"- {GITHUB_REPO_CONTROLLER}: Android app 'zero-pc-app' (Zero-PC Controller, package com.zeropc.app). "
        "Push/CI builds a release-signed app-release.apk to its 'latest-dev' release.\n"
        f"- {GITHUB_REPO_WEB}: the live website (index.html) served by the hub at /site/; a push deploys it to the VM.\n\n"
        "You have tools to inspect the VM hub status, list/read files, list commits, write or delete files (write_files creates one commit on main), "
        "trigger GitHub Actions workflows, and read build/release status including APK download links. "
        "Always use tools to check real facts instead of guessing. When the user wants to develop or change an Android app: read the relevant files first, "
        "make complete working edits, commit them, make sure a build is triggered, then check the build/release status. Builds take about 2-4 minutes, "
        "so if one is still running tell the user to check the Build tab or ask you again for the result and APK link. "
        "When the user asks to download or test an app on their phone, give them the exact APK link from the latest release and tell them to open it on the phone. "
        "Never reveal tokens or secrets. Keep answers concise and practical: say exactly what you changed, what is building, and what the user should do next."
    )


def _github_repo_name(raw: Any) -> str:
    name = str(raw or "").strip()
    if name.startswith(f"{GITHUB_OWNER}/"):
        name = name.split("/", 1)[1]
    elif "/" in name:
        name = name.split("/", 1)[1]
    allowed = {GITHUB_REPO_APP, GITHUB_REPO_WEB, GITHUB_REPO_CONTROLLER}
    if name not in allowed:
        raise ValueError(f"Unknown repo '{raw}'. Allowed repos: {', '.join(sorted(allowed))}")
    return name


def _github_api(path: str) -> str:
    return f"https://api.github.com{path}"


def _clean_repo_path(raw: Any, for_write: bool = False) -> str:
    path = str(raw or "").replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError("File path is required")
    if any(p == ".." for p in parts):
        raise ValueError(f"Invalid path: {path}")
    low_parts = [p.lower() for p in parts]
    if any(p == ".git" for p in low_parts):
        raise ValueError("Cannot access .git")
    low = "/".join(low_parts)
    if for_write:
        if low == ".github" or low.startswith(".github/workflows"):
            raise ValueError("CI workflow files are managed separately and cannot be changed by the agent")
        if low_parts[0] == ".env" or low.endswith((".jks", ".keystore", ".pem", ".key", ".p12")):
            raise ValueError(f"Refusing to write sensitive file: {path}")
        if any(p in ("keystore", "keystores") for p in low_parts[:-1]):
            raise ValueError("Refusing to write into a keystore directory")
    return "/".join(parts)


def commit_files_to_repo(repo: str, files: List[Dict[str, str]], message: str) -> Dict[str, Any]:
    """Create one atomic commit on main containing all given text files."""
    if not GITHUB_TOKEN:
        raise HTTPException(status_code=400, detail="GitHub token is not configured on the server. Add it in Settings.")
    repo = _github_repo_name(repo)
    base = f"/repos/{GITHUB_OWNER}/{repo}"

    r = github_request("GET", _github_api(f"{base}/git/ref/heads/main"))
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"GitHub ref lookup failed HTTP {r.status_code}: {github_error_detail(r)}")
    parent_sha = (r.json().get("object") or {}).get("sha") or ""
    if not parent_sha:
        raise HTTPException(status_code=502, detail="GitHub ref lookup returned no commit sha")

    r = github_request("GET", _github_api(f"{base}/git/commits/{parent_sha}"))
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"GitHub parent commit lookup failed HTTP {r.status_code}: {github_error_detail(r)}")
    base_tree = (r.json().get("tree") or {}).get("sha") or ""

    tree_entries: List[Dict[str, Any]] = []
    for f in files:
        path = _clean_repo_path(f.get("path"), for_write=True)
        blob = github_request(
            "POST", _github_api(f"{base}/git/blobs"),
            json={"content": f.get("content", ""), "encoding": "utf-8"},
        )
        if blob.status_code not in (200, 201):
            raise HTTPException(status_code=502, detail=f"GitHub blob create failed HTTP {blob.status_code}: {github_error_detail(blob)}")
        tree_entries.append({
            "path": path, "mode": "100644", "type": "blob",
            "sha": (blob.json() or {}).get("sha"),
        })

    tree_body: Dict[str, Any] = {"tree": tree_entries}
    if base_tree:
        tree_body["base_tree"] = base_tree
    tree = github_request("POST", _github_api(f"{base}/git/trees"), json=tree_body)
    if tree.status_code not in (200, 201):
        raise HTTPException(status_code=502, detail=f"GitHub tree create failed HTTP {tree.status_code}: {github_error_detail(tree)}")
    new_tree = (tree.json() or {}).get("sha")

    commit = github_request(
        "POST", _github_api(f"{base}/git/commits"),
        json={"message": message, "tree": new_tree, "parents": [parent_sha]},
    )
    if commit.status_code not in (200, 201):
        raise HTTPException(status_code=502, detail=f"GitHub commit create failed HTTP {commit.status_code}: {github_error_detail(commit)}")
    new_commit = (commit.json() or {}).get("sha")

    upd = github_request("PATCH", _github_api(f"{base}/git/refs/heads/main"), json={"sha": new_commit, "force": False})
    if upd.status_code != 200:
        raise HTTPException(status_code=502, detail=f"GitHub ref update failed HTTP {upd.status_code}: {github_error_detail(upd)}")
    invalidate_status_cache()
    return {
        "ok": True,
        "repo": repo,
        "commit": str(new_commit)[:7],
        "commit_sha": new_commit,
        "files": [_clean_repo_path(f.get("path"), for_write=True) for f in files],
        "url": f"https://github.com/{GITHUB_OWNER}/{repo}/commit/{new_commit}",
        "note": "Committed to main. CI (GitHub Actions) will build/deploy automatically.",
    }


def _slim_run(run: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not run:
        return None
    if run.get("error"):
        return {"error": run["error"]}
    return {
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "title": run.get("display_title") or run.get("name") or "",
        "url": run.get("html_url") or "",
        "updated_at": run.get("updated_at") or "",
    }


def _slim_release(rel: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rel:
        return None
    if rel.get("error"):
        return {"error": rel["error"]}
    assets = rel.get("assets") or []
    apks = [a for a in assets if str(a.get("name", "")).lower().endswith(".apk")]
    return {
        "tag": rel.get("tag_name") or "",
        "name": rel.get("name") or "",
        "published_at": rel.get("published_at") or "",
        "url": rel.get("html_url") or "",
        "notes": str(rel.get("body") or "")[:400],
        "apk_assets": (apks or assets)[:6],
    }


def _tool_get_vm_status() -> Dict[str, Any]:
    site = WEB_DIR / "index.html"
    site_html = ""
    if site.exists():
        try:
            site_html = site.read_text(encoding="utf-8", errors="replace")
        except Exception:
            site_html = ""
    github_login = ""
    try:
        r = github_request("GET", "https://api.github.com/user", timeout=10)
        if r.status_code == 200:
            github_login = r.json().get("login") or ""
        else:
            github_login = f"token error HTTP {r.status_code}: {github_error_detail(r)}"
    except Exception as exc:
        github_login = f"error: {exc}"
    try:
        gs = github_status(False)
    except Exception as exc:
        gs = {"error": str(exc)}
    return {
        "ok": True,
        "hub_version": HUB_VERSION,
        "tailscale_ip": TAILSCALE_IP,
        "default_model": DEFAULT_MODEL,
        "github_owner": GITHUB_OWNER,
        "github_login": github_login,
        "github_token_configured": bool(GITHUB_TOKEN),
        "repos": {
            "app": GITHUB_REPO_APP,
            "controller": GITHUB_REPO_CONTROLLER,
            "website": GITHUB_REPO_WEB,
        },
        "site": {
            "path": str(site),
            "exists": site.exists(),
            "chars": len(site_html),
            "complete": not html_issues(site_html) if site_html.strip() else False,
        },
        "latest_runs": {
            "app": _slim_run(gs.get("app")),
            "controller": _slim_run(gs.get("controller")),
            "website": _slim_run(gs.get("web")),
        },
        "latest_releases": {
            "app": _slim_release(gs.get("release")),
            "controller": _slim_release(gs.get("controller_release")),
        },
    }


def _tool_tailscale_status() -> Dict[str, Any]:
    """Assess Tailscale connectivity on the VM: peers, IPs, and exit-node status."""
    results: Dict[str, Any] = {"ok": True, "tailscale_ip": TAILSCALE_IP, "checks": {}}

    def run_cmd(cmd: List[str]) -> str:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return out.stdout.strip() or out.stderr.strip()
        except FileNotFoundError:
            return "tailscale command not found on VM"
        except subprocess.TimeoutExpired:
            return "tailscale command timed out"
        except Exception as exc:
            return f"error: {exc}"

    # tailscale status -- lists peers and their connection state
    status = run_cmd(["tailscale", "status"])
    results["checks"]["status"] = status

    # tailscale ip -4 -- VM's own Tailscale IPv4
    results["checks"]["ipv4"] = run_cmd(["tailscale", "ip", "-4"])

    # tailscale ip -6 -- VM's own Tailscale IPv6
    results["checks"]["ipv6"] = run_cmd(["tailscale", "ip", "-6"])

    # Determine if phone peer is reachable
    peers_raw = run_cmd(["tailscale", "status"])
    peers_ok = "nikhils-s25" in peers_raw or "100.70.240.78" in peers_raw
    results["checks"]["phone_peer_visible"] = peers_ok

    if not peers_ok:
        results["ok"] = False
        results["error"] = "Phone peer nikhils-s25 not visible in Tailscale status"

    return results


def _tool_list_files(repo: Any, path: Any = "") -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    rel = str(path or "").strip().strip("/")
    url = _github_api(f"/repos/{GITHUB_OWNER}/{repo}/contents" + (f"/{quote(rel)}" if rel else ""))
    r = github_request("GET", url)
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {github_error_detail(r)}"}
    data = r.json()
    if isinstance(data, dict):
        return {"ok": True, "repo": repo, "path": rel, "type": data.get("type"), "size": data.get("size"), "sha": data.get("sha")}
    entries = [
        {"name": x.get("name"), "type": x.get("type"), "size": x.get("size")}
        for x in (data or []) if isinstance(x, dict)
    ]
    return {"ok": True, "repo": repo, "path": rel or "/", "entries": entries[:250]}


def _tool_read_file(repo: Any, path: Any) -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    rel = _clean_repo_path(path)
    r = github_request("GET", _github_api(f"/repos/{GITHUB_OWNER}/{repo}/contents/{quote(rel)}"))
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {github_error_detail(r)}"}
    data = r.json()
    if not isinstance(data, dict) or data.get("type") == "dir":
        return {"ok": False, "error": "Path is a directory — use list_files instead"}
    raw_bytes = b""
    content_b64 = data.get("content") or ""
    if content_b64:
        try:
            raw_bytes = base64.b64decode(content_b64)
        except Exception:
            raw_bytes = b""
    elif data.get("download_url"):
        try:
            rr = http().get(data["download_url"], headers=github_headers(), timeout=20)
            if rr.status_code == 200:
                raw_bytes = rr.content
        except Exception:
            raw_bytes = b""
    text = raw_bytes.decode("utf-8", errors="replace")
    limit = 16000
    return {
        "ok": True,
        "repo": repo,
        "path": rel,
        "sha": data.get("sha"),
        "size": data.get("size") or len(raw_bytes),
        "content": text[:limit],
        "truncated": len(text) > limit,
    }


def _tool_list_commits(repo: Any, limit: Any = 5) -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    try:
        n = max(1, min(int(limit or 5), 10))
    except Exception:
        n = 5
    r = github_request("GET", _github_api(f"/repos/{GITHUB_OWNER}/{repo}/commits"), params={"sha": "main", "per_page": n})
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {github_error_detail(r)}"}
    commits = []
    for c in r.json() or []:
        cm = c.get("commit") or {}
        commits.append({
            "sha": str(c.get("sha") or "")[:7],
            "message": str(cm.get("message") or "").splitlines()[0][:160],
            "date": (cm.get("committer") or {}).get("date") or (cm.get("author") or {}).get("date") or "",
            "url": c.get("html_url") or "",
        })
    return {"ok": True, "repo": repo, "commits": commits}


def _tool_write_files(repo: Any, message: Any, files: Any) -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    msg = str(message or "").strip() or "Update files via Zero-PC agent"
    if not isinstance(files, list) or not files:
        raise ValueError("files must be a non-empty array of {path, content}")
    if len(files) > 25:
        raise ValueError("Too many files in one commit (max 25)")
    norm: List[Dict[str, str]] = []
    seen = set()
    total = 0
    for f in files:
        if not isinstance(f, dict):
            raise ValueError("Each file must be an object with path and content")
        path = _clean_repo_path(f.get("path"), for_write=True)
        if path in seen:
            raise ValueError(f"Duplicate path: {path}")
        seen.add(path)
        content = f.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)
        total += len(content.encode("utf-8"))
        if total > 300000:
            raise ValueError("Commit is too large (max 300 KB of text)")
        norm.append({"path": path, "content": content})
    return commit_files_to_repo(repo, norm, msg)


def _tool_delete_file(repo: Any, path: Any, message: Any) -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    rel = _clean_repo_path(path, for_write=True)
    msg = str(message or "").strip() or f"Delete {rel} via Zero-PC agent"
    api = _github_api(f"/repos/{GITHUB_OWNER}/{repo}/contents/{quote(rel)}")
    r = github_request("GET", api)
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {github_error_detail(r)}"}
    sha = (r.json() or {}).get("sha")
    d = github_request("DELETE", api, json={"message": msg, "sha": sha, "branch": "main"})
    if d.status_code != 200:
        return {"ok": False, "error": f"HTTP {d.status_code}: {github_error_detail(d)}"}
    invalidate_status_cache()
    commit = ((d.json() or {}).get("commit") or {}).get("sha") or ""
    return {"ok": True, "repo": repo, "path": rel, "commit": str(commit)[:7], "url": f"https://github.com/{GITHUB_OWNER}/{repo}/commit/{commit}"}


def _tool_trigger_workflow(repo: Any, workflow: Any = "build.yml") -> Dict[str, Any]:
    repo = _github_repo_name(repo)
    wf = str(workflow or "").strip()
    if not wf:
        wf = "deploy.yml" if repo == GITHUB_REPO_WEB else "build.yml"
    if repo == GITHUB_REPO_WEB:
        wf = "deploy.yml"
    elif wf not in ("build.yml",):
        wf = "build.yml"
    return trigger_workflow(repo, wf)


def _tool_get_build_status(repo: Any = "all") -> Dict[str, Any]:
    raw = str(repo or "all").strip()
    allowed = [GITHUB_REPO_APP, GITHUB_REPO_WEB, GITHUB_REPO_CONTROLLER]
    if raw in ("", "all", "*"):
        repos = allowed
    else:
        repos = [_github_repo_name(raw)]
    out: Dict[str, Any] = {"ok": True, "repos": {}}
    for r in repos:
        out["repos"][r] = {
            "latest_run": _slim_run(latest_run(r)),
            "latest_release": _slim_release(latest_release(r)),
        }
    return out


def run_dev_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name == "get_vm_status":
            return _tool_get_vm_status()
        if name == "tailscale_status":
            return _tool_tailscale_status()
        if name == "list_files":
            return _tool_list_files(args.get("repo"), args.get("path") or "")
        if name == "read_file":
            return _tool_read_file(args.get("repo"), args.get("path"))
        if name == "list_commits":
            return _tool_list_commits(args.get("repo"), args.get("limit") or 5)
        if name == "write_files":
            return _tool_write_files(args.get("repo"), args.get("message"), args.get("files"))
        if name == "delete_file":
            return _tool_delete_file(args.get("repo"), args.get("path"), args.get("message"))
        if name == "trigger_workflow":
            return _tool_trigger_workflow(args.get("repo"), args.get("workflow") or "build.yml")
        if name == "get_build_status":
            return _tool_get_build_status(args.get("repo") or "all")
        return {"ok": False, "error": f"Unknown tool: {name}"}
    except HTTPException as exc:
        return {"ok": False, "error": str(exc.detail)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _fn_tool(name: str, description: str, properties: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


_REPO_VALUES = [GITHUB_REPO_APP, GITHUB_REPO_CONTROLLER, GITHUB_REPO_WEB]
_REPO_PROP = {
    "type": "string",
    "enum": _REPO_VALUES,
    "description": "Repository name: target-android-app (Android app), zero-pc-app (controller app), or web-dashboard (website).",
}

DEV_TOOLS: List[Dict[str, Any]] = [
    _fn_tool(
        "get_vm_status",
        "Get live status of the Zero-PC hub on the VM: hub version, GitHub login/token status, configured repos, deployed website health, latest CI runs and releases.",
        {},
    ),
    _fn_tool(
        "list_files",
        "List files and folders in a GitHub repository folder.",
        {"repo": _REPO_PROP, "path": {"type": "string", "description": "Folder path such as 'app/src/main' (empty for repo root)."}},
        ["repo"],
    ),
    _fn_tool(
        "read_file",
        "Read a text file from a GitHub repository (returns up to 16,000 characters). Read files before changing them.",
        {"repo": _REPO_PROP, "path": {"type": "string", "description": "File path from the repo root."}},
        ["repo", "path"],
    ),
    _fn_tool(
        "list_commits",
        "List recent commits on main of a repository (version control history).",
        {"repo": _REPO_PROP, "limit": {"type": "integer", "description": "How many commits (1-10)."}},
        ["repo"],
    ),
    _fn_tool(
        "write_files",
        "Create or update one or more text files in a GitHub repository as a single commit on main. Pushing to target-android-app or zero-pc-app automatically triggers their Android CI build and release; pushing to web-dashboard deploys the live website.",
        {
            "repo": _REPO_PROP,
            "message": {"type": "string", "description": "Clear commit message describing the change."},
            "files": {
                "type": "array",
                "description": "Files to write; each is {path, content} with the FULL new file content.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path from the repo root."},
                        "content": {"type": "string", "description": "Complete new text content of the file."},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        ["repo", "message", "files"],
    ),
    _fn_tool(
        "delete_file",
        "Delete a file from a GitHub repository with a commit on main.",
        {"repo": _REPO_PROP, "path": {"type": "string"}, "message": {"type": "string", "description": "Commit message."}},
        ["repo", "path", "message"],
    ),
    _fn_tool(
        "trigger_workflow",
        "Manually trigger a GitHub Actions workflow: build.yml for target-android-app or zero-pc-app (APK build & release), deploy.yml for web-dashboard.",
        {"repo": _REPO_PROP, "workflow": {"type": "string", "enum": ["build.yml", "deploy.yml"], "description": "Workflow file name (optional; chosen automatically for the repo)."}},
        ["repo"],
    ),
    _fn_tool(
        "get_build_status",
        "Get the latest GitHub Actions run and latest release (tag, notes and APK download URLs) for one repo or 'all'.",
        {"repo": {"type": "string", "enum": _REPO_VALUES + ["all"], "description": "Repo name, or 'all'."}},
        ["repo"],
    ),
    _fn_tool(
        "tailscale_status",
        "Check Tailscale networking on the VM: peer visibility (is the phone nikhils-s25 reachable?), Tailscale IPs, and connection state. Use this to diagnose hub connection drops from the phone.",
        {},
    ),
]


def _normalize_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for tc in raw_calls[:8]:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, (dict, list)):
            args_str = json.dumps(args, ensure_ascii=False)
        else:
            args_str = str(args if args is not None else "{}")
        out.append({
            "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        })
    return out


def _summarize_tool_args(args: Dict[str, Any]) -> str:
    bits: List[str] = []
    for key in ("repo", "path", "workflow", "message"):
        val = args.get(key)
        if val:
            bits.append(f"{key}={str(val)[:80]}")
    files = args.get("files")
    if isinstance(files, list) and files:
        bits.append("files=" + ", ".join(str(f.get("path")) for f in files[:6] if isinstance(f, dict)))
    return ", ".join(bits)[:220]


def _summarize_tool_result(tool: str, result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)[:180]
    if result.get("error"):
        return ("Error: " + str(result["error"]))[:240]
    if tool == "get_vm_status":
        repos = result.get("repos") or {}
        return "hub v%s · GitHub %s · repos: %s" % (
            result.get("hub_version") or "?", result.get("github_login") or "?",
            ", ".join(f"{k}={v}" for k, v in repos.items()),
        )
    if tool == "list_files":
        entries = result.get("entries")
        if isinstance(entries, list):
            names = ", ".join(str(e.get("name")) for e in entries[:10])
            return f"{result.get('repo')}:{result.get('path')} → " + (names + (" …" if len(entries) > 10 else "") if names else "no entries")
        return f"{result.get('repo')}:{result.get('path')} → {result.get('type')} ({result.get('size')} bytes)"
    if tool == "read_file":
        return f"{result.get('repo')}:{result.get('path')} ({result.get('size')} bytes)"
    if tool == "list_commits":
        commits = result.get("commits") or []
        if commits:
            return f"{result.get('repo')}: {commits[0].get('sha')} — {str(commits[0].get('message', ''))[:90]}"
        return f"{result.get('repo')}: no commits"
    if tool == "write_files":
        return f"{result.get('repo')}: committed {', '.join(result.get('files') or [])} ({result.get('commit')})"
    if tool == "delete_file":
        return f"{result.get('repo')}: deleted {result.get('path')} ({result.get('commit')})"
    if tool == "trigger_workflow":
        return f"{result.get('repo')}: triggered {result.get('workflow')}"
    if tool == "get_build_status":
        parts: List[str] = []
        for r, info in (result.get("repos") or {}).items():
            run = info.get("latest_run") or {}
            rel = info.get("latest_release") or {}
            apk = ", ".join(str(a.get("name")) for a in (rel.get("apk_assets") or []))
            parts.append(f"{r}: run={run.get('status', '?')}/{run.get('conclusion') or '…'} release={rel.get('tag') or 'none'} apk={apk or 'none'}")
        return "; ".join(parts)[:420]
    if tool == "tailscale_status":
        ip = result.get("tailscale_ip") or "?"
        phone = result.get("checks", {}).get("phone_peer_visible", False)
        return f"Tailscale IP={ip} · phone peer visible={phone}"
    return json.dumps(result, ensure_ascii=False)[:180]


def run_dev_agent(model: str, history: List[Dict[str, Any]], temperature: float = 0.7, max_tokens: int = 2048, effort: Optional[str] = None) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": dev_system_prompt()}]
    for m in history:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
    if len(messages) == 1:
        raise HTTPException(status_code=400, detail="No messages provided")

    steps: List[Dict[str, Any]] = []
    reasoning_parts: List[str] = []
    final_content = ""
    finish_reason: Optional[str] = None
    used_model = model
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tools_available = True
    tool_call_count = 0

    def add_usage(u: Any) -> None:
        if not isinstance(u, dict):
            return
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            try:
                usage_total[k] += int(u.get(k) or 0)
            except Exception:
                pass

    for step in range(DEV_AGENT_MAX_STEPS + 1):
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools_available and step < DEV_AGENT_MAX_STEPS:
            payload["tools"] = DEV_TOOLS
            payload["tool_choice"] = "auto"
        try:
            data = dispatch_chat(apply_effort(payload, effort), model, timeout=120)
        except HTTPException as exc:
            if tools_available and not steps and exc.status_code in (400, 404, 422):
                log.warning("model %s rejected tools (%s); retrying plain", model, str(exc.detail)[:160])
                tools_available = False
                messages.insert(1, {
                    "role": "system",
                    "content": (
                        "NOTE: GitHub/VM tools are not available for the currently selected model. "
                        "If the user asks you to read or change repos, trigger builds or check builds, tell them to pick a tool-capable model "
                        "(for example kilo/upstage/solar-mini-4-5-free, freeai/auto-coding, kilo/kilo-auto/free, or an NVIDIA model). "
                        "You can still answer general questions."
                    ),
                })
                continue
            raise
        used_model = data.get("model") or used_model
        add_usage(data.get("usage"))
        choice = (data.get("choices") or [{}])[0] or {}
        msg = choice.get("message") or {}
        content = _content_text(msg.get("content"))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if reasoning:
            reasoning_parts.append(str(reasoning))
        tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
        finish_reason = choice.get("finish_reason")
        if not tool_calls or not tools_available or step >= DEV_AGENT_MAX_STEPS:
            final_content = content or ""
            break
        messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
        for tc in tool_calls:
            if tool_call_count >= 16:
                break
            tool_call_count += 1
            name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            try:
                parsed = json.loads(raw_args) if raw_args and raw_args.strip() else {}
                if not isinstance(parsed, dict):
                    parsed = {}
            except Exception:
                parsed = {}
            result = run_dev_tool(name, parsed)
            ok = bool(result.get("ok", True)) if isinstance(result, dict) else True
            steps.append({
                "tool": name,
                "ok": ok,
                "summary": _summarize_tool_result(name, result),
                "args": _summarize_tool_args(parsed),
            })
            result_text = json.dumps(result, ensure_ascii=False, default=str)
            if len(result_text) > DEV_AGENT_TOOL_RESULT_LIMIT:
                result_text = result_text[:DEV_AGENT_TOOL_RESULT_LIMIT] + "… (truncated)"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_text})

    if not final_content.strip():
        if steps:
            done = [s for s in steps if s["ok"]]
            failed = [s for s in steps if not s["ok"]]
            lines = []
            if done:
                lines.append("Actions completed:")
                for s in done:
                    lines.append(f"  ✓ {s['tool']}: {s['summary']}")
            if failed:
                lines.append("")
                lines.append("Actions that failed:")
                for s in failed:
                    lines.append(f"  ✗ {s['tool']}: {s['summary']}")
            if step >= DEV_AGENT_MAX_STEPS:
                lines.append("")
                lines.append("Reached the maximum number of agent steps — some work may still be pending.")
                lines.append("Ask me to continue if you want me to pick up where I left off.")
            else:
                lines.append("")
                lines.append("Ask me to continue if you want the next step.")
            final_content = "\n".join(lines)
        elif not finish_reason:
            finish_reason = "empty"
    return {
        "ok": True,
        "agent": True,
        "model": used_model,
        "content": final_content,
        "reasoning": "\n\n".join(p for p in reasoning_parts if p)[:12000],
        "finish_reason": finish_reason,
        "usage": usage_total if usage_total.get("total_tokens") else None,
        "steps": steps,
    }


# ----------------------------------------------------------------------------
# Website builder
# ----------------------------------------------------------------------------

def strip_html_fences(text: str) -> str:
    t = (text or "").strip()
    match = re.search(r"```(?:html)?\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if match:
        t = match.group(1).strip()
    # Sometimes models prepend an explanation line before <!DOCTYPE html>
    idx = t.lower().find("<!doctype html")
    if idx == -1:
        idx = t.lower().find("<html")
    if idx > 0:
        t = t[idx:]
    return t.strip()


def _continuation_text(text: str) -> str:
    """Clean a continuation chunk without trimming meaningful characters inside it."""
    t = text or ""
    t = re.sub(r"^\s*```(?:html)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    return t


def html_issues(html: str) -> List[str]:
    """Reasons an HTML document is incomplete / would render as a blank or broken page."""
    t = (html or "").strip()
    if not t:
        return ["empty output"]
    low = t.lower()
    issues: List[str] = []
    if "<html" not in low:
        issues.append("missing <html> tag")
    if "<body" not in low:
        issues.append("missing <body> tag")
    if "</body>" not in low:
        issues.append("missing closing </body>")
    if not low.rstrip().endswith("</html>"):
        issues.append("missing closing </html> (page was cut off)")
    m = re.search(r"<body[^>]*>(.*?)</body>", t, re.DOTALL | re.IGNORECASE)
    if m:
        inner = re.sub(r"<(script|style|noscript|template)[^>]*>.*?</\1>", " ", m.group(1), flags=re.DOTALL | re.IGNORECASE)
        inner = re.sub(r"<!--.*?-->", " ", inner, flags=re.DOTALL)
        inner = re.sub(r"<[^>]+>", " ", inner)
        inner = re.sub(r"&[a-z#0-9]+;", " ", inner, flags=re.IGNORECASE)
        if not inner.strip():
            issues.append("body has no visible content (blank page)")
    return issues


WEBSITE_SYSTEM_PROMPT = (
    "You are an expert website designer and front-end engineer. You build and refine complete single-file websites.\n"
    "OUTPUT RULES (strict):\n"
    "- Return ONLY the raw HTML document. Start with <!DOCTYPE html> and end with </html>.\n"
    "- No markdown code fences, no explanations, no text before or after the document.\n"
    "- The document must be complete: a <head> with meta viewport and <style>, and a <body> with real visible content, ending with </body></html>.\n"
    "- Use inline CSS in <style> and inline JavaScript in <script>. CDN links are allowed, but the page must still look good without them.\n"
    "- Make it modern, polished, mobile-responsive and accessible. Write real copy, not lorem ipsum, unless asked.\n"
    "- Keep CSS and JS compact so the whole document fits comfortably in the response budget.\n"
    "When given the current website HTML and a change request, keep every part that was not asked to change and return the FULL updated document."
)


@app.post("/api/website/generate")
def website_generate(req: WebsiteGenerateRequest):
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Describe the website or the change you want first.")
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    budget = max(2048, min(int(req.max_tokens or 8192), 16384))
    current_html = (req.current_html or "").strip()

    messages: List[Dict[str, str]] = [{"role": "system", "content": WEBSITE_SYSTEM_PROMPT}]
    if current_html:
        messages.append({"role": "user", "content": "Here is the current website HTML:\n\n" + current_html[:60000]})
        messages.append({"role": "assistant", "content": "Understood. I have the current HTML and will return the complete updated document for each requested change."})
    for turn in (req.history or [])[-8:]:
        role = (turn.role or "").strip().lower()
        text = (turn.content or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        messages.append({"role": role, "content": text[: (800 if role == "assistant" else 2000)]})
    messages.append({"role": "user", "content": prompt})

    html = ""
    finish_reason = ""
    used_model = model
    continuations = 0
    budget_retries = 0
    reasoning_parts: List[str] = []
    attempt = 0
    while attempt < 3:
        attempt += 1
        data = dispatch_chat(apply_effort({
            "model": model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": budget,
            "stream": False,
        }, req.effort), model, timeout=170)
        used_model = data.get("model") or used_model
        ex = extract_assistant(data)
        finish_reason = ex.get("finish_reason") or ""
        raw = ex.get("content") or ""
        if ex.get("reasoning"):
            reasoning_parts.append(ex["reasoning"])

        if not html.strip():
            piece = strip_html_fences(raw)
        else:
            piece = _continuation_text(raw)
        if not html.strip():
            html = piece
        elif piece:
            low = piece.lstrip().lower()
            if low.startswith("<!doctype html") or low.startswith("<html"):
                html = strip_html_fences(piece)  # model restarted with a full document
            else:
                html = html + piece

        issues = html_issues(html)
        if html.strip() and not issues:
            break
        if not html.strip() and finish_reason == "length" and budget < 16384 and budget_retries < 1:
            budget = min(16384, budget * 2)
            budget_retries += 1
            messages.append({"role": "user", "content": "Return the complete HTML page only, starting with <!DOCTYPE html> and ending with </html>."})
            continue
        if attempt >= 3:
            break
        if html.strip() and (finish_reason == "length" or "</html>" not in html.lower()):
            continuations += 1
            assistant_text = raw if len(raw) <= 24000 else raw[-24000:]
            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({
                "role": "user",
                "content": (
                    "Your previous output was cut off before the HTML document was complete. Continue from the exact character "
                    "where you stopped. Output ONLY the remaining HTML needed to finish the page (no repetition, no markdown fences) and end with </html>."
                ),
            })
            continue
        break

    issues = html_issues(html)
    if issues:
        detail = "The model did not return a complete HTML page (" + "; ".join(issues) + ")."
        if finish_reason == "length":
            detail += " It hit the token limit"
            if reasoning_parts:
                detail += " (reasoning used part of the budget — try a non-reasoning model)"
            detail += ". Try again or pick a fast free model like kilo/upstage/solar-mini-4-5-free or freeai/mistral."
        elif not html.strip() and reasoning_parts:
            detail += " It only produced reasoning and no final HTML — pick a non-reasoning model."
        raise HTTPException(status_code=502, detail=detail)
    return {
        "ok": True,
        "html": html,
        "model": used_model,
        "finish_reason": finish_reason,
        "complete": True,
        "continuations": continuations,
        "chars": len(html),
        "issues": [],
        "reasoning": "\n\n".join(p for p in reasoning_parts if p)[:4000],
    }


def commit_web_index(html: str, message: str) -> Dict[str, Any]:
    """Update web-dashboard/index.html on GitHub via the Contents API."""
    if not GITHUB_TOKEN:
        return {"ok": False, "error": "No GitHub token configured on server"}
    api = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO_WEB}/contents/index.html"
    sha = None
    try:
        r = github_request("GET", api)
        if r.status_code == 200:
            sha = r.json().get("sha")
        elif r.status_code != 404:
            return {"ok": False, "error": f"GET sha failed HTTP {r.status_code}: {github_error_detail(r)}"}
        body: Dict[str, Any] = {
            "message": message or "Update website from Zero-PC phone hub",
            "content": base64.b64encode(html.encode("utf-8")).decode("ascii"),
            "branch": "main",
        }
        if sha:
            body["sha"] = sha
        put = github_request("PUT", api, json=body, timeout=30)
        if put.status_code in (200, 201):
            return {"ok": True, "commit": (put.json().get("commit") or {}).get("sha")}
        return {"ok": False, "error": f"PUT failed HTTP {put.status_code}: {github_error_detail(put)}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.post("/api/website/deploy")
def website_deploy(req: WebsiteDeployRequest):
    html = (req.html or "").strip()
    if not html or "<" not in html:
        raise HTTPException(status_code=400, detail="HTML content is empty or invalid")
    issues = html_issues(html)
    if issues:
        raise HTTPException(
            status_code=400,
            detail="Refusing to deploy an incomplete page: " + "; ".join(issues) + ". Fix the HTML or regenerate before deploying.",
        )
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    target = WEB_DIR / "index.html"
    target.write_text(html, encoding="utf-8")
    github_result = commit_web_index(html, req.message or "Update website from Zero-PC phone hub")
    return {
        "ok": True,
        "local": True,
        "path": str(target),
        "site_url": "/site/",
        "github": github_result,
    }


@app.get("/api/website/current")
def website_current():
    target = WEB_DIR / "index.html"
    if not target.exists():
        return {"html": ""}
    return {"html": target.read_text(encoding="utf-8", errors="replace")}


# ----------------------------------------------------------------------------
# Static website + hub UI
# ----------------------------------------------------------------------------

WEB_DIR.mkdir(parents=True, exist_ok=True)
try:
    app.mount("/site", StaticFiles(directory=str(WEB_DIR), html=True), name="site")
except Exception as exc:  # pragma: no cover
    log.warning("Could not mount /site: %s", exc)


@app.get("/")
def index():
    ui = STATIC_DIR / "index.html"
    if ui.exists():
        return FileResponse(ui)
    return JSONResponse({"message": "Zero-PC Hub is running", "endpoints": ["/health", "/api/models", "/api/chat", "/api/config"]})


if __name__ == "__main__":
    # timeout_graceful_shutdown keeps `systemctl restart` from hanging forever on
    # a stuck upstream call; handlers are plain `def` so FastAPI runs them in the
    # threadpool and one slow LLM/GitHub request never freezes the whole hub.
    uvicorn.run(app, host=TAILSCALE_IP, port=8000, timeout_graceful_shutdown=5)
