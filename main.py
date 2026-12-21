import os
import re
import time
import base64
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Dict, Any

import requests
from fastapi import FastAPI, HTTPException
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

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_OWNER = os.getenv("GITHUB_OWNER", "KohirLyakajiNikhil")
GITHUB_REPO_APP = os.getenv("GITHUB_REPO_APP", "target-android-app")
GITHUB_REPO_WEB = os.getenv("GITHUB_REPO_WEB", "web-dashboard")
GITHUB_REPO_CONTROLLER = os.getenv("GITHUB_REPO_CONTROLLER", "zero-pc-app")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
WEB_DIR = Path(os.getenv("WEB_DIR", str(Path.home() / "web-dashboard")))

# GitHub status is polled every 5 s by the app's Build tab. Cache it so a single
# poll doesn't fan out into five GitHub API calls per client, and use a much
# longer cache when there is no token (unauthenticated GitHub = 60 req/hour).
STATUS_CACHE_SECONDS = float(os.getenv("STATUS_CACHE_SECONDS", "10"))
STATUS_CACHE_SECONDS_ANON = float(os.getenv("STATUS_CACHE_SECONDS_ANON", "600"))
MODELS_CACHE_SECONDS = float(os.getenv("MODELS_CACHE_SECONDS", "300"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("zero-pc-hub")

app = FastAPI(title="Zero-PC Hub", version="3.0")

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


def dispatch_chat(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Route a chat request to the right provider based on the model id prefix.

    NVIDIA model ids have no Zero-PC prefix (e.g. qwen/qwen4-35b-a3b,
    nvidia/nemotron-3.5-super-vl-120b-a12b), so anything without one of the
    provider prefixes below goes to NVIDIA.
    """
    m = (model or "").strip()
    if m.startswith("pollinations/"):
        return call_pollinations_chat(payload)
    if m.startswith("openrouter/"):
        return call_openrouter_chat(payload, m.split("/", 1)[1])
    if m.startswith("gemini/"):
        return call_gemini_chat(payload, m.split("/", 1)[1])
    if m.startswith("groq/"):
        return call_groq_chat(payload, m.split("/", 1)[1])
    return call_nvidia_chat(payload)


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

# NVIDIA's /v1/models lists endpoints that are not always callable by every
# account, plus some that hang for minutes on this hub's key. Verified on
# 2026-12-21: keep the chat list to models that answer quickly and reliably,
# and put the slow/legacy ones behind the "show all models" toggle.
_NVIDIA_UNAVAILABLE_IDS = {
    "bigcode/starcoder2-15b",
    "google/gemma-3-12b-it",
    "google/gemma-3-4b-it",
    "nvidia/cosmos-reason1-7b",
    "nvidia/cosmos-reason2-8b",
    "nvidia/nemotron-3-ultra-550b-a55b",
}

_NVIDIA_SLOW_IDS = {
    "qwen/qwen4-35b-a3b",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "moonshotai/kimi-k3.1-pro",
    "nvidia/nemotron-3.5-bolt-e4b",
    "poolside/laguna-xs-2.1",
    "stepfun-ai/step-5-preview",
    "thinkingmachines/inkling-2-small",
}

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

_models_lock = threading.Lock()
_models_cache: Dict[str, Any] = {"ts": 0.0, "data": None}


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
            ids = [
                m.get("id") for m in r.json().get("data", [])
                if m.get("id") and m.get("id") not in _NVIDIA_UNAVAILABLE_IDS
            ]
        else:
            log.warning("NVIDIA models list failed: %s %s", r.status_code, r.text[:200])
    except Exception as exc:
        log.warning("NVIDIA models list error: %s", exc)
    if not ids:
        ids = list(_NVIDIA_FALLBACK_CHAT)
    # Put verified-fast models at the top of the picker, then the rest.
    ordered = [mid for mid in _NVIDIA_CHAT_FIRST if mid in ids]
    ordered += [mid for mid in ids if mid not in ordered]
    return [
        _entry(mid, "nvidia", mid, free=False, chat=(is_chat_model(mid) and mid not in _NVIDIA_SLOW_IDS))
        for mid in ordered
    ]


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


def build_catalog() -> Dict[str, Any]:
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="catalog") as pool:
        futs = [
            pool.submit(fetch_nvidia_entries),
            pool.submit(fetch_openrouter_entries),
            pool.submit(fetch_gemini_entries),
            pool.submit(fetch_groq_entries),
        ]
        nv, orows, gmrow, grq = [f.result() for f in futs]

    poll_note = (
        "No API key needed. Anonymous tier: 1 reply every 45 seconds per network; "
        "a free Pollinations API key raises the limit."
    )
    poll_rows: List[Dict[str, Any]] = []
    if POLLINATIONS_API_KEY:
        poll_note = "Free via Pollinations with your API key."
        poll_rows = [
            _entry("pollinations/openai-fast", "pollinations", "OpenAI Fast (GPT-6 Luna) · Pollinations", free=True, note=poll_note),
        ]

    entries: List[Dict[str, Any]] = nv + poll_rows + orows + gmrow + grq
    chat_entries = [e for e in entries if e.get("chat", True)]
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
    ]
    if poll_rows:
        providers.append({
            "id": "pollinations", "label": "Pollinations", "configured": True,
            "free": True, "chat_count": len(poll_rows), "note": poll_note,
        })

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


class WebsiteGenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    current_html: Optional[str] = None
    max_tokens: int = 4096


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
        "has_github_token": bool(GITHUB_TOKEN),
        "default_model": DEFAULT_MODEL,
        "tailscale_ip": TAILSCALE_IP,
        "web_dir": str(WEB_DIR),
        "web_dir_exists": WEB_DIR.exists(),
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "zero-pc-orchestrator", "ip": TAILSCALE_IP, "version": "3.0"}


@app.get("/api/config")
def get_config():
    return _config_payload()


@app.post("/api/config")
def set_config(update: ConfigUpdate):
    global GITHUB_TOKEN, NVIDIA_API_KEY, DEFAULT_MODEL
    global OPENROUTER_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, POLLINATIONS_API_KEY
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
        "providers": data["providers"],
        "model_info": data["model_info"],
    }


@app.get("/models")
def legacy_models(force: bool = False):
    return api_models(force=force)


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    payload = {
        "model": model,
        "messages": [m.model_dump() for m in req.messages],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": False,
    }
    started = time.time()
    try:
        data = dispatch_chat(payload, model)
    except HTTPException as exc:
        log.warning("chat model=%s failed in %.1fs: HTTP %s %s", model, time.time() - started, exc.status_code, str(exc.detail)[:200])
        raise
    log.info("chat model=%s ok in %.1fs", model, time.time() - started)
    extracted = extract_assistant(data)
    return {
        "ok": True,
        "model": data.get("model") or model,
        "content": extracted["content"],
        "reasoning": extracted["reasoning"],
        "finish_reason": extracted["finish_reason"],
        "usage": data.get("usage"),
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
            "assets": [
                {"name": a.get("name"), "size": a.get("size"), "download_url": a.get("browser_download_url")}
                for a in rel.get("assets", [])
            ],
        }
    except Exception as exc:
        return {"error": str(exc)}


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
    return t


@app.post("/api/website/generate")
def website_generate(req: WebsiteGenerateRequest):
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    system_prompt = (
        "You are a website builder. Return ONLY a complete, single-file HTML document "
        "(starting with <!DOCTYPE html>) with inline CSS and JavaScript. No markdown fences, "
        "no explanations. The page must be mobile-responsive, modern, accessible, and self-contained "
        "(no external build tools; CDN links are allowed)."
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if req.current_html:
        messages.append({
            "role": "user",
            "content": "Here is the current website HTML:\n\n" + req.current_html[:12000] + "\n\nUpdate it as follows:",
        })
    messages.append({"role": "user", "content": req.prompt})
    data = dispatch_chat({
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": req.max_tokens,
        "stream": False,
    }, model)
    extracted = extract_assistant(data)
    html = strip_html_fences(extracted["content"])
    if not html:
        detail = "Model returned no HTML"
        if extracted.get("finish_reason") == "length":
            detail += " (hit max_tokens; try a simpler prompt or larger max tokens)"
        if extracted.get("reasoning"):
            detail += ". Reasoning was produced but no final answer; pick a non-reasoning model or raise max tokens."
        raise HTTPException(status_code=502, detail=detail)
    return {
        "ok": True,
        "html": html,
        "model": data.get("model", model),
        "finish_reason": extracted.get("finish_reason"),
        "reasoning": extracted.get("reasoning", ""),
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
