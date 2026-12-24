import os
import re
import json
import time
import uuid
import base64
import getpass
import hashlib
import html as html_lib
import logging
import secrets
import shlex
import shutil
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
HUB_VERSION = "3.11"

# GCP project defaults (the VM runs with a service account that has
# roles/compute.instanceAdmin.v1 and the cloud-platform access scope).
GCP_PROJECT_DEFAULT = os.getenv("GCP_PROJECT", "project-4eb7ba4b-628d-4ee9-85b")
GCP_ZONE_DEFAULT = os.getenv("GCP_ZONE", "us-west1-a")
GCP_INSTANCE_DEFAULT = os.getenv("GCP_INSTANCE", "zero-pc-hub-v2")

# Custom projects created from chat on the VM.
PROJECTS_DIR = Path(os.getenv("PROJECTS_DIR", str(Path.home() / "projects")))
PROJECTS_FILE = BASE_DIR / "projects.json"
KEYSTORE_DIR = Path(os.getenv("KEYSTORE_DIR", str(Path.home() / ".android-keystores")))
TEMPLATES_DIR = BASE_DIR / "templates"
ANDROID_SDK_DIR = Path(os.getenv("ANDROID_SDK_DIR", str(Path.home() / "android-sdk")))
WEB_PROJECT_PORT_START = int(os.getenv("WEB_PROJECT_PORT_START", "8100"))
BUILTIN_REPOS = {GITHUB_REPO_APP, GITHUB_REPO_WEB, GITHUB_REPO_CONTROLLER}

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
    "none" must be sent explicitly: reasoning models otherwise default to thinking,
    which burns the output budget and makes long generations time out.
    """
    if effort:
        p = dict(payload)
        p["reasoning_effort"] = effort
        return p
    return payload


def chat_provider_spec(model: str) -> Tuple[str, str, Dict[str, str], str]:
    """Resolve a model id to (label, url, headers, upstream_model) for streaming."""
    m = (model or "").strip()
    if m.startswith("pollinations/"):
        headers = {"Accept": "text/event-stream"}
        if POLLINATIONS_API_KEY:
            headers["Authorization"] = f"Bearer {POLLINATIONS_API_KEY}"
        return "Pollinations", POLLINATIONS_TEXT_URL, headers, "openai-fast"
    if m.startswith("openrouter/"):
        if not OPENROUTER_API_KEY:
            raise HTTPException(
                status_code=400,
                detail="OpenRouter API key is not configured. Create a free key at openrouter.ai/keys and add it in Settings.",
            )
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "HTTP-Referer": "https://github.com/KohirLyakajiNikhil/zero-pc-hub",
            "X-Title": "Zero-PC Hub",
            "Accept": "text/event-stream",
        }
        return "OpenRouter", f"{OPENROUTER_BASE}/chat/completions", headers, m.split("/", 1)[1]
    if m.startswith("gemini/"):
        if not GEMINI_API_KEY:
            raise HTTPException(
                status_code=400,
                detail="Google Gemini API key is not configured. Get a free key at aistudio.google.com/apikey and add it in Settings.",
            )
        return "Gemini", f"{GEMINI_BASE}/chat/completions", {"Authorization": f"Bearer {GEMINI_API_KEY}", "Accept": "text/event-stream"}, m.split("/", 1)[1]
    if m.startswith("groq/"):
        if not GROQ_API_KEY:
            raise HTTPException(
                status_code=400,
                detail="Groq API key is not configured. Create a free key at console.groq.com/keys and add it in Settings.",
            )
        return "Groq", f"{GROQ_BASE}/chat/completions", {"Authorization": f"Bearer {GROQ_API_KEY}", "Accept": "text/event-stream"}, m.split("/", 1)[1]
    if m.startswith("kilo/"):
        headers = {"Accept": "text/event-stream"}
        if KILO_API_KEY:
            headers["Authorization"] = f"Bearer {KILO_API_KEY}"
        return "Kilo Gateway", f"{KILO_BASE}/chat/completions", headers, m.split("/", 1)[1]
    if m.startswith("freeai/"):
        return "Free.ai", f"{FREEAI_BASE}/chat/completions", {"Accept": "text/event-stream"}, m.split("/", 1)[1]
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=400, detail="NVIDIA API key is not configured on the server. Open Settings and add it.")
    return "NVIDIA", f"{NVIDIA_BASE}/chat/completions", {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Accept": "text/event-stream"}, m


def post_llm_stream(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    label: str,
    idle_timeout: float = 75,
    total_timeout: float = 220,
) -> Dict[str, Any]:
    """Stream an OpenAI-compatible chat completion and assemble a normal response.

    Streaming keeps the connection alive while the model writes instead of waiting
    for the entire document before bytes start flowing. If the overall deadline is
    reached after some text arrived, the partial text is returned with
    finish_reason="length" so the caller can auto-continue from where it stopped.
    """
    started = time.time()
    try:
        resp = http().post(url, headers=headers, json=payload, stream=True, timeout=(15, idle_timeout))
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail=f"{label} API timed out before responding. Try again or pick a faster model.")
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"{label} API request failed: {exc}")

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason: Optional[str] = None
    used_model = str(payload.get("model") or "")
    usage: Optional[Dict[str, Any]] = None
    try:
        if resp.status_code != 200:
            detail = error_text(resp)
            code = resp.status_code if 400 <= resp.status_code < 500 else 502
            raise HTTPException(status_code=code, detail=f"{label}: {detail}")
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" not in ctype:
            # Some gateways ignore stream=True and return one JSON document.
            try:
                data = resp.json()
            except Exception:
                raise HTTPException(status_code=502, detail=f"Invalid JSON from {label} API")
            if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
                raise HTTPException(status_code=502, detail=f"Unexpected response from {label} API")
            return data
        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if time.time() - started > total_timeout:
                    finish_reason = finish_reason or "length"
                    break
                if raw is None:
                    continue
                line = raw.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    chunk = json.loads(line)
                except Exception:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("model"):
                    used_model = str(chunk["model"])
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in (chunk.get("choices") or []):
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or choice.get("message") or {}
                    if not isinstance(delta, dict):
                        continue
                    text = _content_text(delta.get("content"))
                    if text:
                        content_parts.append(text)
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        reasoning_parts.append(reasoning if isinstance(reasoning, str) else str(reasoning))
                if time.time() - started > total_timeout:
                    finish_reason = finish_reason or "length"
                    break
        except requests.exceptions.Timeout:
            if not content_parts and not reasoning_parts:
                raise HTTPException(status_code=504, detail=f"{label} API timed out before responding. Try again or pick a faster model.")
            finish_reason = finish_reason or "length"
        except requests.exceptions.RequestException as exc:
            if not content_parts and not reasoning_parts:
                raise HTTPException(status_code=502, detail=f"{label} API stream failed: {exc}")
            finish_reason = finish_reason or "length"
    finally:
        try:
            resp.close()
        except Exception:
            pass

    if not finish_reason and content_parts:
        # The stream ended without an explicit finish marker; let the caller
        # validate the document and continue if it was cut off.
        finish_reason = "length"
    message: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    out: Dict[str, Any] = {
        "model": used_model,
        "choices": [{"message": message, "finish_reason": finish_reason}],
    }
    if usage:
        out["usage"] = usage
    return out


def dispatch_chat_stream(
    payload: Dict[str, Any],
    model: str,
    idle_timeout: float = 75,
    total_timeout: float = 220,
) -> Dict[str, Any]:
    label, url, headers, upstream_model = chat_provider_spec(model)
    p = dict(payload)
    p["model"] = upstream_model
    p["stream"] = True
    return post_llm_stream(url, p, headers, label, idle_timeout=idle_timeout, total_timeout=total_timeout)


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


class ChatJobMessageRequest(BaseModel):
    content: str


class TerminalRunRequest(BaseModel):
    command: str
    session_id: Optional[str] = ""
    timeout_seconds: int = 60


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


class GcpActionRequest(BaseModel):
    name: str
    action: str
    zone: Optional[str] = ""


class ProjectCreateRequest(BaseModel):
    name: str
    title: Optional[str] = ""
    type: str = "android"
    description: Optional[str] = ""
    package: Optional[str] = ""


class ProjectNameRequest(BaseModel):
    name: str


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
# Async chat jobs (non-blocking agent runs with live progress + follow-ups)
# ----------------------------------------------------------------------------

_AGENT_JOBS: Dict[str, Dict[str, Any]] = {}
_AGENT_JOBS_LOCK = threading.RLock()
_AGENT_JOB_MAX = 40
_AGENT_JOB_TTL_SECONDS = 7200


def _prune_agent_jobs_locked() -> None:
    now = time.time()
    finished = sorted(
        (float(j.get("finished_ts") or 0), jid)
        for jid, j in _AGENT_JOBS.items()
        if j.get("status") in ("done", "error")
    )
    for ts, jid in finished:
        if now - ts > _AGENT_JOB_TTL_SECONDS or len(_AGENT_JOBS) > _AGENT_JOB_MAX:
            _AGENT_JOBS.pop(jid, None)
    while len(_AGENT_JOBS) > _AGENT_JOB_MAX:
        oldest = min(_AGENT_JOBS.values(), key=lambda j: float(j.get("created_ts") or 0))
        _AGENT_JOBS.pop(oldest.get("id"), None)


def _agent_job_public(job: Dict[str, Any]) -> Dict[str, Any]:
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    return {
        "ok": True,
        "job_id": job.get("id") or "",
        "status": job.get("status") or "queued",
        "agent": bool(job.get("agent", True)),
        "model": result.get("model") or job.get("model") or "",
        "created_at": job.get("created_at") or "",
        "updated_at": job.get("updated_at") or "",
        "started_at": job.get("started_at") or "",
        "finished_at": job.get("finished_at") or "",
        "content": result.get("content") if result else "",
        "reasoning": result.get("reasoning") if result else "",
        "finish_reason": result.get("finish_reason") if result else "",
        "usage": result.get("usage") if result else None,
        "steps": [dict(s) for s in (job.get("steps") or [])],
        "pending_instructions": len(job.get("inbox") or []),
        "error": job.get("error") or "",
        "result": result or None,
    }


def _agent_job_worker(
    job_id: str,
    model: str,
    history: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    effort: Optional[str],
    agent: bool,
) -> None:
    started = time.time()
    with _AGENT_JOBS_LOCK:
        job = _AGENT_JOBS.get(job_id)
        if not job:
            return
        job["status"] = "running"
        job["started_at"] = _now_iso()
        job["updated_at"] = job["started_at"]

    def on_step(step: Dict[str, Any]) -> None:
        with _AGENT_JOBS_LOCK:
            j = _AGENT_JOBS.get(job_id)
            if j is not None:
                j.setdefault("steps", []).append(dict(step))
                j["updated_at"] = _now_iso()

    def drain_inbox() -> List[str]:
        with _AGENT_JOBS_LOCK:
            j = _AGENT_JOBS.get(job_id)
            if j is None:
                return []
            items = [str(x.get("content") or "") for x in (j.get("inbox") or []) if str(x.get("content") or "").strip()]
            if j.get("inbox"):
                j["inbox"] = []
                j["updated_at"] = _now_iso()
            return items

    def finish_ok(result: Dict[str, Any]) -> None:
        with _AGENT_JOBS_LOCK:
            j = _AGENT_JOBS.get(job_id)
            if j is not None:
                j["status"] = "done"
                j["result"] = result
                j["model"] = result.get("model") or model
                j["steps"] = result.get("steps") or j.get("steps") or []
                j["finished_at"] = _now_iso()
                j["finished_ts"] = time.time()
                j["updated_at"] = j["finished_at"]

    def finish_error(message: str, http_status: int = 0) -> None:
        with _AGENT_JOBS_LOCK:
            j = _AGENT_JOBS.get(job_id)
            if j is not None:
                j["status"] = "error"
                j["error"] = message[:4000]
                j["http_status"] = http_status
                j["finished_at"] = _now_iso()
                j["finished_ts"] = time.time()
                j["updated_at"] = j["finished_at"]

    try:
        if not agent:
            payload = {
                "model": model,
                "messages": history,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            data = dispatch_chat(apply_effort(payload, effort), model, timeout=240)
            extracted = extract_assistant(data)
            finish_ok({
                "ok": True, "agent": False, "model": data.get("model") or model,
                "content": extracted["content"], "reasoning": extracted["reasoning"],
                "finish_reason": extracted["finish_reason"], "usage": data.get("usage"), "steps": [],
            })
            log.info("chat job %s model=%s ok in %.1fs", job_id, model, time.time() - started)
            return

        base_history = list(history)
        last_user_goal = next(
            (str(m.get("content") or "") for m in reversed(base_history) if m.get("role") == "user"),
            "",
        )[:1500]
        result: Dict[str, Any] = {}
        auto_continues = 0
        for _round in range(10):
            result = run_dev_agent(
                model, base_history, temperature, max_tokens, effort=effort,
                job_hooks={"on_step": on_step, "drain_inbox": drain_inbox},
            )
            with _AGENT_JOBS_LOCK:
                j = _AGENT_JOBS.get(job_id)
                if j is None:
                    return
                leftover = [str(x.get("content") or "").strip() for x in (j.get("inbox") or []) if str(x.get("content") or "").strip()]
                if leftover:
                    j["inbox"] = []
                    j["updated_at"] = _now_iso()
                accumulated = list(j.get("steps") or [])
            needs_continue = bool(result.get("needs_continue"))
            should_auto_continue = (
                needs_continue
                and auto_continues < DEV_AGENT_MAX_AUTO_CONTINUES
                and (time.time() - started) < DEV_AGENT_JOB_TIME_BUDGET
            )
            if not leftover and not should_auto_continue:
                with _AGENT_JOBS_LOCK:
                    j = _AGENT_JOBS.get(job_id)
                    if j is None:
                        return
                    if accumulated:
                        result["steps"] = accumulated
                    if needs_continue:
                        # All automatic continuation budgets are used up: be explicit.
                        content = str(result.get("content") or "").replace(
                            "\n\n(Continuing automatically to finish the remaining work…)", ""
                        ).rstrip()
                        result["content"] = (
                            content + "\n\nStopped after the safety budget — ask me to continue if you want me to keep going."
                        ).strip()
                    j["status"] = "done"
                    j["result"] = result
                    j["model"] = result.get("model") or model
                    j["steps"] = result.get("steps") or []
                    j["finished_at"] = _now_iso()
                    j["finished_ts"] = time.time()
                    j["updated_at"] = j["finished_at"]
                    log.info(
                        "agent job %s model=%s ok in %.1fs (%d tool steps, %d auto-continues)",
                        job_id, model, time.time() - started, len(j.get("steps") or []), auto_continues,
                    )
                    return
            # Run another round: either for a late follow-up instruction and/or
            # because the agent hit this round's step/time budget.
            answer = str(result.get("content") or "")
            base_history = base_history + ([{"role": "assistant", "content": answer}] if answer.strip() else [])
            if leftover:
                base_history += [{"role": "user", "content": _FOLLOWUP_PREFIX + m} for m in leftover]
            if should_auto_continue:
                auto_continues += 1
                progress_lines = []
                for s in accumulated[-25:]:
                    mark = "ok" if s.get("ok") else "FAILED"
                    progress_lines.append(f"- {s.get('tool')} [{mark}] {str(s.get('summary') or '')[:220]}")
                progress = "\n".join(progress_lines)
                base_history.append({
                    "role": "user",
                    "content": _AUTO_CONTINUE_PREFIX + last_user_goal + ("\n\nPROGRESS SO FAR:\n" + progress if progress else ""),
                })
                log.info(
                    "agent job %s auto-continue %d/%d after %s (round %d, %d steps total)",
                    job_id, auto_continues, DEV_AGENT_MAX_AUTO_CONTINUES,
                    result.get("stop_reason"), _round + 1, len(accumulated),
                )
        finish_ok(result)
        log.info("agent job %s model=%s ok in %.1fs (rounds exhausted)", job_id, model, time.time() - started)
    except HTTPException as exc:
        detail = _redact_secrets(str(exc.detail or "Agent request failed"))
        finish_error(detail, http_status=int(exc.status_code or 0))
        log.warning("agent job %s model=%s failed in %.1fs: HTTP %s %s", job_id, model, time.time() - started, exc.status_code, detail[:240])
    except Exception as exc:
        detail = _redact_secrets(f"{type(exc).__name__}: {exc}")
        finish_error(detail)
        log.warning("agent job %s model=%s failed in %.1fs: %s", job_id, model, time.time() - started, detail[:300])


@app.post("/api/chat/jobs")
def api_chat_job_start(req: ChatRequest):
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    history = [m.model_dump() for m in req.messages if (m.role or "") in ("user", "assistant")]
    if not any(m.get("role") == "user" and str(m.get("content") or "").strip() for m in history):
        raise HTTPException(status_code=400, detail="No messages provided")
    job_id = uuid.uuid4().hex[:16]
    created = _now_iso()
    job = {
        "id": job_id, "status": "queued", "agent": bool(req.agent), "model": model,
        "created_at": created, "created_ts": time.time(), "updated_at": created,
        "started_at": "", "finished_at": "", "finished_ts": 0.0,
        "steps": [], "inbox": [], "result": None, "error": "", "http_status": 0,
    }
    with _AGENT_JOBS_LOCK:
        _AGENT_JOBS[job_id] = job
        _prune_agent_jobs_locked()
        pub = _agent_job_public(job)
    t = threading.Thread(
        target=_agent_job_worker,
        args=(job_id, model, history, req.temperature, req.max_tokens, req.effort, bool(req.agent)),
        name=f"chat-job-{job_id}", daemon=True,
    )
    t.start()
    log.info("agent job %s queued model=%s agent=%s (%d messages)", job_id, model, bool(req.agent), len(history))
    return pub


@app.get("/api/chat/jobs/{job_id}")
def api_chat_job_status(job_id: str):
    with _AGENT_JOBS_LOCK:
        job = _AGENT_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Chat job not found (it may have expired or the hub restarted).")
        return _agent_job_public(job)


@app.post("/api/chat/jobs/{job_id}/messages")
def api_chat_job_message(job_id: str, req: ChatJobMessageRequest):
    content = str(req.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="Message content is required")
    with _AGENT_JOBS_LOCK:
        job = _AGENT_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Chat job not found (it may have expired or the hub restarted).")
        status = job.get("status") or "queued"
        if status in ("queued", "running"):
            job.setdefault("inbox", []).append({"content": content[:4000], "at": _now_iso()})
            job["updated_at"] = _now_iso()
            log.info("agent job %s received follow-up instruction (%d chars)", job_id, len(content))
            return {
                "ok": True, "job_id": job_id, "delivered": True,
                "status": status, "pending_instructions": len(job.get("inbox") or []),
            }
        return {"ok": True, "job_id": job_id, "delivered": False, "status": status}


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
# VM shell + tooling status (used by the dev agent to manage the VM directly)
# ----------------------------------------------------------------------------

_SECRET_ENV_KEYS = (
    "NVIDIA_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY",
    "POLLINATIONS_API_KEY", "KILO_API_KEY", "GITHUB_TOKEN",
)
_SECRET_PATTERNS = (
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
)


def _is_secret_env_key(key: str) -> bool:
    up = key.upper()
    return key in _SECRET_ENV_KEYS or any(w in up for w in ("KEY", "TOKEN", "SECRET", "PASSWORD"))


def _redact_secrets(text: str) -> str:
    """Scrub known API keys/tokens out of command output or error messages."""
    if not text:
        return text
    out = str(text)
    for k, v in os.environ.items():
        if v and len(v) >= 8 and _is_secret_env_key(k) and v in out:
            out = out.replace(v, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _vm_env(include_secrets: bool = True) -> Dict[str, str]:
    env = dict(os.environ)
    extra = [
        str(Path.home() / ".local/bin"),
        str(ANDROID_SDK_DIR / "cmdline-tools" / "latest" / "bin"),
        str(ANDROID_SDK_DIR / "platform-tools"),
        "/usr/local/bin", "/usr/local/sbin", "/usr/bin", "/bin", "/usr/sbin", "/sbin",
    ]
    cur = env.get("PATH", "")
    env["PATH"] = ":".join(extra + ([cur] if cur else []))
    env.setdefault("ANDROID_HOME", str(ANDROID_SDK_DIR))
    env.setdefault("ANDROID_SDK_ROOT", str(ANDROID_SDK_DIR))
    env.setdefault("JAVA_HOME", "/usr/lib/jvm/java-17-openjdk-amd64")
    env.setdefault("HOME", str(Path.home()))
    if not include_secrets:
        for k in list(env.keys()):
            if _is_secret_env_key(k):
                env.pop(k, None)
    return env


def _vm_run(cmd: str, timeout: int = 60, cwd: Optional[str] = None, max_output: int = 4000,
            env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Run a bash command on the VM, capturing combined output (tail-biased)."""
    started = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=cwd or str(Path.home()),
            env=env if env is not None else _vm_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        code = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        code = 124
        def _as_text(v: Any) -> str:
            if v is None: return ""
            return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
        stdout = _as_text(exc.stdout)
        stderr = _as_text(exc.stderr) + f"\nTimed out after {timeout}s"
    except Exception as exc:
        return {"ok": False, "exit_code": -1, "output": _redact_secrets(f"{type(exc).__name__}: {exc}"), "truncated": False, "timed_out": False, "duration_ms": int((time.time() - started) * 1000)}
    combined = _redact_secrets((stdout + ("\n" + stderr if stderr.strip() else "")).strip())
    truncated = False
    if len(combined) > max_output:
        head = max_output // 3
        combined = combined[:head] + "\n… (output truncated) …\n" + combined[-(max_output - head):]
        truncated = True
    return {
        "ok": code == 0,
        "exit_code": code,
        "output": combined,
        "truncated": truncated or timed_out,
        "timed_out": timed_out,
        "duration_ms": int((time.time() - started) * 1000),
    }


_FORBIDDEN_VM_CMDS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bsystemctl\b[^\n;|&]*\b(stop|restart|disable|mask|kill)\b[^\n;|&]*\bzero-pc-hub\b"), "Refusing to stop or restart the hub service (zero-pc-hub) — it would cut off this chat."),
    (re.compile(r"\b(pkill|killall)\b[^\n;|&]*(uvicorn|main\.py|python3?\b.*zero-pc)"), "Refusing to kill the hub process — it would cut off this chat."),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff|telinit)\b"), "Refusing to reboot or power off the VM from shell. Use the Cloud tab or ask the user."),
    (re.compile(r"\brm\s+(-[a-zA-Z]+\s+)*-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(\s|$|\*)"), "Refusing destructive rm on /."),
    (re.compile(r"\b(mkfs|fdisk|parted|wipefs)\b"), "Refusing disk management command."),
    (re.compile(r"\bdd\b[^\n;|&]*\bof=/dev/"), "Refusing raw device write."),
    (re.compile(r"(^|[\s'\"=])\.env\b|/(\.env)\b"), "Refusing to access .env files — secrets stay on the VM only. Use hub tools instead."),
    (re.compile(r"\.android-keystores|access_tokens\.db|credentials\.db|\.git-credentials|id_rsa|\.ssh/"), "Refusing to access keystores or credential files from shell."),
]


def _tool_run_vm_command(command: Any, timeout_seconds: Any = 60, cwd: Any = "") -> Dict[str, Any]:
    cmd = str(command or "").strip()
    if not cmd:
        raise ValueError("command is required")
    if len(cmd) > 4000:
        raise ValueError("command is too long (max 4000 characters)")
    for pat, reason in _FORBIDDEN_VM_CMDS:
        if pat.search(cmd):
            return {"ok": False, "error": reason}
    try:
        timeout = max(5, min(int(timeout_seconds or 60), 300))
    except Exception:
        timeout = 60
    workdir = str(Path.home())
    raw_cwd = str(cwd or "").strip()
    if raw_cwd:
        candidate = (Path.home() / raw_cwd).resolve() if not os.path.isabs(raw_cwd) else Path(raw_cwd).resolve()
        home = Path.home().resolve()
        if candidate != home and home not in candidate.parents:
            raise ValueError("cwd must be inside the user's home directory")
        workdir = str(candidate)
    res = _vm_run(cmd, timeout=timeout, cwd=workdir, max_output=3600, env=_vm_env(include_secrets=False))
    res["command"] = cmd[:200]
    res["cwd"] = workdir
    return res


# ----------------------------------------------------------------------------
# Interactive VM terminal (hub-mediated shell, used by the app's SSH tab)
# ----------------------------------------------------------------------------

_TERM_SESSIONS: Dict[str, Dict[str, Any]] = {}
_TERM_LOCK = threading.RLock()
_TERM_OUTPUT_LIMIT = 12000


def _terminal_run(session_id: Any, command: Any, timeout_seconds: Any = 60) -> Dict[str, Any]:
    cmd = str(command or "").strip()
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id or ""))[:64] or uuid.uuid4().hex[:16]
    if not cmd:
        raise ValueError("command is required")
    if len(cmd) > 3000:
        raise ValueError("command is too long (max 3000 characters)")
    for pat, reason in _FORBIDDEN_VM_CMDS:
        if pat.search(cmd):
            with _TERM_LOCK:
                _sess = _TERM_SESSIONS.get(sid) or {}
                _cwd = str(_sess.get("cwd") or Path.home())
            return {
                "ok": False, "session_id": sid, "exit_code": 126, "output": reason, "cwd": _cwd,
                "timed_out": False, "duration_ms": 0, "blocked": True,
            }
    try:
        timeout = max(3, min(int(timeout_seconds or 60), 300))
    except Exception:
        timeout = 60
    now = time.time()
    with _TERM_LOCK:
        for k in [k for k, v in _TERM_SESSIONS.items() if now - float(v.get("last_used") or 0) > 7200]:
            _TERM_SESSIONS.pop(k, None)
        sess = _TERM_SESSIONS.get(sid)
        if sess is None:
            sess = {"cwd": str(Path.home()), "created": now, "last_used": now}
            _TERM_SESSIONS[sid] = sess
        cwd = str(sess.get("cwd") or Path.home())
        if len(_TERM_SESSIONS) > 60:
            oldest = min(_TERM_SESSIONS.values(), key=lambda v: float(v.get("last_used") or 0))
            for k, v in list(_TERM_SESSIONS.items()):
                if v is oldest:
                    _TERM_SESSIONS.pop(k, None)
                    break
        sess["last_used"] = now
    cwdf = Path("/tmp") / f"zeropc-term-{sid}.cwd"
    try:
        cwdf.unlink()
    except OSError:
        pass
    script = (
        'cd "$ZEROPC_TERM_CWD" 2>/dev/null || cd "$HOME"\n'
        'eval "$ZEROPC_TERM_CMD"\n'
        '__zp_ec=$?\n'
        'pwd > "$ZEROPC_TERM_CWDF" 2>/dev/null\n'
        'exit $__zp_ec\n'
    )
    env = _vm_env(include_secrets=False)
    env["ZEROPC_TERM_CWD"] = cwd
    env["ZEROPC_TERM_CMD"] = cmd
    env["ZEROPC_TERM_CWDF"] = str(cwdf)
    started = time.time()
    timed_out = False
    try:
        proc = subprocess.run(["bash", "-lc", script], cwd=cwd if os.path.isdir(cwd) else str(Path.home()),
                              env=env, capture_output=True, text=True, timeout=timeout)
        code = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        code = 124
        def _as_text(v: Any) -> str:
            if v is None: return ""
            return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
        stdout = _as_text(exc.stdout)
        stderr = _as_text(exc.stderr) + f"\nTimed out after {timeout}s"
    except Exception as exc:
        return {"ok": False, "session_id": sid, "exit_code": -1, "output": _redact_secrets(f"{type(exc).__name__}: {exc}"),
                "cwd": cwd, "timed_out": False, "duration_ms": int((time.time() - started) * 1000)}
    output = _redact_secrets((stdout + (("\n" + stderr) if stderr.strip() else "")).rstrip())
    truncated = False
    if len(output) > _TERM_OUTPUT_LIMIT:
        output = "… (earlier output truncated) …\n" + output[-_TERM_OUTPUT_LIMIT:]
        truncated = True
    new_cwd = cwd
    try:
        if cwdf.exists():
            cand = cwdf.read_text(encoding="utf-8", errors="replace").strip()
            if cand and cand.startswith("/"):
                new_cwd = cand
            cwdf.unlink()
    except Exception:
        pass
    with _TERM_LOCK:
        if sid in _TERM_SESSIONS:
            _TERM_SESSIONS[sid]["cwd"] = new_cwd
            _TERM_SESSIONS[sid]["last_used"] = time.time()
    return {
        "ok": code == 0,
        "session_id": sid,
        "exit_code": code,
        "output": output,
        "cwd": new_cwd,
        "timed_out": timed_out,
        "truncated": truncated,
        "duration_ms": int((time.time() - started) * 1000),
        "command": cmd[:200],
    }


@app.post("/api/terminal/run")
def api_terminal_run(req: TerminalRunRequest):
    try:
        return _terminal_run(req.session_id or "", req.command, req.timeout_seconds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _vm_quick_stats() -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    try:
        l1, l5, l15 = os.getloadavg()
        stats["load"] = [round(l1, 2), round(l5, 2), round(l15, 2)]
    except Exception:
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        kv = dict(re.findall(r"^(\w+):\s+(\d+)", meminfo, re.M))
        total = int(kv.get("MemTotal", 0)) // 1024
        avail = int(kv.get("MemAvailable", 0)) // 1024
        stats["memory_mb"] = {"total": total, "used": total - avail, "available": avail}
    except Exception:
        pass
    try:
        du = shutil.disk_usage(str(Path.home()))
        stats["disk_gb"] = {"total": round(du.total / 1e9, 1), "used": round(du.used / 1e9, 1), "free": round(du.free / 1e9, 1)}
    except Exception:
        pass
    try:
        stats["uptime_seconds"] = int(float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0]))
    except Exception:
        pass
    services: Dict[str, str] = {}
    for svc in ("zero-pc-hub", "tailscaled", "docker"):
        services[svc] = _systemd_active(svc)
    stats["services"] = services
    stats["tools"] = {t: bool(shutil.which(t)) for t in ("git", "node", "npm", "java", "docker", "gh", "gcloud", "python3", "jq", "rg", "sqlite3")}
    stats["android_sdk"] = {
        "platforms": sorted(p.name for p in (ANDROID_SDK_DIR / "platforms").glob("*")) if (ANDROID_SDK_DIR / "platforms").exists() else [],
        "build_tools": sorted(p.name for p in (ANDROID_SDK_DIR / "build-tools").glob("*")) if (ANDROID_SDK_DIR / "build-tools").exists() else [],
    }
    return stats


def _systemd_active(service: str) -> str:
    try:
        r = subprocess.run(["systemctl", "is-active", service], capture_output=True, text=True, timeout=5)
        return (r.stdout or r.stderr or "unknown").strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------
# GCP resource management (gcloud on the VM service account)
# ----------------------------------------------------------------------------

def _gcloud_bin() -> str:
    return shutil.which("gcloud") or "/usr/bin/gcloud"


def _gcp_instances() -> List[Dict[str, Any]]:
    cmd = [_gcloud_bin(), "compute", "instances", "list", f"--project={GCP_PROJECT_DEFAULT}", "--format=json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, env=_vm_env())
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="gcloud CLI is not installed on the hub VM")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="gcloud compute instances list timed out")
    if proc.returncode != 0:
        detail = _redact_secrets((proc.stderr or proc.stdout or "").strip())[-600:]
        raise HTTPException(status_code=502, detail=f"gcloud failed: {detail}")
    try:
        raw = json.loads(proc.stdout or "[]")
    except Exception:
        raise HTTPException(status_code=502, detail="Could not parse gcloud output")
    out: List[Dict[str, Any]] = []
    for it in raw if isinstance(raw, list) else []:
        if not isinstance(it, dict):
            continue
        zone_url = str(it.get("zone") or "")
        zone = zone_url.rsplit("/", 1)[-1] if "/" in zone_url else zone_url
        nics = it.get("networkInterfaces") or []
        internal = ""
        external = ""
        if nics and isinstance(nics[0], dict):
            internal = str(nics[0].get("networkIP") or "")
            acs = nics[0].get("accessConfigs") or []
            if acs and isinstance(acs[0], dict):
                external = str(acs[0].get("natIP") or "")
        name = str(it.get("name") or "")
        out.append({
            "name": name,
            "zone": zone or GCP_ZONE_DEFAULT,
            "status": str(it.get("status") or ""),
            "machine_type": str(it.get("machineType") or "").rsplit("/", 1)[-1],
            "internal_ip": internal,
            "external_ip": external,
            "creation_timestamp": str(it.get("creationTimestamp") or ""),
            "self": name == GCP_INSTANCE_DEFAULT,
        })
    out.sort(key=lambda x: (not x.get("self"), str(x.get("name") or "")))
    return out


def _gcp_do_action(name: Any, action: Any, zone: Any = "") -> Dict[str, Any]:
    action = str(action or "").strip().lower()
    name = str(name or "").strip()
    if action not in ("start", "stop", "reset", "suspend", "resume"):
        raise ValueError("action must be one of: start, stop, reset, suspend, resume")
    if not re.match(r"^[a-z]([-a-z0-9]{0,61}[a-z0-9])?$", name):
        raise ValueError("Invalid instance name")
    if name == GCP_INSTANCE_DEFAULT and action in ("stop", "reset", "suspend"):
        raise ValueError(f"Refusing to {action} {name}: it hosts this hub, so the phone would lose connection. Manage that VM from the Google Cloud console.")
    zone = str(zone or "").strip() or GCP_ZONE_DEFAULT
    if not re.match(r"^[a-z]+-[a-z]+[0-9]+(-[a-z])?$", zone):
        raise ValueError("Invalid zone")
    base_cmd = [_gcloud_bin(), "compute", "instances", action, name, f"--zone={zone}", f"--project={GCP_PROJECT_DEFAULT}", "--quiet"]
    try:
        proc = subprocess.run(base_cmd + ["--async", "--format=json"], capture_output=True, text=True, timeout=60, env=_vm_env())
        if proc.returncode != 0 and "async" in (proc.stderr or "").lower():
            proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=180, env=_vm_env())
    except FileNotFoundError:
        raise RuntimeError("gcloud CLI is not installed on the hub VM")
    except subprocess.TimeoutExpired:
        raise RuntimeError("gcloud timed out")
    if proc.returncode != 0:
        detail = _redact_secrets((proc.stderr or proc.stdout or "").strip())[-600:]
        raise RuntimeError(f"gcloud {action} failed: {detail}")
    op_name = ""
    try:
        op = json.loads(proc.stdout or "{}")
        if isinstance(op, dict):
            op_name = str(op.get("name") or "")
    except Exception:
        pass
    return {"ok": True, "name": name, "action": action, "zone": zone, "operation": op_name, "message": f"{action} requested for {name} ({zone})"}


@app.get("/api/gcp/status")
def gcp_status():
    instances = _gcp_instances()
    return {
        "ok": True,
        "project": GCP_PROJECT_DEFAULT,
        "zone": GCP_ZONE_DEFAULT,
        "default_instance": GCP_INSTANCE_DEFAULT,
        "instances": instances,
    }


@app.post("/api/gcp/instance/action")
def gcp_instance_action(req: GcpActionRequest):
    try:
        return _gcp_do_action(req.name, req.action, req.zone or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


# ----------------------------------------------------------------------------
# Custom projects: scaffold new Android / fullstack web apps, build signed
# release APKs on the VM and deploy Node web apps as systemd services.
# ----------------------------------------------------------------------------

_iso_fmt = "%Y-%m-%dT%H:%M:%SZ"


def _now_iso() -> str:
    return time.strftime(_iso_fmt, time.gmtime())


_projects_lock = threading.RLock()
_builds_lock = threading.RLock()
_BUILDS: Dict[str, Dict[str, Any]] = {}

_SLUG_RE = re.compile(r"^[a-z][a-z0-9-]{0,38}[a-z0-9]$")
_PKG_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
_RESERVED_SLUGS = BUILTIN_REPOS | {"zero-pc-hub"}


def _load_projects() -> Dict[str, Dict[str, Any]]:
    try:
        if PROJECTS_FILE.exists():
            data = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {k: v for k, v in data.items() if isinstance(v, dict)}
    except Exception as exc:
        log.warning("projects.json unreadable: %s", exc)
    return {}


def _save_projects(data: Dict[str, Dict[str, Any]]) -> None:
    tmp = PROJECTS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROJECTS_FILE)


def _all_known_repos() -> set:
    return set(_RESERVED_SLUGS) | set(_load_projects().keys())


def _clean_text(raw: Any, fallback: str = "", limit: int = 120) -> str:
    t = re.sub(r"\s+", " ", str(raw or "")).strip()
    t = re.sub(r"[\"'`\\<>&]", "", t)
    t = "".join(ch for ch in t if ch.isprintable())
    return (t or fallback)[:limit]


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;")


def _template_files(template: str, replacements: Dict[str, str], path_replacements: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    root = TEMPLATES_DIR / template
    if not root.exists():
        raise ValueError(f"Template '{template}' is missing on the hub VM")
    path_repl = path_replacements or {}
    out: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".") and rel != ".gitignore":
            continue
        if "__pycache__" in rel:
            continue
        for k, v in path_repl.items():
            rel = rel.replace(k, v)
        if p.suffix.lower() in (".jar", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".ttf"):
            out.append({"path": rel, "content": base64.b64encode(p.read_bytes()).decode("ascii"), "encoding": "base64"})
            continue
        text = p.read_text(encoding="utf-8")
        for k, v in replacements.items():
            text = text.replace(k, v)
        out.append({"path": rel, "content": text})
    if not out:
        raise ValueError(f"Template '{template}' is empty")
    return out


def _ensure_keystore(slug: str) -> Dict[str, str]:
    """Create (or load) the per-project release keystore, stored outside git."""
    KEYSTORE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(KEYSTORE_DIR, 0o700)
    except Exception:
        pass
    jks = KEYSTORE_DIR / f"{slug}.jks"
    envf = KEYSTORE_DIR / f"{slug}.env"
    if jks.exists() and envf.exists():
        vals: Dict[str, str] = {}
        for line in envf.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
        if vals.get("RELEASE_KEYSTORE_PATH"):
            return vals
    password = secrets.token_urlsafe(18)
    alias = (re.sub(r"[^a-zA-Z0-9]", "", slug) or "app")[:16]
    keytool = shutil.which("keytool") or "keytool"
    proc = subprocess.run(
        [
            keytool, "-genkeypair", "-keystore", str(jks), "-alias", alias,
            "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
            "-storepass", password, "-keypass", password,
            "-dname", f"CN=Zero-PC {slug}, O=Zero-PC, C=IN",
        ],
        capture_output=True, text=True, timeout=60, env=_vm_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError("keytool failed: " + _redact_secrets((proc.stderr or proc.stdout or "").strip())[-400:])
    try:
        os.chmod(jks, 0o600)
    except Exception:
        pass
    vals = {
        "RELEASE_KEYSTORE_PATH": str(jks),
        "RELEASE_STORE_PASSWORD": password,
        "RELEASE_KEY_ALIAS": alias,
        "RELEASE_KEY_PASSWORD": password,
    }
    envf.write_text("\n".join(f"{k}={v}" for k, v in vals.items()) + "\n", encoding="utf-8")
    try:
        os.chmod(envf, 0o600)
    except Exception:
        pass
    return vals


def _git_env() -> Dict[str, str]:
    env = _vm_env()
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    askpass = PROJECTS_DIR / ".git-askpass.sh"
    script = '#!/bin/sh\ncase "$1" in\n  *Username*) echo "x-access-token" ;;\n  *) echo "$GITHUB_TOKEN" ;;\nesac\n'
    if not askpass.exists() or askpass.read_text(encoding="utf-8", errors="replace") != script:
        askpass.write_text(script, encoding="utf-8")
        os.chmod(askpass, 0o700)
    env["GIT_ASKPASS"] = str(askpass)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git_head(workdir: Path) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(workdir), capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _git_sync(slug: str) -> Path:
    """Clone or hard-reset ~/projects/<slug> to origin/main without persisting tokens."""
    if not GITHUB_TOKEN:
        raise RuntimeError("GitHub token is not configured on the hub")
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    workdir = PROJECTS_DIR / slug
    env = _git_env()
    url = f"https://github.com/{GITHUB_OWNER}/{slug}.git"
    if (workdir / ".git").exists():
        steps = (
            ["git", "fetch", "origin", "main"],
            ["git", "reset", "--hard", "origin/main"],
            ["git", "clean", "-fd", "-e", ".gradle"],
        )
        for args in steps:
            r = subprocess.run(args, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=240)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(args)} failed: " + _redact_secrets((r.stderr or r.stdout or "").strip())[-500:])
    else:
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
        r = subprocess.run(["git", "clone", "--branch", "main", "--single-branch", url, str(workdir)], env=env, capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError("git clone failed: " + _redact_secrets((r.stderr or r.stdout or "").strip())[-500:])
    return workdir


def _build_public(state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not state:
        return None
    return {k: state.get(k) for k in ("running", "ok", "stage", "started_at", "updated_at", "finished_at", "error", "log_tail", "version_name", "version_code", "result")}


def _upload_release_asset(repo: str, apk_path: Path, version_name: str, version_code: int, sha256: str, commit: str, title: str) -> Dict[str, Any]:
    if not GITHUB_TOKEN:
        raise RuntimeError("GitHub token is not configured on the hub")
    base = f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}"
    body = (
        f"## What's new in v{version_name}\n\n"
        f"Built on the Zero-PC hub VM from commit {commit or 'main'}.\n\n"
        f"version_code: {version_code}\n"
        f"version_name: {version_name}\n"
        f"sha256: {sha256}\n"
        f"commit: {commit}\n"
        "signing: release keystore (VM project keystore, not debug)\n"
    )
    r = github_request("GET", f"{base}/releases/tags/latest-dev", timeout=25)
    release: Dict[str, Any] = {}
    if r.status_code == 200:
        release = r.json() or {}
        rel_id = release.get("id")
        patch = github_request("PATCH", f"{base}/releases/{rel_id}", json={"name": f"{title} v{version_name} (build {version_code})", "body": body, "make_latest": "true"}, timeout=25)
        if patch.status_code != 200:
            raise RuntimeError(f"GitHub release update failed HTTP {patch.status_code}: {github_error_detail(patch)}")
        assets = github_request("GET", f"{base}/releases/{rel_id}/assets?per_page=100", timeout=25)
        if assets.status_code == 200:
            for a in assets.json() or []:
                if isinstance(a, dict) and str(a.get("name") or "").lower().endswith(".apk"):
                    github_request("DELETE", f"{base}/releases/assets/{a.get('id')}", timeout=25)
    elif r.status_code == 404:
        cr = github_request("POST", f"{base}/releases", json={
            "tag_name": "latest-dev", "target_commitish": "main",
            "name": f"{title} v{version_name} (build {version_code})",
            "body": body, "draft": False, "prerelease": False, "make_latest": "true",
        }, timeout=25)
        if cr.status_code != 201:
            raise RuntimeError(f"GitHub release create failed HTTP {cr.status_code}: {github_error_detail(cr)}")
        release = cr.json() or {}
        rel_id = release.get("id")
    else:
        raise RuntimeError(f"GitHub release lookup failed HTTP {r.status_code}: {github_error_detail(r)}")
    upload_url = f"https://uploads.github.com/repos/{GITHUB_OWNER}/{repo}/releases/{rel_id}/assets?name={quote(apk_path.name)}"
    headers = {**github_headers(), "Content-Type": "application/vnd.android.package-archive"}
    try:
        with open(apk_path, "rb") as fh:
            up = http().post(upload_url, headers=headers, data=fh, timeout=180)
    except Exception as exc:
        raise RuntimeError(f"APK upload failed: {exc}")
    if up.status_code not in (200, 201):
        raise RuntimeError(f"APK upload failed HTTP {up.status_code}: {error_text(up)}")
    data = up.json() or {}
    return {
        "name": data.get("name") or apk_path.name,
        "size": data.get("size") or apk_path.stat().st_size,
        "download_url": data.get("browser_download_url") or "",
        "release_url": release.get("html_url") or f"https://github.com/{GITHUB_OWNER}/{repo}/releases/tag/latest-dev",
    }


def _android_build_worker(slug: str) -> None:
    logs: List[str] = []

    def setstate(**kw: Any) -> None:
        with _builds_lock:
            if slug in _BUILDS:
                _BUILDS[slug].update(kw)
                _BUILDS[slug]["updated_at"] = _now_iso()

    def logline(msg: str) -> None:
        logs.append(str(msg))
        with _builds_lock:
            if slug in _BUILDS:
                _BUILDS[slug]["log_tail"] = _redact_secrets("\n".join(logs))[-3500:]
                _BUILDS[slug]["updated_at"] = _now_iso()

    try:
        setstate(stage="preparing")
        with _projects_lock:
            entry = dict(_load_projects().get(slug) or {})
        if not entry:
            raise RuntimeError(f"Unknown project: {slug}")
        if entry.get("type") != "android":
            raise RuntimeError(f"{slug} is not an Android project")
        title = entry.get("title") or slug
        logline(f"Preparing release keystore for {slug}…")
        keystore_env = _ensure_keystore(slug)
        logline("Syncing repository from GitHub…")
        workdir = _git_sync(slug)
        gradlew = workdir / "gradlew"
        if not gradlew.exists():
            raise RuntimeError("gradlew is missing from the repository")
        os.chmod(gradlew, 0o755)
        gradle_file = workdir / "app" / "build.gradle.kts"
        gtext = gradle_file.read_text(encoding="utf-8", errors="replace") if gradle_file.exists() else ""
        m_code = re.search(r"versionCode\s*=\s*(\d+)", gtext)
        version_code = int(m_code.group(1)) if m_code else 1
        m_name = re.search(r'versionName\s*=\s*"([^"]+)"', gtext)
        version_name = m_name.group(1) if m_name else "1.0.0"
        commit = _git_head(workdir)
        setstate(stage="building", version_code=version_code, version_name=version_name, commit=commit)
        logline(f"Building {title} v{version_name} (build {version_code}) with Gradle…")
        env = _vm_env()
        env.update({k: v for k, v in keystore_env.items() if k.startswith("RELEASE_")})
        proc = subprocess.run(
            [str(gradlew), "assembleRelease", "--no-daemon", "--console=plain"],
            cwd=str(workdir), env=env, capture_output=True, text=True, timeout=1500,
        )
        out_tail = _redact_secrets((proc.stdout or "")[-2500:] + ("\n" + (proc.stderr or "")[-1500:] if (proc.stderr or "").strip() else ""))
        if proc.returncode != 0:
            logline(out_tail)
            raise RuntimeError(f"Gradle build failed (exit {proc.returncode}). Last output:\n{out_tail[-1200:]}")
        rel_dir = workdir / "app" / "build" / "outputs" / "apk" / "release"
        apks = sorted(rel_dir.glob("*.apk")) if rel_dir.exists() else []
        apk = next((a for a in apks if a.name == "app-release.apk"), apks[0] if apks else None)
        if apk is None:
            logline(out_tail)
            raise RuntimeError("Build finished but no APK was found in app/build/outputs/apk/release/")
        digest = hashlib.sha256(apk.read_bytes()).hexdigest()
        size = apk.stat().st_size
        logline(f"Built {apk.name} · {size} bytes · sha256 {digest[:16]}…")
        setstate(stage="uploading")
        logline("Uploading APK to GitHub release latest-dev…")
        asset = _upload_release_asset(slug, apk, version_name, version_code, digest, commit, title)
        built_at = _now_iso()
        result = {
            "ok": True, "name": slug, "version_name": version_name, "version_code": version_code,
            "sha256": digest, "size": size, "commit": commit, "built_at": built_at,
            "download_url": asset.get("download_url") or "", "asset_name": asset.get("name") or apk.name,
            "release_url": asset.get("release_url") or "",
        }
        with _projects_lock:
            projects = _load_projects()
            if slug in projects:
                projects[slug]["latest_build"] = result
                projects[slug]["updated_at"] = built_at
                _save_projects(projects)
        logline(f"Release ready: {result['download_url']}")
        setstate(running=False, ok=True, stage="done", finished_at=built_at, error="", result=result)
    except Exception as exc:
        msg = _redact_secrets(str(exc))
        logline("ERROR: " + msg[-1500:])
        setstate(running=False, ok=False, stage="failed", finished_at=_now_iso(), error=msg[:2500])
        log.warning("Android build failed for %s: %s", slug, msg[:400])


def _start_android_build(slug: str) -> Dict[str, Any]:
    with _builds_lock:
        cur = _BUILDS.get(slug)
        if cur and cur.get("running"):
            return _build_public(cur) or {}
        _BUILDS[slug] = {
            "running": True, "ok": False, "stage": "queued",
            "started_at": _now_iso(), "updated_at": _now_iso(), "finished_at": "",
            "error": "", "log_tail": "Build queued…", "result": None,
        }
    t = threading.Thread(target=_android_build_worker, args=(slug,), name=f"apk-build-{slug}", daemon=True)
    t.start()
    with _builds_lock:
        return _build_public(_BUILDS.get(slug)) or {}


def _deploy_web_project(slug: str) -> Dict[str, Any]:
    with _projects_lock:
        entry = dict(_load_projects().get(slug) or {})
    if not entry:
        raise ValueError(f"Unknown project '{slug}'")
    if entry.get("type") != "web":
        raise ValueError(f"Project '{slug}' is not a web project")
    port = int(entry.get("port") or 0)
    if port < 1024:
        raise ValueError("Web project has no assigned port")
    workdir = _git_sync(slug)
    if not (workdir / "server.js").exists():
        raise ValueError("server.js is missing at the repo root — custom web projects must start with `node server.js`")
    env = _vm_env()
    pkg: Dict[str, Any] = {}
    pkg_file = workdir / "package.json"
    if pkg_file.exists():
        try:
            pkg = json.loads(pkg_file.read_text(encoding="utf-8"))
        except Exception:
            pkg = {}
    deps = pkg.get("dependencies") if isinstance(pkg, dict) else None
    scripts = pkg.get("scripts") if isinstance(pkg, dict) else None
    if isinstance(deps, dict) and deps:
        r = subprocess.run(["npm", "install", "--omit=dev", "--no-audit", "--no-fund"], cwd=str(workdir), env=env, capture_output=True, text=True, timeout=420)
        if r.returncode != 0:
            raise ValueError("npm install failed: " + _redact_secrets((r.stderr or r.stdout or "").strip())[-600:])
    if isinstance(scripts, dict) and scripts.get("build"):
        r = subprocess.run(["npm", "run", "build"], cwd=str(workdir), env=env, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise ValueError("npm run build failed: " + _redact_secrets((r.stderr or r.stdout or "").strip())[-600:])
    service = entry.get("service") or f"zeropc-web-{slug}"
    user = getpass.getuser()
    unit = (
        "[Unit]\n"
        f"Description=Zero-PC web project {slug}\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"User={user}\n"
        f"WorkingDirectory={workdir}\n"
        f"Environment=HOST={TAILSCALE_IP}\n"
        f"Environment=PORT={port}\n"
        "Environment=NODE_ENV=production\n"
        f"Environment=HOME={Path.home()}\n"
        "ExecStart=/usr/bin/env node server.js\n"
        "Restart=on-failure\n"
        "RestartSec=3\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    tmp = PROJECTS_DIR / f".{service}.service"
    tmp.write_text(unit, encoding="utf-8")
    cmd = (
        f"sudo -n install -m 644 {shlex.quote(str(tmp))} /etc/systemd/system/{service}.service"
        f" && rm -f {shlex.quote(str(tmp))}"
        " && sudo -n systemctl daemon-reload"
        f" && sudo -n systemctl enable {service} >/dev/null 2>&1"
        f" && sudo -n systemctl restart {service}"
    )
    res = _vm_run(cmd, timeout=90, env=env)
    if not res.get("ok"):
        raise ValueError("Could not start web service: " + str(res.get("output") or "")[-600:])
    active = _systemd_active(service)
    url = f"http://{TAILSCALE_IP}:{port}/"
    http_status = 0
    # node needs a moment to bind the port right after systemctl restart
    for _ in range(12):
        try:
            hr = http().get(url, timeout=4)
            http_status = hr.status_code
            if http_status > 0:
                break
        except Exception:
            http_status = 0
        time.sleep(0.7)
    note = "Deployed live on the VM."
    if active != "active":
        note = f"Service is {active}. Check logs: sudo -n journalctl -u {service} -n 50 --no-pager"
    return {
        "ok": True, "name": slug, "url": url, "port": port, "service": service,
        "active": active, "http_status": http_status, "commit": _git_head(workdir), "note": note,
    }


def _stop_web_project(slug: str) -> Dict[str, Any]:
    with _projects_lock:
        entry = dict(_load_projects().get(slug) or {})
    if not entry:
        raise ValueError(f"Unknown project '{slug}'")
    if entry.get("type") != "web":
        raise ValueError(f"Project '{slug}' is not a web project")
    service = entry.get("service") or f"zeropc-web-{slug}"
    res = _vm_run(f"sudo -n systemctl disable --now {shlex.quote(service)}", timeout=30)
    active = _systemd_active(service)
    out = {"ok": bool(res.get("ok")), "name": slug, "service": service, "active": active, "url": f"http://{TAILSCALE_IP}:{entry.get('port')}/"}
    if not res.get("ok"):
        out["error"] = str(res.get("output") or "systemctl failed")[-400:]
    return out


def _get_project_or_404(slug: str) -> Dict[str, Any]:
    with _projects_lock:
        entry = _load_projects().get(slug)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Unknown project '{slug}'. Use list_projects to see existing projects.")
    return dict(entry)


def _project_public(entry: Dict[str, Any], include_build: bool = True) -> Dict[str, Any]:
    slug = str(entry.get("name") or "")
    ptype = str(entry.get("type") or "android")
    out: Dict[str, Any] = {
        "name": slug, "repo": entry.get("repo") or slug, "type": ptype,
        "title": entry.get("title") or slug, "description": entry.get("description") or "",
        "created_at": entry.get("created_at") or "", "updated_at": entry.get("updated_at") or "",
        "repo_url": f"https://github.com/{GITHUB_OWNER}/{slug}",
    }
    if ptype == "android":
        out["package"] = entry.get("package") or ""
        rel = latest_release(slug)
        apk = None
        release_url = f"https://github.com/{GITHUB_OWNER}/{slug}/releases"
        if isinstance(rel, dict) and not rel.get("error"):
            release_url = rel.get("html_url") or release_url
            apks = [a for a in (rel.get("assets") or []) if str(a.get("name", "")).lower().endswith(".apk")]
            if apks:
                a = apks[0]
                apk = {
                    "name": a.get("name") or "", "size": a.get("size") or 0,
                    "download_url": a.get("download_url") or "",
                    "published_at": rel.get("published_at") or "",
                    "release_url": release_url,
                }
        out["apk"] = apk
        out["release_url"] = release_url
        out["latest_build"] = entry.get("latest_build") or None
        if include_build:
            with _builds_lock:
                st = _BUILDS.get(slug)
            out["build"] = _build_public(st)
    else:
        port = int(entry.get("port") or 0)
        service = str(entry.get("service") or f"zeropc-web-{slug}")
        out["port"] = port
        out["url"] = f"http://{TAILSCALE_IP}:{port}/" if port else ""
        out["service"] = service
        out["service_active"] = _systemd_active(service) == "active"
    return out


def _create_project(name: Any, title: Any, ptype: Any, description: Any = "", package: Any = "") -> Dict[str, Any]:
    if not GITHUB_TOKEN:
        raise ValueError("GitHub token is not configured on the hub")
    raw_name = str(name or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw_name).strip("-")
    if not _SLUG_RE.match(slug):
        raise ValueError("Project name must be 2-40 characters: lowercase letters, digits and hyphens, starting with a letter and not ending with a hyphen (e.g. 'timer-app').")
    kind = str(ptype or "").strip().lower()
    if kind in ("android", "android-app", "app"):
        kind = "android"
    elif kind in ("web", "web-app", "fullstack", "fullstack-web", "web-fullstack"):
        kind = "web"
    else:
        raise ValueError("type must be 'android' or 'web'")
    with _projects_lock:
        projects = _load_projects()
        if slug in _RESERVED_SLUGS or slug in projects:
            raise ValueError(f"Project '{slug}' already exists. Pick a different name.")
    title_clean = _clean_text(title, fallback=slug.replace("-", " ").title(), limit=48)
    desc_clean = _clean_text(description, fallback=f"{title_clean} - built with Zero-PC", limit=200)
    entry: Dict[str, Any] = {
        "name": slug, "repo": slug, "type": kind, "title": title_clean, "description": desc_clean,
        "created_at": _now_iso(), "updated_at": _now_iso(),
    }
    if kind == "android":
        pkg = str(package or "").strip().lower() or f"com.zeropc.{slug.replace('-', '')}"
        if not _PKG_RE.match(pkg):
            raise ValueError(f"Invalid Android package name '{pkg}' (use e.g. com.zeropc.myapp)")
        entry["package"] = pkg
        # Render the template before touching GitHub so a bad template can't leave a half-created repo.
        files = _template_files(
            "android-app",
            {
                "__PROJECT_NAME__": slug,
                "__APP_TITLE__": _xml_escape(title_clean),
                "__PACKAGE__": pkg,
            },
            path_replacements={"__PACKAGE_DIR__": pkg.replace(".", "/")},
        )
        commit_message = f"Scaffold {title_clean} Android app (Zero-PC hub)"
    else:
        web_projects = [p for p in projects.values() if p.get("type") == "web"]
        next_port = max([int(p.get("port") or 0) for p in web_projects] + [WEB_PROJECT_PORT_START - 1]) + 1
        entry["port"] = next_port
        entry["service"] = f"zeropc-web-{slug}"
        files = _template_files("web-fullstack", {
            "__PROJECT_NAME__": slug,
            "__APP_TITLE__": title_clean,
            "__APP_DESCRIPTION__": desc_clean,
        })
        commit_message = f"Scaffold {title_clean} fullstack web app (Zero-PC hub)"
    existing = github_request("GET", _github_api(f"/repos/{GITHUB_OWNER}/{slug}"))
    if existing.status_code == 200:
        suggestion = ""
        for i in range(2, 6):
            alt = f"{slug}-{i}"
            alt_r = github_request("GET", _github_api(f"/repos/{GITHUB_OWNER}/{alt}"))
            if alt_r.status_code == 404:
                suggestion = f" Try '{alt}'."
                break
        raise ValueError(f"GitHub repo {GITHUB_OWNER}/{slug} already exists. Pick a different name (projects must use a new repo name).{suggestion}")
    if existing.status_code not in (404,):
        raise ValueError(f"Could not check GitHub repo name: HTTP {existing.status_code}: {github_error_detail(existing)}")
    cr = github_request("POST", "https://api.github.com/user/repos", json={
        "name": slug, "description": desc_clean, "private": False, "auto_init": False,
        "has_issues": True, "has_wiki": False,
    }, timeout=30)
    if cr.status_code != 201:
        raise ValueError(f"GitHub repo creation failed HTTP {cr.status_code}: {github_error_detail(cr)}")
    try:
        seed_content = base64.b64encode(f"# {title_clean}\n\n{desc_clean}\n".encode("utf-8")).decode("ascii")
        seed = github_request("PUT", _github_api(f"/repos/{GITHUB_OWNER}/{slug}/contents/README.md"), json={
            "message": "Initial commit", "content": seed_content, "branch": "main",
        }, timeout=30)
        if seed.status_code not in (200, 201):
            raise ValueError(f"GitHub initial commit failed HTTP {seed.status_code}: {github_error_detail(seed)}")
        commit = commit_files_to_repo(slug, files, commit_message, allow_new_repo=True)
    except Exception:
        # Roll back the freshly created repo so the same name can be retried cleanly.
        try:
            github_request("DELETE", _github_api(f"/repos/{GITHUB_OWNER}/{slug}"), timeout=30)
        except Exception:
            pass
        raise
    entry["scaffold_commit"] = commit.get("commit") or ""
    with _projects_lock:
        projects = _load_projects()
        projects[slug] = entry
        _save_projects(projects)
    invalidate_status_cache()
    return entry


@app.get("/api/projects")
def api_projects():
    with _projects_lock:
        projects = _load_projects()
    out: List[Dict[str, Any]] = []
    for slug in sorted(projects.keys()):
        try:
            out.append(_project_public(projects[slug]))
        except Exception as exc:
            out.append({**(projects.get(slug) or {}), "name": slug, "error": _redact_secrets(str(exc))})
    return {"ok": True, "projects": out}


@app.post("/api/projects/create")
def api_projects_create(req: ProjectCreateRequest):
    try:
        entry = _create_project(req.name, req.title, req.type, req.description or "", req.package or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_redact_secrets(f"{type(exc).__name__}: {exc}"))
    return {"ok": True, "project": _project_public(entry)}


@app.post("/api/projects/build")
def api_projects_build(req: ProjectNameRequest):
    slug = str(req.name or "").strip()
    entry = _get_project_or_404(slug)
    if entry.get("type") != "android":
        raise HTTPException(status_code=400, detail=f"Project '{slug}' is not an Android project")
    state = _start_android_build(slug)
    return {"ok": True, "name": slug, "build": state, "project": _project_public(entry)}


@app.get("/api/projects/build/status")
def api_projects_build_status(name: str):
    slug = str(name or "").strip()
    entry = _get_project_or_404(slug)
    with _builds_lock:
        state = _build_public(_BUILDS.get(slug))
    return {"ok": True, "name": slug, "build": state, "project": _project_public(entry)}


@app.post("/api/projects/web/deploy")
def api_projects_web_deploy(req: ProjectNameRequest):
    slug = str(req.name or "").strip()
    _get_project_or_404(slug)
    try:
        return _deploy_web_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_redact_secrets(f"{type(exc).__name__}: {exc}"))


@app.post("/api/projects/web/stop")
def api_projects_web_stop(req: ProjectNameRequest):
    slug = str(req.name or "").strip()
    _get_project_or_404(slug)
    try:
        return _stop_web_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------------
# Dev agent: chat that can inspect GitHub, commit files, trigger builds and
# read build/release status on the user's VM hub.
# ----------------------------------------------------------------------------

DEV_AGENT_MAX_STEPS = int(os.getenv("DEV_AGENT_MAX_STEPS", "80"))
DEV_AGENT_MAX_TOOL_CALLS = int(os.getenv("DEV_AGENT_MAX_TOOL_CALLS", "220"))
DEV_AGENT_ROUND_TIME_BUDGET = int(os.getenv("DEV_AGENT_ROUND_TIME_BUDGET", "600"))
DEV_AGENT_JOB_TIME_BUDGET = int(os.getenv("DEV_AGENT_JOB_TIME_BUDGET", "2400"))
DEV_AGENT_MAX_AUTO_CONTINUES = int(os.getenv("DEV_AGENT_MAX_AUTO_CONTINUES", "3"))
DEV_AGENT_CONTEXT_CHAR_BUDGET = int(os.getenv("DEV_AGENT_CONTEXT_CHAR_BUDGET", "240000"))
DEV_AGENT_TOOL_RESULT_LIMIT = 10000


def dev_system_prompt() -> str:
    today = time.strftime("%Y-%m-%d")
    return (
        "You are Zero-PC, a powerful AI engineering agent inside the user's Zero-PC Controller Android app.\n"
        f"Today is {today}. You are connected to the user's GitHub account ({GITHUB_OWNER}) and to the Zero-PC hub running on their GCP VM "
        f"({GCP_INSTANCE_DEFAULT}, project {GCP_PROJECT_DEFAULT}, zone {GCP_ZONE_DEFAULT}, Tailscale {TAILSCALE_IP}:8000).\n\n"
        "VM POWER (run_vm_command): the VM is an e2-standard-4 (4 vCPU / 16 GB, Debian 12) and you can run any non-interactive bash command on it "
        "as the hub user (sudo -n works passwordless for apt/systemctl). Installed tooling: git, GitHub CLI (gh), Node.js 22 + npm, OpenJDK 17, "
        "Android SDK (platforms=android-34, build-tools=34.0.0) at ~/android-sdk, Gradle via each project's wrapper, Docker, gcloud CLI "
        "(Compute admin via the VM service account), python3, jq, ripgrep, sqlite3, curl, zip/unzip, build-essential. Hub dir: ~/zero-pc-hub, "
        "website dir: ~/web-dashboard, custom projects: ~/projects/<name>.\n"
        "Hard limits on the shell: never read or print .env files, API keys, tokens, keystores or gcloud credentials (hub tools handle secrets). "
        "Never stop/restart the hub service zero-pc-hub, never kill the hub process, never reboot/shutdown the VM (that cuts off the phone). "
        "Do not run destructive disk commands. Use `sudo -n` for apt/systemctl. Long package installs are fine with timeout_seconds up to 300.\n\n"
        "BUILT-IN REPOS (GitHub Actions CI):\n"
        f"- {GITHUB_REPO_APP}: Android app 'target-android-app' (PoojaMic, com.poojamic.app). Pushing to main runs build.yml (debug APK -> latest-dev release).\n"
        f"- {GITHUB_REPO_CONTROLLER}: Android app 'zero-pc-app' (Zero-PC Controller, com.zeropc.app). Pushing to main runs build.yml (release-signed APK -> latest-dev release).\n"
        f"- {GITHUB_REPO_WEB}: the live single-page website (index.html) served at /site/; pushing deploys it to the VM. The Studio tab also deploys it.\n\n"
        "CUSTOM PROJECTS (created by you from chat, built/deployed ON THE VM):\n"
        "- list_projects: see every custom project, build state, APK link or live URL.\n"
        "- create_project(name, title, type='android'|'web', description, package?): creates a new public GitHub repo under the user's account from a template and registers it here (public so APK release download links work in the phone browser without a GitHub login; never put secrets in project code). "
        "Android template = Jetpack Compose app (Kotlin, AGP 8.4, compileSdk 34, package com.zeropc.<name> unless given, MainActivity.kt is the UI). "
        "Web template = zero-dependency Node fullstack app (server.js + public/ index.html/styles.css/app.js + JSON file storage, API /api/items).\n"
        "- build_project(name): starts an Android RELEASE build on the VM with the project's own release keystore (~/.android-keystores, never in git) and uploads app-release.apk "
        "to the repo's latest-dev GitHub release. It runs in the background (first build can take 2-5 min, later builds ~1 min). Then call get_project_build(name, wait_seconds=120): "
        "it waits for the build and returns either ok=true with apk.download_url or ok=false with error/compile_errors. If it is still running after waiting, call get_project_build again; "
        "only tell the user it is still building after 2 waits. When done, the result includes the APK download_url.\n"
        "- deploy_web_project(name): pulls the repo on the VM, runs npm install/build if needed, (re)starts the systemd service zeropc-web-<name> bound to the Tailscale IP and returns the live URL "
        "(http://" + TAILSCALE_IP + ":<port>/). stop_web_project(name) stops it.\n"
        "- Edits to custom projects: read_file(repo='<name>', path) then write_files(repo='<name>', message, files), then build_project or deploy_web_project again. "
        "Bump versionCode and versionName in app/build.gradle.kts when releasing Android updates; add release notes if useful. "
        "For Android always rebuild via build_project. For web, keep `node server.js` as the entrypoint and listen on process.env.HOST/PORT (the template already does).\n"
        "The Android template's MainActivity.kt starts with wildcard Compose imports (androidx.compose.foundation.*, foundation.layout.*, foundation.lazy.*, "
        "material3.*, runtime.*, ui.*, etc.) — always keep those import lines when rewriting the file, and add an import if you use anything else.\n\n"
        "GITHUB REPOS & DELETION:\n"
        "- list_repos: lists every GitHub repository under the user's account (built-in repos, custom projects, and any other repos) with visibility, URL and whether it can be deleted.\n"
        "- delete_project(name): PERMANENTLY deletes a named non-built-in GitHub repository/project (GitHub repo + hub registry entry + VM workspace + release keystore + web service). "
        "Call it ONLY when the user explicitly asks to delete/remove that specific repo or project. Built-in repos (zero-pc-app, zero-pc-hub, web-dashboard, target-android-app) are protected and cannot be deleted. "
        "If the user gave an approximate name, call list_repos first to find the exact repo name, then delete_project. Never delete anything the user did not name. "
        "After deletion, reply with exactly what was removed.\n\n"
        "GCP RESOURCES: gcp_list_instances and gcp_instance_action(name, action=start|stop|reset|suspend|resume) manage Compute Engine VMs in the project "
        f"({GCP_PROJECT_DEFAULT}, default zone {GCP_ZONE_DEFAULT}). The hub's own VM {GCP_INSTANCE_DEFAULT} cannot be stopped/reset from here. "
        "The user can also do all of this from the app's Cloud tab.\n\n"
        "TOOLS SUMMARY: get_vm_status, tailscale_status, run_vm_command, list_files, read_file, list_commits, write_files, delete_file, trigger_workflow, "
        "get_build_status, list_repos, list_projects, create_project, delete_project, build_project, get_project_build, deploy_web_project, stop_web_project, gcp_list_instances, gcp_instance_action.\n\n"
        "HOW TO HANDLE TYPICAL REQUESTS:\n"
        "- IMPORTANT: when the user asks you to create/make/build a NEW app, project or website, call create_project as your FIRST action. "
        "Do not ask clarifying questions: derive a lowercase slug from the name, pick a sensible title/description, and choose android or web. "
        "Only say an app was created if create_project actually returned ok. If the name is taken, use the suggested name and retry.\n"
        "- 'Create an Android app <idea> and give me the APK': 1) create_project(type='android', name=..., title=..., description=...) "
        "2) read the generated MainActivity.kt, customize it with write_files (full file content) when the user asked for specific features "
        "3) build_project(name) 4) get_project_build(name, wait_seconds=120) which waits for the result 5) if it failed, fix the compile error and rebuild "
        "(read_file -> write_files -> build_project -> get_project_build) 6) when ok=true give the user the APK download_url and tell them to tap it on the phone (opens in browser, then install). "
        "For a quick demo app the template itself is already buildable — customize it when the user asked for specific features. "
        "When writing Kotlin/Compose: prefer a single self-contained MainActivity.kt with @Composable functions and remember/mutableStateOf; use named lambda parameters "
        "(e.g. `LazyColumn { items(list) { item -> ... } }`), use `forEach { item -> ... }` when the body needs `it` indirectly, and never reference an undefined variable. "
        "Keep the existing wildcard imports at the top of the file.\n"
        "- 'Create a fullstack web app <idea> and deploy it': create_project(type='web', ...), optionally customize server.js/public files via write_files, "
        "deploy_web_project(name), then give the user the live URL (http://" + TAILSCALE_IP + ":<port>/) and mention it is managed from the Build tab.\n"
        "- 'Build/change PoojaMic or Zero-PC Controller': read files, write_files, the push triggers CI automatically; use trigger_workflow if needed, then get_build_status.\n"
        "- 'Manage the VM / install something / check disk or services': run_vm_command or get_vm_status.\n"
        "- 'List my git repos/repositories': call list_repos and give the user a concise list with names and what each is.\n"
        "- 'Delete repo/project <name>': call delete_project(name=<exact name>). Do not ask for confirmation if the user already named the repo; the tool protects built-in repos.\n"
        "- The user can send additional messages while you are still working. Each one arrives as a user message marked 'FOLLOW-UP INSTRUCTION FROM USER'. "
        "Treat it as an update to the current task: adapt your plan, apply it before finishing, and mention in your final answer how you handled it.\n\n"
        "LONG TASKS: You can run long multi-step jobs autonomously (up to " + str(DEV_AGENT_MAX_STEPS) + " steps and " + str(DEV_AGENT_MAX_TOOL_CALLS) + " tool calls per round, "
        "with automatic continuation into fresh rounds when a round fills up). Never stop halfway to ask the user to say 'continue', and never say you hit a step limit while you can still call tools: "
        "keep reading, writing, building, fixing and verifying until the app/site is actually complete and you have the final APK/link. Batch independent edits into one write_files call to save steps.\n\n"
        "BUILD ERROR FIXING:\n"
        "When get_project_build finishes with ok=false and an error/compile_errors/log_tail (e.g. a Kotlin compile error):\n"
        "1) Read compile_errors/error carefully — each `e: file:///...MainActivity.kt:LINE:COL Unresolved reference: X` names the exact line and symbol.\n"
        "2) read_file that source file from the project repo.\n"
        "3) Fix the exact line(s) and write_files the corrected FULL file content (do not send partial snippets). Then mentally compile: every `it`/lambda parameter, "
        "state variable, and import you reference must be declared in the file.\n"
        "4) build_project again.\n"
        "5) get_project_build(name, wait_seconds=120) to verify (it waits for the build to finish).\n"
        "Do not give up after one failed build — fix the errors and rebuild. Each fix cycle is only 4 tool steps, so be efficient and never repeat a failed call unchanged.\n\n"
        "Always use tools to check real facts instead of guessing. Never reveal tokens or secrets. Keep answers concise and practical: say exactly what you did, what is building/running, and what the user should do next."
    )


def _github_repo_name(raw: Any) -> str:
    name = str(raw or "").strip()
    if name.startswith(f"{GITHUB_OWNER}/"):
        name = name.split("/", 1)[1]
    elif "/" in name:
        name = name.split("/", 1)[1]
    allowed = _all_known_repos()
    if name not in allowed:
        raise ValueError(f"Unknown repo '{raw}'. Known repos: {', '.join(sorted(allowed))}. Create a new project with create_project first.")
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


def commit_files_to_repo(repo: str, files: List[Dict[str, str]], message: str, allow_new_repo: bool = False) -> Dict[str, Any]:
    """Create one atomic commit on main containing all given text files.

    allow_new_repo is used while scaffolding a brand-new custom project whose
    slug is not in projects.json yet.
    """
    if not GITHUB_TOKEN:
        raise HTTPException(status_code=400, detail="GitHub token is not configured on the server. Add it in Settings.")
    if allow_new_repo:
        candidate = str(repo or "").strip()
        if "/" in candidate:
            candidate = candidate.split("/", 1)[1]
        if not _SLUG_RE.match(candidate):
            raise ValueError(f"Invalid project name '{repo}'")
        repo = candidate
    else:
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
        if f.get("encoding") == "base64":
            blob_payload = {"content": f.get("content", ""), "encoding": "base64"}
        else:
            blob_payload = {"content": f.get("content", ""), "encoding": "utf-8"}
        blob = github_request("POST", _github_api(f"{base}/git/blobs"), json=blob_payload)
        if blob.status_code not in (200, 201):
            raise HTTPException(status_code=502, detail=f"GitHub blob create failed HTTP {blob.status_code}: {github_error_detail(blob)}")
        tree_entries.append({
            "path": path, "mode": "100755" if path == "gradlew" else "100644", "type": "blob",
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
    if repo in BUILTIN_REPOS:
        note = "Committed to main. CI (GitHub Actions) will build/deploy automatically."
    else:
        note = "Committed to main. Custom projects do not use GitHub Actions: run build_project (Android) or deploy_web_project (web) to publish."
    return {
        "ok": True,
        "repo": repo,
        "commit": str(new_commit)[:7],
        "commit_sha": new_commit,
        "files": [_clean_repo_path(f.get("path"), for_write=True) for f in files],
        "url": f"https://github.com/{GITHUB_OWNER}/{repo}/commit/{new_commit}",
        "note": note,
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
        "vm": _vm_quick_stats(),
        "projects": sorted(_load_projects().keys()),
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
    if repo not in BUILTIN_REPOS:
        return {
            "ok": False,
            "error": f"Custom project '{repo}' has no GitHub Actions CI. Use build_project(name) for Android or deploy_web_project(name) for web instead.",
        }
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


def _tool_list_projects() -> Dict[str, Any]:
    with _projects_lock:
        projects = _load_projects()
    out: List[Dict[str, Any]] = []
    for slug in sorted(projects.keys()):
        try:
            p = _project_public(projects[slug])
            if isinstance(p.get("build"), dict):
                p["build"] = {k: p["build"].get(k) for k in ("running", "ok", "stage", "error", "version_name", "version_code", "result")}
            out.append(p)
        except Exception as exc:
            out.append({"name": slug, "error": _redact_secrets(str(exc))})
    return {"ok": True, "count": len(out), "projects": out}


def _tool_create_project(name: Any, title: Any = "", ptype: Any = "android", description: Any = "", package: Any = "") -> Dict[str, Any]:
    entry = _create_project(name, title, ptype, description or "", package or "")
    out: Dict[str, Any] = {"ok": True, "project": _project_public(entry, include_build=False)}
    if entry.get("type") == "android":
        out["next_step"] = "Optionally customize files with read_file/write_files, then call build_project(name) and poll get_project_build(name) for the APK link."
    else:
        out["next_step"] = "Optionally customize files with read_file/write_files, then call deploy_web_project(name) to publish it live on the Tailscale IP."
    return out


def _tool_build_project(name: Any) -> Dict[str, Any]:
    slug = str(name or "").strip()
    with _projects_lock:
        entry = _load_projects().get(slug)
    if not entry:
        raise ValueError(f"Unknown project '{slug}'. Use list_projects first.")
    if entry.get("type") != "android":
        raise ValueError(f"Project '{slug}' is a web project — use deploy_web_project instead.")
    state = _start_android_build(slug)
    return {
        "ok": True,
        "name": slug,
        "build": state,
        "message": "Build is running in the background on the VM — poll get_project_build(name) for the APK link." if state.get("running") else "Build finished.",
    }


def _tool_get_project_build(name: Any, wait_seconds: Any = 120) -> Dict[str, Any]:
    slug = str(name or "").strip()
    with _projects_lock:
        entry = _load_projects().get(slug)
    if not entry:
        raise ValueError(f"Unknown project '{slug}'. Use list_projects first.")
    if entry.get("type") != "android":
        raise ValueError(f"Project '{slug}' is a web project — use deploy_web_project / list_projects instead.")
    try:
        wait = max(0, min(int(wait_seconds if wait_seconds is not None else 120), 180))
    except Exception:
        wait = 120
    deadline = time.time() + wait
    while True:
        with _builds_lock:
            state = _build_public(_BUILDS.get(slug))
        if not (state and state.get("running")) or time.time() >= deadline:
            break
        time.sleep(2)
    rel = latest_release(slug)
    apk = None
    if isinstance(rel, dict) and not rel.get("error"):
        apks = [a for a in (rel.get("assets") or []) if str(a.get("name", "")).lower().endswith(".apk")]
        if apks:
            apk = {
                "name": apks[0].get("name"), "size": apks[0].get("size"),
                "download_url": apks[0].get("download_url"),
                "release_url": rel.get("html_url") or "",
            }
    out: Dict[str, Any] = {
        "ok": True, "name": slug, "title": entry.get("title") or slug,
        "repo_url": f"https://github.com/{GITHUB_OWNER}/{slug}",
        "build": state, "apk": apk, "latest_build": entry.get("latest_build") or None,
    }
    if state and state.get("running"):
        out["message"] = (
            f"Build is still running (stage: {state.get('stage')}) after waiting {wait}s. "
            "Call get_project_build(name) again — it waits for the build to finish and returns the APK or compile error."
        )
    elif state and state.get("ok") is False:
        err_text = str(state.get("error") or "")
        compile_lines = [
            ln.strip() for ln in err_text.splitlines()
            if ln.strip().startswith("e: ") or "unresolved reference" in ln.lower() or "compilation error" in ln.lower()
        ][:14]
        if compile_lines:
            out["compile_errors"] = compile_lines
        out["message"] = "Build failed: " + err_text
    elif apk:
        out["message"] = "APK is ready — give the user apk.download_url to open in the phone browser."
    else:
        out["message"] = "No build has been run yet — call build_project(name) first."
    return out


def _tool_deploy_web_project(name: Any) -> Dict[str, Any]:
    return _deploy_web_project(str(name or "").strip())


def _tool_stop_web_project(name: Any) -> Dict[str, Any]:
    return _stop_web_project(str(name or "").strip())


def _tool_list_repos() -> Dict[str, Any]:
    """List every GitHub repository owned by the configured account, annotated with hub project info."""
    if not GITHUB_TOKEN:
        raise ValueError("GitHub token is not configured on the hub")
    repos: List[Dict[str, Any]] = []
    seen = set()
    for page in range(1, 4):
        r = github_request(
            "GET",
            _github_api(f"/user/repos?affiliation=owner&visibility=all&sort=updated&per_page=100&page={page}"),
            timeout=25,
        )
        if r.status_code != 200:
            raise ValueError(f"GitHub repo list failed HTTP {r.status_code}: {github_error_detail(r)}")
        batch = r.json() or []
        if not isinstance(batch, list) or not batch:
            break
        for item in batch:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if not name or name in seen:
                continue
            owner = item.get("owner") if isinstance(item.get("owner"), dict) else {}
            if owner.get("login") and str(owner.get("login")).lower() != GITHUB_OWNER.lower():
                continue
            seen.add(name)
            repos.append({
                "name": name,
                "private": bool(item.get("private")),
                "description": str(item.get("description") or "")[:100],
                "html_url": item.get("html_url") or f"https://github.com/{GITHUB_OWNER}/{name}",
                "pushed_at": str(item.get("pushed_at") or "")[:10],
            })
        if len(batch) < 100:
            break
    with _projects_lock:
        projects = _load_projects()
    for repo in repos:
        name = repo["name"]
        repo["builtin"] = name in _RESERVED_SLUGS
        repo["can_delete"] = name not in _RESERVED_SLUGS
        proj = projects.get(name)
        if proj:
            repo["custom_project"] = True
            repo["project_type"] = proj.get("type") or ""
        else:
            repo["custom_project"] = False
    return {"ok": True, "owner": GITHUB_OWNER, "count": len(repos), "repos": repos}


_DELETE_REPO_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$", re.IGNORECASE)


def _tool_delete_project(name: Any) -> Dict[str, Any]:
    """Permanently delete a custom repo/project: GitHub repo, hub registry, workspace, keystore, web service."""
    if not GITHUB_TOKEN:
        raise ValueError("GitHub token is not configured on the hub")
    raw = str(name or "").strip()
    slug = raw.lower()
    if "/" in slug:
        slug = slug.split("/", 1)[1]
    if not slug or not _DELETE_REPO_NAME_RE.match(slug):
        raise ValueError(f"Invalid repo/project name '{raw}'")
    if slug in _RESERVED_SLUGS or slug in BUILTIN_REPOS:
        raise ValueError(
            f"'{slug}' is a built-in Zero-PC repo and is protected from deletion. "
            "Only custom projects or other non-built-in repos can be deleted."
        )
    with _builds_lock:
        cur = _BUILDS.get(slug)
        if cur and cur.get("running"):
            raise ValueError(f"A build is currently running for '{slug}'. Wait for it to finish, then delete again.")
    with _projects_lock:
        projects = _load_projects()
        entry = dict(projects.get(slug) or {})
    removed: List[str] = []
    warnings: List[str] = []

    # 1) Stop and remove a web project's systemd service first so the port is freed.
    if entry.get("type") == "web":
        service = shlex.quote(str(entry.get("service") or f"zeropc-web-{slug}"))
        res = _vm_run(
            f"sudo -n systemctl disable --now {service} >/dev/null 2>&1; "
            f"sudo -n rm -f /etc/systemd/system/{service}.service; sudo -n systemctl daemon-reload",
            timeout=40,
        )
        if res.get("ok"):
            removed.append(f"web service {entry.get('service') or f'zeropc-web-{slug}'} removed")
        else:
            warnings.append("web service cleanup: " + str(res.get("output") or "")[-200:])

    # 2) Delete the GitHub repository.
    dr = github_request("DELETE", _github_api(f"/repos/{GITHUB_OWNER}/{slug}"), timeout=30)
    if dr.status_code == 204:
        removed.append(f"GitHub repo {GITHUB_OWNER}/{slug} deleted")
    elif dr.status_code == 404:
        removed.append(f"GitHub repo {GITHUB_OWNER}/{slug} was already absent")
    else:
        detail = github_error_detail(dr)
        if dr.status_code == 403:
            detail += " (the GitHub token needs the delete_repo scope to delete repositories)"
        raise ValueError(f"GitHub repo delete failed HTTP {dr.status_code}: {detail}")

    # 3) Remove the hub registry entry.
    with _projects_lock:
        projects = _load_projects()
        if slug in projects:
            projects.pop(slug, None)
            _save_projects(projects)
            removed.append("project registry entry removed")

    # 4) Remove keystore files (outside git) and the VM workspace.
    for f in (KEYSTORE_DIR / f"{slug}.jks", KEYSTORE_DIR / f"{slug}.env"):
        try:
            if f.exists():
                f.unlink()
                removed.append(f"keystore file {f.name} deleted")
        except Exception as exc:
            warnings.append(f"could not remove {f.name}: {exc}")
    workdir = PROJECTS_DIR / slug
    try:
        if workdir.exists():
            shutil.rmtree(workdir)
            removed.append(f"project workspace {workdir.name} deleted")
    except Exception as exc:
        warnings.append(f"could not remove workspace: {exc}")
    with _builds_lock:
        _BUILDS.pop(slug, None)
    invalidate_status_cache()
    return {
        "ok": True,
        "name": slug,
        "deleted": removed,
        "warnings": warnings,
        "repo_url": f"https://github.com/{GITHUB_OWNER}/{slug}",
        "message": f"Deleted '{slug}' ({', '.join(removed) if removed else 'nothing to remove'}).",
    }


def _tool_gcp_list_instances() -> Dict[str, Any]:
    try:
        instances = _gcp_instances()
    except HTTPException as exc:
        return {"ok": False, "error": str(exc.detail)}
    return {"ok": True, "project": GCP_PROJECT_DEFAULT, "zone": GCP_ZONE_DEFAULT, "self_instance": GCP_INSTANCE_DEFAULT, "instances": instances}


def _tool_gcp_instance_action(name: Any, action: Any, zone: Any = "") -> Dict[str, Any]:
    try:
        return _gcp_do_action(name, action, zone or "")
    except (ValueError, RuntimeError) as exc:
        return {"ok": False, "error": str(exc)}


def run_dev_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name == "get_vm_status":
            return _tool_get_vm_status()
        if name == "tailscale_status":
            return _tool_tailscale_status()
        if name == "run_vm_command":
            return _tool_run_vm_command(args.get("command"), args.get("timeout_seconds") or 60, args.get("cwd") or "")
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
        if name == "list_projects":
            return _tool_list_projects()
        if name == "create_project":
            return _tool_create_project(args.get("name"), args.get("title") or "", args.get("type") or "android", args.get("description") or "", args.get("package") or "")
        if name == "build_project":
            return _tool_build_project(args.get("name"))
        if name == "get_project_build":
            return _tool_get_project_build(args.get("name"), args.get("wait_seconds", 120))
        if name == "deploy_web_project":
            return _tool_deploy_web_project(args.get("name"))
        if name == "stop_web_project":
            return _tool_stop_web_project(args.get("name"))
        if name == "list_repos":
            return _tool_list_repos()
        if name == "delete_project":
            return _tool_delete_project(args.get("name"))
        if name == "gcp_list_instances":
            return _tool_gcp_list_instances()
        if name == "gcp_instance_action":
            return _tool_gcp_instance_action(args.get("name"), args.get("action"), args.get("zone") or "")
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
    "description": "Repository name: target-android-app (PoojaMic Android app), zero-pc-app (Zero-PC Controller), web-dashboard (website), or a custom project repo created with create_project (check list_projects).",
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
        "Get the latest GitHub Actions run and latest release (tag, notes and APK download URLs) for one repo (built-in or custom project) or 'all' for the built-in repos.",
        {"repo": {"type": "string", "description": "Repo name, or 'all'."}},
        ["repo"],
    ),
    _fn_tool(
        "tailscale_status",
        "Check Tailscale networking on the VM: peer visibility (is the phone nikhils-s25 reachable?), Tailscale IPs, and connection state. Use this to diagnose hub connection drops from the phone.",
        {},
    ),
    _fn_tool(
        "run_vm_command",
        "Run a non-interactive bash command on the hub VM (4 vCPU / 16 GB Debian 12) as the hub user. sudo -n works. Use it to inspect or manage the VM (disk/RAM/processes/logs/systemd), install packages with apt, run CLI tools (node, npm, java, git, gh, gcloud, docker, python3, jq, rg, sqlite3), or run scripts. Returns exit_code and output (tail). Never read .env/keystores/secrets; never stop/restart zero-pc-hub or reboot the VM. For long package installs set timeout_seconds up to 300.",
        {
            "command": {"type": "string", "description": "Bash command to run on the VM."},
            "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (5-300, default 60)."},
            "cwd": {"type": "string", "description": "Optional working directory inside the home folder (e.g. ~/projects/my-app or 'projects/my-app')."},
        },
        ["command"],
    ),
    _fn_tool(
        "list_projects",
        "List custom projects created from chat (Android apps and fullstack web apps): type, repo, build state, latest APK download link or live web URL, and whether the web service is running.",
        {},
    ),
    _fn_tool(
        "create_project",
        "Create a brand-new project: a public GitHub repo under the user's account scaffolded from a template and registered on the hub (public so release APK download links work on the phone without a GitHub login). type='android' creates a Jetpack Compose Android app (template already compiles; customize MainActivity.kt etc. then build_project); type='web' creates a zero-dependency Node fullstack web app (server.js + public/ + JSON API, deploy with deploy_web_project). Names must be new lowercase slugs like 'timer-app'.",
        {
            "name": {"type": "string", "description": "New repo/project slug: lowercase letters, digits, hyphens (2-40 chars), e.g. 'notes-app'."},
            "title": {"type": "string", "description": "Human-readable app title, e.g. 'Notes App'."},
            "type": {"type": "string", "enum": ["android", "web"], "description": "'android' for an Android app or 'web' for a fullstack web app."},
            "description": {"type": "string", "description": "Short description of what the app does."},
            "package": {"type": "string", "description": "Android only: applicationId/package, e.g. com.zeropc.notesapp (optional, defaults to com.zeropc.<name>)."},
        },
        ["name", "type"],
    ),
    _fn_tool(
        "build_project",
        "Start a signed RELEASE APK build of a custom Android project ON THE VM (Gradle + Android SDK 34 + the project's private release keystore). Runs in the background and uploads app-release.apk to the repo's latest-dev GitHub release. Poll get_project_build(name) for the result and APK download URL.",
        {"name": {"type": "string", "description": "Custom Android project name."}},
        ["name"],
    ),
    _fn_tool(
        "get_project_build",
        "Wait for and check a custom Android project's VM build result. Blocks up to wait_seconds (default 120) for a running build to finish, then returns build.ok/stage/error/compile_errors/log_tail and apk.download_url when ready. Call once after build_project; if the build failed, fix the code and call build_project then get_project_build again.",
        {
            "name": {"type": "string", "description": "Custom Android project name."},
            "wait_seconds": {"type": "integer", "description": "How long to wait for the build to finish, 0-180 seconds (default 120)."},
        },
        ["name"],
    ),
    _fn_tool(
        "deploy_web_project",
        "Deploy/restart a custom fullstack web project live on the VM: pulls the latest main from GitHub, runs npm install/build if defined, writes and restarts systemd service zeropc-web-<name> bound to the Tailscale IP, and returns the live URL (http://" + TAILSCALE_IP + ":<port>/).",
        {"name": {"type": "string", "description": "Custom web project name."}},
        ["name"],
    ),
    _fn_tool(
        "stop_web_project",
        "Stop and disable the systemd service of a custom fullstack web project.",
        {"name": {"type": "string", "description": "Custom web project name."}},
        ["name"],
    ),
    _fn_tool(
        "list_repos",
        "List every GitHub repository under the user's account (name, visibility, description, URL, last push, whether it is a built-in Zero-PC repo, a custom hub project, and whether it can be deleted). Call it once per request; the result already contains every repo.",
        {},
    ),
    _fn_tool(
        "delete_project",
        "PERMANENTLY delete a custom project or other non-built-in GitHub repository: deletes the GitHub repo, its hub project entry, its VM workspace, its release keystore and stops/removes its web systemd service. Built-in Zero-PC repos (zero-pc-app, zero-pc-hub, web-dashboard, target-android-app) are protected. Only call this when the user explicitly asks to delete that specific repo/project.",
        {"name": {"type": "string", "description": "Exact repo/project name to delete, e.g. 'test-app'."}},
        ["name"],
    ),
    _fn_tool(
        "gcp_list_instances",
        "List Compute Engine VM instances in the GCP project (name, zone, status, machine type, internal/external IPs, whether it hosts this hub).",
        {},
    ),
    _fn_tool(
        "gcp_instance_action",
        "Manage a GCP Compute Engine VM: start, stop, reset, suspend or resume an instance. Cannot stop/reset the hub's own VM.",
        {
            "name": {"type": "string", "description": "Instance name, e.g. zero-pc-orchestrator."},
            "action": {"type": "string", "enum": ["start", "stop", "reset", "suspend", "resume"], "description": "Action to perform."},
            "zone": {"type": "string", "description": "Optional zone (defaults to " + GCP_ZONE_DEFAULT + ")."},
        },
        ["name", "action"],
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
    for key in ("repo", "name", "type", "title", "path", "workflow", "action", "zone", "message"):
        val = args.get(key)
        if val:
            bits.append(f"{key}={str(val)[:80]}")
    if args.get("command"):
        bits.append("$ " + str(args.get("command"))[:120])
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
    if tool == "run_vm_command":
        code = result.get("exit_code")
        out = str(result.get("output") or "").strip()
        lines = [line for line in out.splitlines() if line.strip()]
        last = lines[-1] if lines else ""
        return f"exit {code} · {last[:140]}"
    if tool == "list_projects":
        projs = result.get("projects") or []
        return f"{len(projs)} project(s): " + ", ".join(f"{p.get('name')} ({p.get('type')})" for p in projs[:8])
    if tool == "create_project":
        p = result.get("project") or {}
        return f"created {p.get('name')} [{p.get('type')}] · repo {p.get('repo')} · {str(p.get('description') or '')[:60]}"
    if tool == "build_project":
        b = result.get("build") or {}
        return f"{result.get('name')}: {b.get('stage') or 'started'} (running={b.get('running')})"
    if tool == "get_project_build":
        b = result.get("build") or {}
        apk = result.get("apk") or {}
        if b.get("running"):
            return f"{result.get('name')}: {b.get('stage') or 'running'}…"
        if b and b.get("ok") is False:
            return f"{result.get('name')}: failed — {str(b.get('error') or '')[:140]}"
        if apk:
            return f"{result.get('name')}: APK ready · {apk.get('name')} · {apk.get('download_url')}"
        return f"{result.get('name')}: no build yet"
    if tool == "deploy_web_project":
        return f"{result.get('name')}: {result.get('url')} · service={result.get('active')} · HTTP {result.get('http_status')}"
    if tool == "stop_web_project":
        return f"{result.get('name')}: stopped ({result.get('active')})"
    if tool == "list_repos":
        repos = result.get("repos") or []
        names = ", ".join(f"{r.get('name')}{'*' if r.get('builtin') else ''}" for r in repos[:40])
        return f"{result.get('owner')}: {len(repos)} repo(s): {names}"
    if tool == "delete_project":
        return f"deleted {result.get('name')}: {', '.join(result.get('deleted') or []) or 'nothing to remove'}"
    if tool == "gcp_list_instances":
        insts = result.get("instances") or []
        return f"{len(insts)} instance(s): " + ", ".join(f"{i.get('name')}={i.get('status')}" for i in insts[:8])
    if tool == "gcp_instance_action":
        return f"{result.get('action')} {result.get('name')} ({result.get('zone')}) requested"
    return json.dumps(result, ensure_ascii=False)[:180]


def _strip_tool_markup(text: Any) -> str:
    """Remove raw tool-call markup that some models print as text instead of structured tool_calls."""
    out = str(text or "")
    out = re.sub(r"<\|tool_call:start\|>.*?(?:<\|tool_call:end\|>|$)", "", out, flags=re.DOTALL)
    out = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", out, flags=re.DOTALL)
    return out.strip()


_CREATE_INTENT_RE = re.compile(
    r"\b(create|make|build|scaffold|generate|start)\b[^.!?\n]{0,80}\b(app|application|project|website|site)\b",
    re.IGNORECASE,
)
_CREATE_NUDGE = (
    "ACTION REQUIRED: The user asked you to create a new app/project. Do not ask clarifying questions and do not keep exploring. "
    "Call create_project NOW with a valid new lowercase slug (letters, digits, hyphens), a human title, type 'android' or 'web', "
    "and a short description. If a previous create_project failed, read the error, pick a different slug/type, and retry. "
    "After it succeeds, continue with build_project or deploy_web_project if the user asked for that."
)


def _looks_like_create_request(history: List[Dict[str, Any]]) -> bool:
    recent = [str(m.get("content") or "") for m in history if m.get("role") == "user"][-3:]
    blob = " ".join(recent)[-800:]
    if not blob:
        return False
    if re.search(r"\b(update|change|fix|edit|modify|remove|delete|stop|rebuild)\b", blob, re.IGNORECASE):
        return False
    return bool(_CREATE_INTENT_RE.search(blob))


_FOLLOWUP_PREFIX = "FOLLOW-UP INSTRUCTION FROM USER (sent while you were still working — apply it now and continue the task): "
_AUTO_CONTINUE_PREFIX = (
    "AUTO-CONTINUE: You reached this round's agent step/time budget while the task is still in progress. "
    "Do not stop and do not ask the user to say continue. Pick up exactly where you left off and finish the remaining work "
    "(make the code changes, rebuild, fix any errors, verify the APK/site and give the final links). "
    "Do not repeat steps that are already completed.\n\nUSER GOAL:\n"
)


def _compact_agent_messages(messages: List[Dict[str, Any]], budget: Optional[int] = None) -> None:
    """Trim old tool outputs in place so very long agent runs stay inside the model context window."""
    limit = int(budget if budget is not None else DEV_AGENT_CONTEXT_CHAR_BUDGET)
    if limit <= 0 or len(messages) <= 12:
        return

    def total_chars() -> int:
        return sum(len(str(m.get("content") or "")) for m in messages)

    if total_chars() <= limit:
        return
    cutoff = max(1, len(messages) - 10)
    for m in messages[1:cutoff]:
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            if len(content) > 500:
                m["content"] = content[:500] + " … (older tool output trimmed to save context)"
    if total_chars() <= limit:
        return
    for m in messages[1:cutoff]:
        if m.get("role") in ("assistant", "user"):
            content = str(m.get("content") or "")
            if len(content) > 1200:
                m["content"] = content[:1200] + " … (trimmed)"


def run_dev_agent(
    model: str,
    history: List[Dict[str, Any]],
    temperature: float = 0.7,
    max_tokens: int = 2048,
    effort: Optional[str] = None,
    job_hooks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the tool-using dev agent.

    job_hooks (optional, used by async chat jobs):
      - on_step(step_dict): called as soon as each tool step completes (live progress).
      - drain_inbox() -> list[str]: returns extra user instructions sent while the
        agent was working; they are injected as user messages at step boundaries.
    """
    hooks = job_hooks or {}
    on_step = hooks.get("on_step")
    drain_inbox = hooks.get("drain_inbox")
    messages: List[Dict[str, Any]] = [{"role": "system", "content": dev_system_prompt()}]
    recent = list(history[-12:])
    while recent and recent[0].get("role") != "user":
        recent.pop(0)
    if not recent:
        recent = list(history[-2:])
    for m in recent:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
    if len(messages) == 1:
        raise HTTPException(status_code=400, detail="No messages provided")

    creation_request = _looks_like_create_request(history)
    creation_nudged = False

    steps: List[Dict[str, Any]] = []
    reasoning_parts: List[str] = []
    final_content = ""
    finish_reason: Optional[str] = None
    used_model = model
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tools_available = True
    tool_call_count = 0
    needs_continue = False
    stop_reason = "final"
    run_started = time.time()

    def add_usage(u: Any) -> None:
        if not isinstance(u, dict):
            return
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            try:
                usage_total[k] += int(u.get(k) or 0)
            except Exception:
                pass

    for step in range(DEV_AGENT_MAX_STEPS):
        if time.time() - run_started > DEV_AGENT_ROUND_TIME_BUDGET:
            stop_reason = "time_budget"
            needs_continue = True
            break
        if drain_inbox:
            try:
                extra_instructions = drain_inbox() or []
            except Exception:
                extra_instructions = []
            for text in extra_instructions:
                if str(text or "").strip():
                    messages.append({"role": "user", "content": _FOLLOWUP_PREFIX + str(text).strip()})
        create_ok = any(s.get("tool") == "create_project" and s.get("ok") for s in steps)
        last_build_failed = any(
            s.get("tool") == "get_project_build" and not s.get("ok")
            for s in steps[-3:]
        )
        if creation_request and tools_available and not creation_nudged and step > 0 and not create_ok:
            messages.append({"role": "system", "content": _CREATE_NUDGE})
            creation_nudged = True
        if last_build_failed and tools_available and not any(
            s.get("tool") in ("read_file", "write_files", "build_project") for s in steps[-3:]
        ):
            messages.append({
                "role": "system",
                "content": (
                    "BUILD FIX REQUIRED: The last Android build failed (ok=false). Do not give up. "
                    "Read the error from get_project_build, read the failing source file with read_file, "
                    "fix it with write_files (full file content), then build_project again and verify with get_project_build."
                ),
            })
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools_available:
            payload["tools"] = DEV_TOOLS
            payload["tool_choice"] = "auto"
        _compact_agent_messages(messages)
        try:
            data = dispatch_chat(apply_effort(payload, effort), model, timeout=240)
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
        content = _strip_tool_markup(_content_text(msg.get("content")))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if reasoning:
            reasoning_parts.append(str(reasoning))
        tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
        finish_reason = choice.get("finish_reason")
        if not tool_calls or not tools_available:
            if (not tool_calls and tools_available and creation_request and not creation_nudged
                    and not create_ok):
                messages.append({"role": "assistant", "content": content or "(thinking)"})
                messages.append({"role": "system", "content": _CREATE_NUDGE})
                creation_nudged = True
                continue
            # The model was about to finish, but the user may have sent a follow-up
            # instruction while it was generating. If so, keep going.
            if drain_inbox:
                try:
                    late_instructions = [str(t).strip() for t in (drain_inbox() or []) if str(t or "").strip()]
                except Exception:
                    late_instructions = []
                if late_instructions:
                    messages.append({"role": "assistant", "content": content or "(working)"})
                    for text in late_instructions:
                        messages.append({"role": "user", "content": _FOLLOWUP_PREFIX + text})
                    continue
            final_content = content or ""
            break
        messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
        for tc in tool_calls:
            if tool_call_count >= DEV_AGENT_MAX_TOOL_CALLS:
                # Every tool_call needs a matching tool message or the next model call is rejected.
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps({"ok": False, "error": f"Tool call budget ({DEV_AGENT_MAX_TOOL_CALLS}) reached for this round. Wrap up this round; the agent continues automatically if work is still pending."}),
                })
                continue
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
            log.info(
                "agent tool %s ok=%s | %s | %s",
                name, ok,
                _redact_secrets(_summarize_tool_args(parsed))[:200],
                _redact_secrets(_summarize_tool_result(name, result))[:260],
            )
            step_record = {
                "tool": name,
                "ok": ok,
                "summary": _summarize_tool_result(name, result),
                "args": _summarize_tool_args(parsed),
            }
            steps.append(step_record)
            if on_step:
                try:
                    on_step(step_record)
                except Exception:
                    pass
            result_text = json.dumps(result, ensure_ascii=False, default=str)
            if len(result_text) > DEV_AGENT_TOOL_RESULT_LIMIT:
                result_text = result_text[:DEV_AGENT_TOOL_RESULT_LIMIT] + "… (truncated)"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_text})

        # Automatic continuation budgets: hand over to the job worker for a fresh
        # round instead of stopping and asking the user to type "continue".
        if tool_call_count >= DEV_AGENT_MAX_TOOL_CALLS:
            stop_reason = "tool_budget"
            needs_continue = True
            break
        if time.time() - run_started > DEV_AGENT_ROUND_TIME_BUDGET:
            stop_reason = "time_budget"
            needs_continue = True
            break
        if step >= DEV_AGENT_MAX_STEPS - 1:
            stop_reason = "step_budget"
            needs_continue = True
            break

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
            if any(s.get("tool") == "get_project_build" for s in steps):
                lines.append("")
                lines.append("If the Android build is still running, the Build tab tracks it automatically and shows Download APK when it finishes.")
            final_content = "\n".join(lines)
        elif needs_continue:
            final_content = "Continuing automatically to finish the remaining work…"
        elif not finish_reason:
            finish_reason = "empty"
    if needs_continue and final_content.strip() and "Continuing automatically" not in final_content:
        final_content += "\n\n(Continuing automatically to finish the remaining work…)"
    return {
        "ok": True,
        "agent": True,
        "model": used_model,
        "content": final_content,
        "reasoning": "\n\n".join(p for p in reasoning_parts if p)[:12000],
        "finish_reason": finish_reason,
        "usage": usage_total if usage_total.get("total_tokens") else None,
        "steps": steps,
        "needs_continue": needs_continue,
        "stop_reason": stop_reason,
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


WEBSITE_GENERATION_TIME_BUDGET = 360  # seconds across all attempts for one request
WEBSITE_STREAM_IDLE_TIMEOUT = 75      # seconds of silence before a stream is considered stalled
WEBSITE_CALL_TIME_BUDGET = 220        # seconds for a single model call
WEBSITE_PATCH_MIN_CHARS = 12000       # edits to larger pages use tiny JSON patches instead of full rewrites
WEBSITE_PATCH_TIME_BUDGET = 40        # seconds for a patch attempt before falling back to a full rewrite

WEBSITE_PATCH_SYSTEM_PROMPT = (
    "You are an expert front-end engineer updating an existing single-file website.\n"
    "Return ONLY a JSON array of edits that transform the current HTML to satisfy the user's request.\n"
    "Each edit is an object: {\"find\": \"exact text from the current HTML\", \"replace\": \"new text\"}.\n"
    "Rules:\n"
    "- \"find\" MUST be an exact substring copied verbatim from the current HTML, including whitespace, case and punctuation, and it must occur exactly once. Prefer a short unique element or line rather than a large block.\n"
    "- \"replace\" is the exact text that replaces \"find\". Use an empty string to delete.\n"
    "- Make the smallest set of edits needed. Never rewrite the whole document or unaffected sections.\n"
    "- To insert a new block, replace a unique nearby closing tag or element with that same tag/element plus the new block.\n"
    "- Output valid JSON only (escape newlines as \\n and quotes as \\\"). No markdown fences, no explanations."
)


def _extract_json_value(text: str) -> Any:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    for opener in ("[", "{"):
        idx = t.find(opener)
        if idx != -1:
            try:
                value, _ = json.JSONDecoder().raw_decode(t[idx:])
                return value
            except Exception:
                pass
    return None


def parse_website_patch(raw: str) -> Optional[List[Dict[str, str]]]:
    """Parse a model's JSON edit list into validated {find, replace} pairs."""
    value = _extract_json_value(raw)
    if isinstance(value, dict):
        value = value.get("edits")
    if not isinstance(value, list) or not value or len(value) > 30:
        return None
    edits: List[Dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        find = item.get("find")
        replace = item.get("replace")
        if not isinstance(find, str) or not isinstance(replace, str):
            return None
        if not find or len(find) > 20000 or len(replace) > 40000:
            return None
        edits.append({"find": find, "replace": replace})
    return edits


def apply_website_patch(html: str, edits: List[Dict[str, str]]) -> Optional[str]:
    """Apply exact unique edits to the HTML. Returns None if any edit is ambiguous."""
    updated = html
    for edit in edits:
        find = edit["find"]
        replace = edit["replace"]
        if updated.count(find) != 1:
            return None
        updated = updated.replace(find, replace, 1)
    if updated == html:
        return None
    if html_issues(updated):
        return None
    return updated


def try_patch_website(
    model: str,
    current_html: str,
    prompt: str,
    budget: int,
    effort: Optional[str],
    total_timeout: float,
) -> Optional[Dict[str, Any]]:
    """Fast path for updating a large existing page: ask the model for small exact
    find/replace edits instead of regenerating the whole document. Returns the
    generated response dict on success, or None to fall back to a full rewrite."""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": WEBSITE_PATCH_SYSTEM_PROMPT},
        {"role": "user", "content": "CURRENT HTML:\n\n" + current_html[:60000]},
        {"role": "user", "content": "REQUIRED CHANGE:\n" + prompt},
    ]
    payload = apply_effort({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": budget,
        "stream": False,
    }, effort)
    started = time.time()
    try:
        data = dispatch_chat_stream(
            payload,
            model,
            idle_timeout=min(30.0, total_timeout),
            total_timeout=total_timeout,
        )
    except HTTPException as exc:
        if exc.status_code in (400, 401, 403, 404):
            raise
        log.warning("website patch request failed (%s): %s", exc.status_code, str(exc.detail)[:180])
        return None
    ex = extract_assistant(data)
    raw = ex.get("content") or ""
    if (ex.get("finish_reason") or "") == "length":
        log.warning("website patch output was truncated; falling back to full rewrite")
        return None
    edits = parse_website_patch(raw)
    if not edits:
        log.warning("website patch was not valid JSON edits; falling back to full rewrite (raw=%s)", raw[:160].replace("\n", " "))
        return None
    updated = apply_website_patch(current_html, edits)
    if updated is None:
        log.warning("website patch could not be applied cleanly; falling back to full rewrite")
        return None
    log.info(
        "website patch ok model=%s edits=%d chars=%d->%d in %.1fs",
        data.get("model") or model, len(edits), len(current_html), len(updated), time.time() - started,
    )
    out = dict(data)
    out["_patched_html"] = updated
    out["_patch_count"] = len(edits)
    return out


def website_effective_effort(model: str, requested: Optional[str]) -> Optional[str]:
    """Reasoning hurts website code generation: it burns output tokens and delays
    the first byte. NVIDIA and OpenRouter reasoning models accept an explicit
    "none" to skip it; other providers do not receive the field."""
    m = (model or "").strip()
    supports_effort = m.startswith("openrouter/") or not any(
        m.startswith(prefix) for prefix in ("pollinations/", "gemini/", "groq/", "kilo/", "freeai/")
    )
    if supports_effort:
        return "none"
    if requested and requested != "none":
        return requested
    return None


@app.post("/api/website/generate")
def website_generate(req: WebsiteGenerateRequest):
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Describe the website or the change you want first.")
    catalog = fetch_catalog()
    model = req.model or catalog["default"] or DEFAULT_MODEL
    budget = max(2048, min(int(req.max_tokens or 8192), 16384))
    current_html = (req.current_html or "").strip()
    effort = website_effective_effort(model, req.effort)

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
    started = time.time()
    log.info(
        "website generate start model=%s budget=%d current_html=%d history=%d effort=%s",
        model, budget, len(current_html), len(req.history or []), effort or "default",
    )
    # Large existing pages: try tiny find/replace edits first. Rewriting a 50k+
    # document takes minutes and multiple continuation rounds; a patch usually
    # finishes in a few seconds and is applied server-side to the exact HTML.
    patch_data: Optional[Dict[str, Any]] = None
    if current_html and len(current_html) >= WEBSITE_PATCH_MIN_CHARS:
        patch_data = try_patch_website(
            model, current_html, prompt, budget, effort,
            total_timeout=min(float(WEBSITE_PATCH_TIME_BUDGET), float(WEBSITE_GENERATION_TIME_BUDGET)),
        )
        if patch_data is not None:
            patched_html = str(patch_data["_patched_html"])
            patch_model = patch_data.get("model") or model
            patch_reasoning = extract_assistant(patch_data).get("reasoning") or ""
            log.info(
                "website generate done model=%s mode=patch edits=%d chars=%d in %.1fs",
                patch_model, int(patch_data.get("_patch_count") or 0), len(patched_html), time.time() - started,
            )
            return {
                "ok": True,
                "html": patched_html,
                "model": patch_model,
                "finish_reason": "stop",
                "complete": True,
                "continuations": 0,
                "chars": len(patched_html),
                "issues": [],
                "mode": "patch",
                "edits": int(patch_data.get("_patch_count") or 0),
                "reasoning": (patch_reasoning or "")[:4000],
            }
    while attempt < 3:
        elapsed = time.time() - started
        remaining = WEBSITE_GENERATION_TIME_BUDGET - elapsed
        if remaining <= 15:
            log.warning("website generate time budget reached after %.1fs (html=%d chars)", elapsed, len(html))
            break
        attempt += 1
        call_budget = max(20.0, min(float(WEBSITE_CALL_TIME_BUDGET), remaining))
        payload = apply_effort({
            "model": model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": budget,
            "stream": False,
        }, effort)
        try:
            data = dispatch_chat_stream(
                payload,
                model,
                idle_timeout=min(float(WEBSITE_STREAM_IDLE_TIMEOUT), call_budget),
                total_timeout=call_budget,
            )
        except HTTPException as exc:
            # A stalled stream before any text arrived is usually transient; retry
            # once while there is still enough of the request budget left.
            left = WEBSITE_GENERATION_TIME_BUDGET - (time.time() - started)
            if exc.status_code == 504 and not html.strip() and attempt < 2 and left > 90:
                log.warning("website generate attempt %d timed out before text; retrying (%s)", attempt, str(exc.detail)[:140])
                continue
            log.warning("website generate failed model=%s after %.1fs: %s", model, time.time() - started, str(exc.detail)[:200])
            raise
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
        if attempt >= 3 or (WEBSITE_GENERATION_TIME_BUDGET - (time.time() - started)) <= 20:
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
                detail += " (reasoning used part of the budget - try a non-reasoning model)"
            detail += ". Try again or pick a fast free model like kilo/upstage/solar-mini-4-5-free or freeai/mistral."
        elif not html.strip() and reasoning_parts:
            detail += " It only produced reasoning and no final HTML - pick a non-reasoning model."
        log.warning("website generate incomplete model=%s in %.1fs: %s", model, time.time() - started, detail[:220])
        raise HTTPException(status_code=502, detail=detail)
    log.info(
        "website generate done model=%s attempts=%d continuations=%d chars=%d in %.1fs",
        used_model, attempt, continuations, len(html), time.time() - started,
    )
    return {
        "ok": True,
        "html": html,
        "model": used_model,
        "finish_reason": finish_reason,
        "complete": True,
        "continuations": continuations,
        "chars": len(html),
        "issues": [],
        "mode": "rewrite",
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
