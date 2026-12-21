import os
import re
import time
import base64
import logging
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
NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_OWNER = os.getenv("GITHUB_OWNER", "KohirLyakajiNikhil")
GITHUB_REPO_APP = os.getenv("GITHUB_REPO_APP", "target-android-app")
GITHUB_REPO_WEB = os.getenv("GITHUB_REPO_WEB", "web-dashboard")
GITHUB_REPO_CONTROLLER = os.getenv("GITHUB_REPO_CONTROLLER", "zero-pc-app")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "qwen/qwen4-35b-a3b")
WEB_DIR = Path(os.getenv("WEB_DIR", str(Path.home() / "web-dashboard")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("zero-pc-hub")

app = FastAPI(title="Zero-PC Hub", version="2.0")

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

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


def nvidia_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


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
    return requests.request(method, url, headers=github_headers(), timeout=timeout, **kwargs)


def github_error_detail(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            return str(data.get("message") or data)
    except Exception:
        pass
    return resp.text[:500]


def nvidia_error_detail(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            return str(data.get("detail") or data.get("message") or data)
    except Exception:
        pass
    return resp.text[:800]


def extract_assistant(data: Dict[str, Any]) -> Dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        return {"content": "", "reasoning": "", "finish_reason": None}
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
    }


def call_nvidia_chat(payload: Dict[str, Any], timeout: int = 180) -> Dict[str, Any]:
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=400, detail="NVIDIA API key is not configured on the server. Open Settings and add it.")
    try:
        resp = requests.post(f"{NVIDIA_BASE}/chat/completions", headers=nvidia_headers(), json=payload, timeout=timeout)
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="NVIDIA API timed out. Try again or pick a smaller model.")
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"NVIDIA API request failed: {exc}")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code if resp.status_code >= 400 else 502, detail=nvidia_error_detail(resp))
    try:
        return resp.json()
    except Exception:
        raise HTTPException(status_code=502, detail="Invalid JSON from NVIDIA API")


def trigger_workflow(repo: str, workflow: str) -> Dict[str, Any]:
    if not GITHUB_TOKEN:
        raise HTTPException(status_code=400, detail="GitHub token is not configured on the server. Open Settings and add a PAT with Actions + Contents read/write.")
    url = f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/actions/workflows/{workflow}/dispatches"
    resp = github_request("POST", url, json={"ref": "main"})
    if resp.status_code == 204:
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
# Models cache
# ----------------------------------------------------------------------------

NON_CHAT_HINTS = (
    "embed", "rerank", "clip", "detector", "pii", "decider", "decision",
    "guard", "safety", "nemoretriever", "calibrat", "translate",
    "topic-control", "nvclip",
)

_FALLBACK_CHAT = [
    "qwen/qwen4-35b-a3b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "moonshotai/kimi-k3.1-pro",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "google/gemma-3-12b-it",
    "google/gemma-3-4b-it",
    "bigcode/starcoder2-15b",
    "stepfun-ai/step-5-preview",
]

_models_cache: Dict[str, Any] = {"ts": 0.0, "all": [], "chat": []}


def is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(hint in low for hint in NON_CHAT_HINTS)


def fetch_models(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    if not force and _models_cache["all"] and (now - _models_cache["ts"]) < 300:
        return _models_cache
    if NVIDIA_API_KEY:
        try:
            resp = requests.get(f"{NVIDIA_BASE}/models", headers=nvidia_headers(), timeout=25)
            if resp.status_code == 200:
                data = resp.json()
                all_ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
                chat_ids = [m for m in all_ids if is_chat_model(m)]
                _models_cache.update({"ts": now, "all": all_ids, "chat": chat_ids})
                return _models_cache
            log.warning("NVIDIA models list failed: %s %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            log.warning("NVIDIA models list error: %s", exc)
    if not _models_cache["all"]:
        _models_cache.update({"ts": now, "all": list(_FALLBACK_CHAT), "chat": list(_FALLBACK_CHAT)})
    return _models_cache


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


# ----------------------------------------------------------------------------
# Health / config
# ----------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "service": "zero-pc-orchestrator", "ip": TAILSCALE_IP, "version": "2.0"}


@app.get("/api/config")
async def get_config():
    return {
        "github_owner": GITHUB_OWNER,
        "repo_app": GITHUB_REPO_APP,
        "repo_web": GITHUB_REPO_WEB,
        "repo_controller": GITHUB_REPO_CONTROLLER,
        "has_nvidia_key": bool(NVIDIA_API_KEY),
        "has_github_token": bool(GITHUB_TOKEN),
        "default_model": DEFAULT_MODEL,
        "tailscale_ip": TAILSCALE_IP,
        "web_dir": str(WEB_DIR),
        "web_dir_exists": WEB_DIR.exists(),
    }


@app.post("/api/config")
async def set_config(update: ConfigUpdate):
    global GITHUB_TOKEN, NVIDIA_API_KEY, DEFAULT_MODEL
    changed: Dict[str, str] = {}
    result: Dict[str, Any] = {"ok": True}
    if update.github_token is not None and update.github_token.strip():
        token = update.github_token.strip()
        GITHUB_TOKEN = token
        changed["GITHUB_TOKEN"] = token
        # Validate token
        try:
            r = requests.get("https://api.github.com/user", headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, timeout=15)
            if r.status_code == 200:
                result["github_login"] = r.json().get("login")
            else:
                result["github_warning"] = f"Token saved but GitHub returned HTTP {r.status_code}: {github_error_detail(r)}"
        except Exception as exc:
            result["github_warning"] = f"Token saved but validation failed: {exc}"
    if update.nvidia_api_key is not None and update.nvidia_api_key.strip():
        key = update.nvidia_api_key.strip()
        NVIDIA_API_KEY = key
        changed["NVIDIA_API_KEY"] = key
        _models_cache.update({"ts": 0.0, "all": [], "chat": []})
    if update.default_model is not None and update.default_model.strip():
        DEFAULT_MODEL = update.default_model.strip()
        changed["DEFAULT_MODEL"] = DEFAULT_MODEL
    if changed:
        update_env_file(changed)
    result.update({"has_github_token": bool(GITHUB_TOKEN), "has_nvidia_key": bool(NVIDIA_API_KEY), "default_model": DEFAULT_MODEL})
    return result


# ----------------------------------------------------------------------------
# Models & chat
# ----------------------------------------------------------------------------

@app.get("/api/models")
async def api_models(force: bool = False):
    data = fetch_models(force=force)
    return {
        "chat": data["chat"],
        "all": data["all"],
        "default": DEFAULT_MODEL if DEFAULT_MODEL in data["chat"] or not data["chat"] else data["chat"][0],
        "count": len(data["all"]),
        "cached_at": data["ts"],
        "has_nvidia_key": bool(NVIDIA_API_KEY),
    }


@app.get("/models")
async def legacy_models():
    return await api_models()


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    model = req.model or DEFAULT_MODEL
    payload = {
        "model": model,
        "messages": [m.model_dump() for m in req.messages],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": False,
    }
    data = call_nvidia_chat(payload)
    extracted = extract_assistant(data)
    return {
        "ok": True,
        "model": data.get("model", model),
        "content": extracted["content"],
        "reasoning": extracted["reasoning"],
        "finish_reason": extracted["finish_reason"],
        "usage": data.get("usage"),
    }


@app.post("/ai/chat")
async def legacy_ai_chat(req: ChatRequest):
    return await api_chat(req)


@app.get("/ai/chat")
async def legacy_ai_chat_get(model: str = "qwen/qwen4-35b-a3b", message: str = "Hello", temperature: float = 0.7, max_tokens: int = 2048):
    data = call_nvidia_chat({
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    })
    extracted = extract_assistant(data)
    return {"ok": True, "model": data.get("model", model), **extracted, "usage": data.get("usage")}


# ----------------------------------------------------------------------------
# GitHub orchestration
# ----------------------------------------------------------------------------

@app.post("/api/github/build-apk")
async def build_apk():
    return trigger_workflow(GITHUB_REPO_APP, "build.yml")


@app.post("/api/github/deploy-web")
async def deploy_web():
    return trigger_workflow(GITHUB_REPO_WEB, "deploy.yml")


@app.post("/api/github/build-controller")
async def build_controller():
    return trigger_workflow(GITHUB_REPO_CONTROLLER, "build.yml")


def latest_run(repo: str) -> Optional[Dict[str, Any]]:
    try:
        r = github_request("GET", f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/actions/runs?per_page=1")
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
        r = github_request("GET", f"https://api.github.com/repos/{GITHUB_OWNER}/{repo}/releases/tags/latest-dev")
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


@app.get("/api/github/status")
async def github_status():
    return {
        "app": latest_run(GITHUB_REPO_APP),
        "web": latest_run(GITHUB_REPO_WEB),
        "controller": latest_run(GITHUB_REPO_CONTROLLER),
        "release": latest_release(GITHUB_REPO_APP),
        "controller_release": latest_release(GITHUB_REPO_CONTROLLER),
        "owner": GITHUB_OWNER,
        "repo_app": GITHUB_REPO_APP,
        "repo_web": GITHUB_REPO_WEB,
        "repo_controller": GITHUB_REPO_CONTROLLER,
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
    return t


@app.post("/api/website/generate")
async def website_generate(req: WebsiteGenerateRequest):
    model = req.model or DEFAULT_MODEL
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
    data = call_nvidia_chat({
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": req.max_tokens,
        "stream": False,
    })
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
async def website_deploy(req: WebsiteDeployRequest):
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
async def website_current():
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
async def index():
    ui = STATIC_DIR / "index.html"
    if ui.exists():
        return FileResponse(ui)
    return JSONResponse({"message": "Zero-PC Hub is running", "endpoints": ["/health", "/api/models", "/api/chat", "/api/config"]})


if __name__ == "__main__":
    uvicorn.run(app, host=TAILSCALE_IP, port=8000)
