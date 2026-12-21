import os
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Zero-PC Orchestrator")

TAILSCALE_IP = os.getenv("TAILSCALE_IP", "0.0.0.0")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


class ChatRequest(BaseModel):
    model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    message: str
    temperature: float = 0.7
    max_tokens: int = 1024


@app.get("/health")
async def health():
    return {"status": "ok", "service": "zero-pc-orchestrator", "ip": TAILSCALE_IP}


@app.get("/")
async def root():
    return {
        "message": "Zero-PC Orchestrator is running",
        "ip": TAILSCALE_IP,
        "endpoints": {
            "health": "/health",
            "chat": "/ai/chat (POST)",
            "chat_get": "/ai/chat?model=...&message=... (GET, phone-friendly)",
            "models": "/models (GET)"
        }
    }


@app.get("/models")
async def list_models():
    """Suggested NVIDIA Build API models you can use."""
    return {
        "default": "nvidia/nemotron-3-ultra-550b-a55b",
        "examples": [
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "nvidia/llama-3.1-nemotron-8b-instruct",
            "meta/llama-3.1-405b-instruct",
            "meta/llama-3.1-70b-instruct",
            "meta/llama-3.1-8b-instruct",
            "mistralai/mixtral-8x22b-instruct",
            "mistralai/mistral-7b-instruct-v0.3",
            "google/gemma-2-27b-it",
            "google/gemma-2-9b-it"
        ],
        "note": "You can pass any model name in the `model` field. The key must have access to that model."
    }


@app.post("/ai/chat")
async def ai_chat(request: ChatRequest):
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=500, detail="NVIDIA_API_KEY not configured on server")

    try:
        resp = requests.post(
            NVIDIA_BASE_URL,
            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Accept": "application/json",
                "Content-Type": "application/json"
            },
            json={
                "model": request.model,
                "messages": [{"role": "user", "content": request.message}],
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "stream": False
            },
            timeout=60
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/ai/chat")
async def ai_chat_get(model: str = "nvidia/nemotron-3-ultra-550b-a55b",
                      message: str = "Hello",
                      temperature: float = 0.7,
                      max_tokens: int = 1024):
    """GET endpoint — easy to call from phone/Termux via curl or browser."""
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=500, detail="NVIDIA_API_KEY not configured on server")

    try:
        resp = requests.post(
            NVIDIA_BASE_URL,
            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Accept": "application/json",
                "Content-Type": "application/json"
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": message}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False
            },
            timeout=60
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host=TAILSCALE_IP, port=8000)