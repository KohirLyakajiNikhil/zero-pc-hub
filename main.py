from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn
import os

app = FastAPI(title="Zero-PC Orchestrator")

# Get VM's Tailscale IP from environment
TAILSCALE_IP = os.getenv("TAILSCALE_IP", "0.0.0.0")

@app.get("/health")
async def health():
    return {"status": "ok", "service": "zero-pc-orchestrator"}

@app.get("/")
async def root():
    return {"message": "Zero-PC Orchestrator is running", "ip": TAILSCALE_IP}

@app.post("/trigger-build")
async def trigger_build():
    # This endpoint can be called by the Android controller or web dashboard
    # to trigger a GitHub Actions rebuild
    return {"status": "build_triggered", "note": "Configure GitHub PAT to actually trigger"}

if __name__ == "__main__":
    uvicorn.run(app, host=TAILSCALE_IP, port=8000)