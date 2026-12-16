from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import REPO_ROOT, get_settings
from app.observability import logging as obs_logging
from app.observability import tracing

obs_logging.configure()
tracing.setup()

app = FastAPI(title="CS Agent Demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/healthz")
@app.get("/api/health")  # what the frontend polls: Cloud Run's front end reserves /healthz
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# The built rep workstation (`npm run build`), served from the same origin as the API so the
# deployed service is one URL. Mounted last: /api and /healthz win. The app routes by hash
# (#/trace/...), so index.html at / is the only entry point.
_static = Path(get_settings().static_dir or REPO_ROOT / "frontend" / "dist")
if (_static / "index.html").is_file():
    app.mount("/", StaticFiles(directory=_static, html=True), name="frontend")
