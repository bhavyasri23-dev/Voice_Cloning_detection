"""Module 5: FastAPI backend around the trained voice-clone Detector."""
import logging
import os
import tempfile
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

warnings.filterwarnings("ignore")

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src import config
from src.model_hub import Detector

MAX_BYTES = 20 * 1024 * 1024          # 20 MB upload limit
WEB_DIR = Path(__file__).resolve().parent / "web"

logger = logging.getLogger("voice_clone_api")
state: dict = {}
lock = threading.Lock()               # one inference at a time (threshold is set per request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = Detector()    # models are loaded once at startup
    logger.info("Detector loaded")
    yield
    state.clear()


app = FastAPI(title="Voice Clone Detection API", version="1.0", lifespan=lifespan)

# Open for local development. Restrict allow_origins to your frontend's address in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok" if "detector" in state else "loading",
        "sample_rate": config.SAMPLE_RATE,
        "analysis_window_sec": config.DURATION_SEC,
        "max_upload_mb": MAX_BYTES // (1024 * 1024),
        "accepted_extensions": sorted(config.AUDIO_EXTENSIONS),
    }


@app.get("/", include_in_schema=False)
def index():
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "web/index.html not found")
    return FileResponse(page)


@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.0, le=1.0, description="Decision threshold on P(fake)"),
):
    name = file.filename or "upload"
    suffix = Path(name).suffix.lower()
    if suffix not in config.AUDIO_EXTENSIONS:
        raise HTTPException(
            400, f"Unsupported file type '{suffix}'. Use one of {sorted(config.AUDIO_EXTENSIONS)}"
        )

    chunks, size = [], 0
    while True:
        chunk = file.file.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > MAX_BYTES:
            raise HTTPException(413, f"File too large (limit {MAX_BYTES // (1024 * 1024)} MB)")
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(400, "Uploaded file is empty")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for c in chunks:
                tmp.write(c)
            tmp_path = tmp.name
        with lock:
            detector = state["detector"]
            detector.threshold = float(threshold)
            result = detector.predict(tmp_path)
    except ValueError as exc:         # unreadable / silent / too short audio
        raise HTTPException(422, str(exc))
    except Exception:
        logger.exception("Unexpected error during prediction")
        raise HTTPException(500, "Internal error while analysing the audio")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    result["file"] = name             # do not expose the temp path
    return result