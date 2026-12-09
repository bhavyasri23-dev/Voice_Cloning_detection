"""Module 5: FastAPI backend around the trained voice-clone Detector."""
import logging
import os
import tempfile
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

warnings.filterwarnings("ignore")

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src import config
from src.model_hub import Detector
from app.services.biometric_store import BiometricStore
from app.services.combined_analysis_service import CombinedAnalysisService
from app.services.history_service import HistoryService
from app.services.registration_service import SpeakerRegistrationService
from app.services.security_service import SecurityAnalysisService
from app.services.speaker_embedding_service import SpeakerEmbeddingService
from app.services.speaker_verification_service import SpeakerVerificationService

MAX_BYTES = 20 * 1024 * 1024          # 20 MB upload limit
WEB_DIR = Path(__file__).resolve().parent / "web"

logger = logging.getLogger("voice_clone_api")
state: dict = {}
lock = threading.Lock()               # one inference at a time (threshold is set per request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = Detector()    # models are loaded once at startup
    store = BiometricStore()
    embeddings = SpeakerEmbeddingService()
    state["store"] = store
    state["registration"] = SpeakerRegistrationService(store, embeddings)
    state["verification"] = SpeakerVerificationService(store, embeddings)
    state["history"] = HistoryService(store)
    state["combined"] = CombinedAnalysisService()
    state["security"] = SecurityAnalysisService()
    logger.info("Detector loaded")
    yield
    state.clear()


app = FastAPI(title="Voice Clone Detection API", version="1.0", lifespan=lifespan)

# Open for local development. Restrict allow_origins to your frontend's address in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    store = state.get("store")
    return {
        "status": "ok" if "detector" in state else "loading",
        "sample_rate": config.SAMPLE_RATE,
        "analysis_window_sec": config.DURATION_SEC,
        "max_upload_mb": MAX_BYTES // (1024 * 1024),
        "accepted_extensions": sorted(config.AUDIO_EXTENSIONS),
        "biometric_encryption_ready": bool(store and store.encryption_ready()),
        "biometric_encryption_issue": store.encryption_issue() if store else "Biometric store is loading.",
    }


@app.get("/", include_in_schema=False)
def index():
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "web/index.html not found")
    return FileResponse(page)


@app.post("/predict")
@app.post("/api/detect")
def predict(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.0, le=1.0, description="Decision threshold on P(fake)"),
):
    started = time.perf_counter()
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
    result["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
    result["model_version"] = "RF + calibrated SVM + CNN ensemble"
    state["history"].add_prediction(name, result, result["processing_time_ms"] / 1000)
    return result


def _require_state(name: str):
    service = state.get(name)
    if service is None:
        raise HTTPException(503, "The VoxGuard API is still starting.")
    return service


@app.get("/api/health")
def api_health():
    return health()


@app.get("/api/profiles")
def list_profiles():
    registration = _require_state("registration")
    store = registration.store
    return {
        "profiles": registration.list_profiles(),
        "registration_enabled": store.encryption_ready(),
        "registration_issue": store.encryption_issue(),
    }


@app.post("/api/profiles")
def create_profile(
    display_name: str = Form(...),
    consent: bool = Form(False),
    files: list[UploadFile] = File(...),
):
    if not consent:
        raise HTTPException(400, "Speaker consent is required before registration.")
    registration = _require_state("registration")
    if not registration.store.encryption_ready():
        raise HTTPException(503, registration.store.encryption_issue() or "Encrypted registration is unavailable.")
    samples = [(file.filename or "sample.wav", file.file.read(MAX_BYTES + 1)) for file in files]
    try:
        return registration.register(display_name, samples)
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/profiles/{profile_id}")
def delete_profile(profile_id: str):
    registration = _require_state("registration")
    if not registration.delete_profile(profile_id):
        raise HTTPException(404, "Speaker profile not found.")
    return {"deleted": True, "profile_id": profile_id}


@app.post("/api/verification")
def verify_voice(profile_id: str = Form(...), file: UploadFile = File(...)):
    payload = file.file.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise HTTPException(413, "File too large (limit 20 MB).")
    filename = file.filename or "incoming.wav"
    try:
        identity = _require_state("verification").verify(profile_id, payload, filename)
        detector = _require_state("detector")
        started = time.perf_counter()
        temp_path = _write_temp_audio(payload, filename)
        try:
            with lock:
                spoof = detector.predict(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)
        elapsed = time.perf_counter() - started
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    combined = _require_state("combined").analyze(identity, spoof)
    security = _require_state("security").assess_combined(combined)
    entry = _require_state("history").add_prediction(
        filename, spoof, elapsed, identity_result=identity,
        combined_result=combined, profile_id=profile_id,
    )
    return {"identity": identity, "spoof": spoof, "combined": combined, "security": security, "history": entry}


@app.get("/api/history")
def list_history(limit: int = Query(100, ge=1, le=5000)):
    records = _require_state("history").records()
    return {"records": records[-limit:]}


def _write_temp_audio(payload: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in config.AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio extension '{suffix}'.")
    temporary = tempfile.NamedTemporaryFile(prefix="voxguard_verify_", suffix=suffix, delete=False)
    try:
        temporary.write(payload)
        return temporary.name
    finally:
        temporary.close()
