"""HTTP API for the PRLVS video summariser.

POST /api/jobs               multipart upload (field "file") -> 202 {"id": ...}
GET  /api/jobs/{id}          status, stage, progress, result
GET  /api/jobs/{id}/video    the summary MP4 once status is "done"
GET  /api/health             liveness + limits
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import video as vid
from .jobs import Job, JobStore
from .pipeline import Summariser

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

HERE = Path(__file__).resolve().parents[1]
GOOGLENET = os.environ.get("GOOGLENET_PATH", str(HERE / "model" / "googlenet_pool5.onnx"))
WEIGHTS = os.environ.get("PRLVS_WEIGHTS", str(HERE / "model" / "prlvs_baseline_all.npz"))
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "60"))
MIN_SECONDS = 6.0  # PRLVS needs more than K = 10 frames at 2 fps
MAX_BYTES = int(float(os.environ.get("MAX_MB", "50")) * 1024 * 1024)
BUDGET = float(os.environ.get("SUMMARY_BUDGET", "0.15"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
ALLOWED_TYPES = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}

# share of the progress bar given to each stage (features dominate the run time)
STAGE_SPAN = {"sampling frames": (0.0, 0.1), "extracting features": (0.1, 0.85), "finding shots": (0.85, 0.87),
              "running PRLVS": (0.87, 0.9), "rendering summary": (0.9, 1.0)}

state: dict = {}


def process(job: Job) -> dict:
    info = job.probe

    def progress(stage: str, frac: float) -> None:
        a, b = STAGE_SPAN.get(stage, (job.progress, job.progress))
        job.stage, job.progress = stage, a + (b - a) * frac

    return state["summariser"].run(job.input, job.output, info, progress)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["summariser"] = Summariser(GOOGLENET, WEIGHTS, budget=BUDGET, threads=int(os.environ.get("ORT_THREADS", "1")))
    state["jobs"] = JobStore(process, max_queue=int(os.environ.get("MAX_QUEUE", "5")))
    log.info("model loaded: %s", state["summariser"].model.meta)
    yield


app = FastAPI(title="PRLVS video summariser", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "max_seconds": MAX_SECONDS, "min_seconds": MIN_SECONDS, "max_mb": MAX_BYTES // (1024 * 1024),
            "summary_budget": BUDGET, "model": state["summariser"].model.meta if "summariser" in state else None}


@app.post("/api/jobs", status_code=202)
async def create_job(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported file type '{suffix or 'none'}'; use MP4, MOV, WebM, MKV or AVI")
    store: JobStore = state["jobs"]
    try:
        job = store.new_job()
    except OverflowError:
        raise HTTPException(503, "the server is busy; try again in a minute")
    try:
        size = 0
        with open(job.input, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, f"file is larger than {MAX_BYTES // (1024 * 1024)} MB")
                f.write(chunk)
        try:
            info = vid.probe(job.input)
        except vid.VideoError as e:
            raise HTTPException(422, str(e))
        if info.duration > MAX_SECONDS + 1.0:
            raise HTTPException(422, f"video is {info.duration:.0f} s long; the limit is {MAX_SECONDS:.0f} s")
        if info.duration < MIN_SECONDS:
            raise HTTPException(422, f"video is {info.duration:.1f} s long; it must be at least {MIN_SECONDS:.0f} s")
    except HTTPException:
        store.discard(job)
        raise
    job.probe = info
    store.submit(job)
    return JSONResponse({"id": job.id, "status": job.status}, status_code=202)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    store: JobStore = state["jobs"]
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown or expired job")
    return job.public(store.position(job))


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    job = state["jobs"].get(job_id)
    if job is None:
        raise HTTPException(404, "unknown or expired job")
    if job.status != "done" or not job.output.exists():
        raise HTTPException(409, "summary not ready")
    return FileResponse(job.output, media_type="video/mp4", filename=f"summary-{job.id}.mp4")
