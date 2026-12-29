from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import pipeline
from .config import settings
from .database import Base, engine
from .routes import auth, jobs
from .schemas import ConfigResponse


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    Base.metadata.create_all(engine)
    pipeline.queue_waiting_jobs()
    yield


app = FastAPI(title="Evindra API", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(jobs.router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def config() -> ConfigResponse:
    return ConfigResponse(
        max_upload_mb=settings.max_upload_mb,
        max_rows=settings.max_rows,
        pipeline_connected=pipeline.is_connected(),
    )
