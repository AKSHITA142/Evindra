"""The one place where the data pipeline connects to the website.

The pipeline is built separately. To connect it, set PIPELINE in .env to its function:

    PIPELINE=evindra_pipeline.main:run

The website then calls it once per job, in a background thread:

    def run(job: PipelineJob, update: Update) -> None:
        update("cleaning", progress=30, message="Removing repeated rows")
        ...
        # write train.csv, test.csv and the rest into job.output_dir

Returning normally marks the job "done". Raising an exception marks it "failed".
Until PIPELINE is set, jobs are saved and wait with the status "submitted".
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

from sqlalchemy import select

from .config import settings
from .database import SessionLocal
from .models import Job, JobStatus
from .schemas import Intake
from .storage import output_dir, upload_path

log = logging.getLogger(__name__)
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")


@dataclass(frozen=True)
class PipelineJob:
    """Everything the pipeline needs. It holds no user name or email."""

    job_id: str
    csv_path: Path  # the upload, unchanged; read it with the two settings below
    encoding: str
    delimiter: str
    output_dir: Path  # already created
    intake: Intake


class Update(Protocol):
    def __call__(self, status: str, progress: int = ..., message: str | None = ...) -> None:
        """Shows the user where the job is. `status` is one of the JobStatus values."""


def is_connected() -> bool:
    return bool(settings.pipeline)


def load_pipeline() -> Callable[[PipelineJob, Update], None]:
    module, _, function = settings.pipeline.partition(":")
    return getattr(import_module(module), function)


def queue_job(job_id: str) -> None:
    if is_connected():
        worker.submit(run_job, job_id)


def queue_waiting_jobs() -> None:
    """At startup, picks up jobs that were submitted before the pipeline was connected."""
    if not is_connected():
        return
    with SessionLocal() as db:
        waiting = select(Job.id).where(Job.status == JobStatus.SUBMITTED).order_by(Job.created_at)
        for job_id in db.scalars(waiting):
            queue_job(job_id)


def run_job(job_id: str) -> None:
    def update(status: str, progress: int = 0, message: str | None = None) -> None:
        with SessionLocal() as db:
            if job := db.get(Job, job_id):
                job.status = JobStatus(status)
                job.progress = progress
                job.message = message
                db.commit()

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if job is None or job.status != JobStatus.SUBMITTED:  # deleted, or already picked up
            return
        details = PipelineJob(
            job_id=job.id,
            csv_path=upload_path(job),
            encoding=job.encoding,
            delimiter=job.delimiter,
            output_dir=output_dir(job),
            intake=Intake.model_validate(job.intake),
        )

    try:
        update(JobStatus.INGESTING)
        details.output_dir.mkdir(parents=True, exist_ok=True)
        load_pipeline()(details, update)
        update(JobStatus.DONE, progress=100)
    except Exception:
        log.exception("Job %s failed", job_id)
        update(JobStatus.FAILED, message="Something went wrong while preparing your data.")
