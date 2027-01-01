"""Runs the data pipeline for the website.

The pipeline works in short runs, see pipeline/web.py. Each run ends with a question for the user, or with the
finished files. It is a process of its own, so heavy work can't slow down or crash the website, and nothing
stays in memory while a user thinks about an answer. One job runs at a time and the others wait their turn.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sqlalchemy import select, update

from .config import BACKEND_DIR, settings
from .csv_file import name_columns
from .database import SessionLocal
from .models import Job, JobStatus
from .schemas import Intake
from .storage import (
    delete_files,
    drop_progress,
    has_upload,
    keep_progress,
    load_progress,
    load_upload,
    output_dir,
    upload_path,
    work_dir,
)

log = logging.getLogger(__name__)
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")

running: dict[str, subprocess.Popen] = {}
closing = threading.Event()

# A server that sleeps when nobody visits must stay awake while it works. modal_app.py puts a switch here.
stay_awake: Callable[[bool], None] | None = None
unfinished: set[str] = set()

# A job with one of these was being worked on when the website stopped.
WORKING = [
    JobStatus.SUBMITTED,
    JobStatus.INGESTING,
    JobStatus.PROFILING,
    JobStatus.CLEANING,
    JobStatus.SPLITTING,
    JobStatus.INSPECTING,
    JobStatus.DECIDING,
    JobStatus.FITTING,
    JobStatus.RANKING,
    JobStatus.REPORTING,
]
WENT_WRONG = "Something went wrong while preparing your data. Your file and answers are still here."
TOO_LONG = "This took too long, so it was stopped. Your file and answers are still here."


def is_connected() -> bool:
    return settings.pipeline_enabled


def queue_job(job_id: str) -> None:
    if is_connected():
        unfinished.add(job_id)
        worker.submit(work, job_id)


def work(job_id: str) -> None:
    switch(awake=True)
    try:
        run_job(job_id)
    finally:
        unfinished.discard(job_id)
        rest_if_done()


def rest_if_done() -> None:
    # A server that is being stopped leaves the switch on, so that the next one starts and continues the work.
    if not unfinished and not closing.is_set():
        switch(awake=False)


def switch(awake: bool) -> None:
    if stay_awake:
        try:
            stay_awake(awake)
        except Exception:  # The work matters more.
            log.exception("The server could not be told to %s", "stay awake" if awake else "rest")


def queue_waiting_jobs() -> None:
    """At startup, continues every job that was waiting or being worked on."""
    if not is_connected():
        return
    with SessionLocal() as db:
        for job in db.scalars(select(Job).where(Job.status.in_(WORKING)).order_by(Job.created_at)):
            if not has_upload(job):  # it was uploaded to another computer
                continue
            job.status = JobStatus.SUBMITTED
            db.commit()
            queue_job(job.id)


def stop(job_id: str) -> None:
    """Ends the run of a deleted job."""
    if process := running.get(job_id):
        end(process)


def shut_down() -> None:
    """Interrupted jobs continue at the next start, from the last question."""
    closing.set()
    worker.shutdown(wait=False, cancel_futures=True)
    for process in list(running.values()):
        end(process)


def end(process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # it ended a moment ago
            pass


def write_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.write_text(json.dumps(data), encoding="utf-8")
    new.replace(path)


def read_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def read_lines(path: Path, after: int) -> list[Any]:
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in lines[after:-1]]  # the last one may still be being written


def change(job_id: str, **values: Any) -> bool:
    """False when the job was deleted."""
    with SessionLocal() as db:
        found = db.execute(update(Job).where(Job.id == job_id).values(**values)).rowcount
        db.commit()
    return found > 0


def run_job(job_id: str) -> None:
    if closing.is_set():
        return
    with SessionLocal() as db:
        claimed = db.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.SUBMITTED)
            .values(status=JobStatus.INGESTING, message=None)
        )
        db.commit()
        job = db.get(Job, job_id)
    if job is None or claimed.rowcount == 0:  # deleted, or already picked up
        return

    try:
        load_upload(job)
        load_progress(job)
        outcome = run_pipeline(job)
        if not closing.is_set():
            save_progress(job)
    except Exception:
        log.exception("Job %s failed", job_id)
        outcome = {"status": JobStatus.FAILED, "message": WENT_WRONG}
    if closing.is_set():
        return
    if not change(job_id, **outcome):
        try:
            delete_files(job)  # what the run wrote after the job was deleted
        except Exception:
            log.exception("The files of deleted job %s are still there", job_id)


def save_progress(job: Job) -> None:
    try:
        keep_progress(job)
    except Exception:
        drop_progress(job)
        raise


def describe(job: Job) -> dict[str, Any]:
    """Everything the pipeline needs. It holds no user name or email."""
    intake = Intake.model_validate(job.intake).model_dump()
    # The same names, unless the file was uploaded before names were tidied.
    names = dict(zip(job.columns, name_columns(job.columns), strict=True))
    for answer in ("target", "time_column", "group_column"):
        intake[answer] = names.get(intake[answer])
    intake["remove_columns"] = [names[name] for name in intake["remove_columns"]]
    return {
        "csv_path": str(upload_path(job).resolve()),
        "output_dir": str(output_dir(job).resolve()),
        "encoding": job.encoding,
        "delimiter": job.delimiter,
        "columns": list(names.values()),
        "file_name": job.file_name,
        "file_hash": job.file_hash,
        "intake": intake,
    }


def run_pipeline(job: Job) -> dict[str, Any]:
    """One run, up to the next question. Returns what to save about the job."""
    folder = work_dir(job)
    write_file(folder / "input.json", describe(job))
    hidden = ("DATABASE", "TEST_", "BUCKET", "AWS_")  # The pipeline has no use for these.
    process = subprocess.Popen(
        [sys.executable, "-m", "pipeline.web", str(folder.resolve())],
        cwd=BACKEND_DIR,
        env={name: value for name, value in os.environ.items() if not name.startswith(hidden)},
        stdin=subprocess.PIPE,  # stays open while the website runs
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,  # so its helpers stop with it
    )
    running[job.id] = process
    late = threading.Event()

    def give_up() -> None:
        late.set()
        end(process)

    minutes = 30 + 3 * job.intake["time_limit_minutes"]
    timer = threading.Timer(minutes * 60, give_up)
    timer.daemon = True
    timer.start()
    problems: list[str] = []
    listener = threading.Thread(target=lambda: problems.append(process.stderr.read()), daemon=True)
    listener.start()
    outcome: dict[str, Any] = {}
    try:
        if closing.is_set():
            end(process)
        for line in process.stdout:
            news = json.loads(line)
            if "end" in news:
                outcome = news
            elif not change(job.id, **news):
                end(process)  # deleted just before this run began
        process.wait()
    finally:
        timer.cancel()
        end(process)
        process.wait()
        running.pop(job.id, None)
        listener.join(timeout=5)
        process.stdin.close()
        process.stdout.close()

    if problems and problems[0].strip() and not closing.is_set():
        log.warning("Pipeline, job %s:\n%s", job.id, problems[0][-4000:])
    match outcome.get("end"):
        case "question":
            return {"status": JobStatus.AWAITING_INPUT, "message": None}
        case "done":
            return {"status": JobStatus.DONE, "progress": 100, "message": None}
        case "failed":
            return {"status": JobStatus.FAILED, "message": outcome["message"]}
    return {"status": JobStatus.FAILED, "message": TOO_LONG if late.is_set() else WENT_WRONG}
