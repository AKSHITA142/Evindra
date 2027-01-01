"""Where each job's files live: storage_dir/{user_id}/{job_id}/

Online, the server's disk is emptied at every restart. There, a bucket keeps the lasting copy, and the disk only
holds the files that are in use. In the bucket, each job has up to three files:

- raw.csv: the upload
- progress.tar.gz: the folders work and output, as they were after the last finished step. It is one file, so
  the folders always belong together.
- answer.json: the user's last answer
"""

import shutil
import tarfile
import threading
import uuid
from collections import defaultdict
from pathlib import Path

from . import bucket
from .config import settings
from .models import Job

loading: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


def job_dir(job: Job) -> Path:
    return settings.storage_dir / str(job.owner_id) / job.id


def upload_path(job: Job) -> Path:
    return job_dir(job) / "raw.csv"


def work_dir(job: Job) -> Path:
    """The pipeline's own files between two questions."""
    return job_dir(job) / "work"


def output_dir(job: Job) -> Path:
    """The files that the user can download."""
    return job_dir(job) / "output"


def key(job: Job, name: str) -> str:
    return f"{job.owner_id}/{job.id}/{name}"


# The upload


def keep_upload(job: Job) -> None:
    if bucket.is_used():
        bucket.put(key(job, "raw.csv"), upload_path(job))


def has_upload(job: Job) -> bool:
    return upload_path(job).exists() or (bucket.is_used() and bucket.exists(key(job, "raw.csv")))


def load_upload(job: Job) -> Path:
    path = upload_path(job)
    if bucket.is_used():
        with loading[job.id]:
            if not path.exists():
                bucket.get(key(job, "raw.csv"), path)
    return path


# The pipeline's files


def keep_answer(job: Job) -> None:
    if bucket.is_used():
        bucket.put(key(job, "answer.json"), work_dir(job) / "answer.json")


def keep_progress(job: Job) -> None:
    if not bucket.is_used():
        return
    packed = job_dir(job) / f"{uuid.uuid4().hex}.tar.gz"
    try:
        with tarfile.open(packed, "w:gz", compresslevel=1) as archive:
            for folder in (work_dir(job), output_dir(job)):
                if folder.exists():
                    archive.add(folder, folder.name)
        bucket.put(key(job, "progress.tar.gz"), packed)
    finally:
        packed.unlink(missing_ok=True)


def drop_progress(job: Job) -> None:
    """Forgets what could not be kept, so that the next run starts from the copy in the bucket."""
    if bucket.is_used():
        for folder in (work_dir(job), output_dir(job)):
            shutil.rmtree(folder, ignore_errors=True)


def load_progress(job: Job) -> None:
    """Brings the folders back after a restart. The work folder comes last, as the sign that all is there."""
    if not bucket.is_used() or work_dir(job).exists():
        return
    with loading[job.id]:
        if work_dir(job).exists():
            return
        new = job_dir(job) / uuid.uuid4().hex
        work, output = new / "work", new / "output"
        work.mkdir(parents=True)
        try:
            if bucket.get(key(job, "progress.tar.gz"), new / "progress.tar.gz"):
                with tarfile.open(new / "progress.tar.gz") as archive:
                    archive.extractall(new, filter="data")
            bucket.get(key(job, "answer.json"), work / "answer.json")
            shutil.rmtree(output_dir(job), ignore_errors=True)
            if output.exists():
                output.rename(output_dir(job))
            work.rename(work_dir(job))
        finally:
            shutil.rmtree(new, ignore_errors=True)


# Deleting


def delete_kept_files(user_id: int, job_id: str | None = None) -> None:
    if bucket.is_used():
        bucket.delete(f"{user_id}/{job_id}/" if job_id else f"{user_id}/")


def delete_user_files(user_id: int) -> None:
    shutil.rmtree(settings.storage_dir / str(user_id), ignore_errors=True)
    delete_kept_files(user_id)


def delete_local_files(job: Job) -> None:
    shutil.rmtree(job_dir(job), ignore_errors=True)
    loading.pop(job.id, None)


def delete_files(job: Job) -> None:
    delete_local_files(job)
    delete_kept_files(job.owner_id, job.id)
