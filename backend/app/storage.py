"""Where each job's files live: storage_dir/{user_id}/{job_id}/"""

import shutil
from pathlib import Path

from .config import settings
from .models import Job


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


def delete_user_files(user_id: int) -> None:
    shutil.rmtree(settings.storage_dir / str(user_id), ignore_errors=True)


def delete_files(job: Job) -> None:
    shutil.rmtree(job_dir(job), ignore_errors=True)
