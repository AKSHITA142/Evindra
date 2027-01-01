import hashlib
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from .. import pipeline
from ..config import settings
from ..csv_file import BadCsv, inspect_csv, read_preview
from ..database import get_db
from ..models import Job, JobStatus, User, new_id
from ..schemas import (
    ANSWERS,
    AnswerRequest,
    Intake,
    JobResponse,
    PreviewResponse,
    QuestionResponse,
)
from ..security import CurrentUser
from ..storage import (
    delete_files,
    delete_kept_files,
    delete_local_files,
    keep_answer,
    keep_upload,
    load_progress,
    load_upload,
    output_dir,
    upload_path,
    work_dir,
)

router = APIRouter(prefix="/api/jobs", tags=["jobs"])
Db = Annotated[Session, Depends(get_db)]

PREVIEW_ROWS = 6
FORM_OVERHEAD = 10_000  # bytes that the upload form adds around the file


def get_own_job(job_id: str, user: CurrentUser, db: Db) -> Job:
    job = db.get(Job, job_id)
    if job is None or job.owner_id != user.id:  # same answer, so other people's jobs stay hidden
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This dataset doesn't exist.")
    return job


OwnJob = Annotated[Job, Depends(get_own_job)]


def invalid(field: str, message: str) -> HTTPException:
    return HTTPException(
        status.HTTP_422_UNPROCESSABLE_CONTENT, {"field": field, "message": message}
    )


UPLOAD_FORM = {
    "type": "object",
    "required": ["file"],
    "properties": {"file": {"type": "string", "format": "binary"}},
}


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    openapi_extra={"requestBody": {"content": {"multipart/form-data": {"schema": UPLOAD_FORM}}}},
)
async def upload(request: Request, user: CurrentUser, db: Db) -> JobResponse:
    # The form is read here, not in the signature, so that nobody can send a file
    # before their login and the file's size have been checked.
    size = request.headers.get("content-length", "")
    if not size.isdigit():
        raise HTTPException(status.HTTP_411_LENGTH_REQUIRED, "The file size is missing.")
    if int(size) > settings.max_upload_mb * 1024 * 1024 + FORM_OVERHEAD:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"This file is larger than {settings.max_upload_mb} MB, which is the limit.",
        )
    async with request.form(max_files=1, max_fields=1) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise invalid("file", "Choose a CSV file.")
        job = await run_in_threadpool(save_upload, file, user, db)
    return JobResponse.model_validate(job)


def save_upload(file: UploadFile, user: User, db: Session) -> Job:
    name = PurePath((file.filename or "").replace("\\", "/")).name[-255:]
    if not name.lower().endswith(".csv"):
        raise invalid("file", "Choose a file that ends in .csv.")

    job = Job(id=new_id(), owner_id=user.id, file_name=name)
    path = upload_path(job)
    path.parent.mkdir(parents=True)
    try:
        digest = hashlib.sha256()
        with path.open("wb") as saved:
            while chunk := file.file.read(1 << 20):
                digest.update(chunk)
                saved.write(chunk)
        info = inspect_csv(path, settings.max_rows)

        job.file_size = path.stat().st_size
        job.file_hash = digest.hexdigest()
        job.encoding = info.encoding
        job.delimiter = info.delimiter
        job.row_count = info.row_count
        job.columns = info.columns
        keep_upload(job)
        db.add(job)
        db.commit()
    except BadCsv as error:
        delete_local_files(job)
        raise invalid("file", str(error)) from None
    except Exception:
        delete_files(job)
        raise
    return job


@router.get("")
def list_jobs(user: CurrentUser, db: Db) -> list[JobResponse]:
    jobs = db.scalars(select(Job).where(Job.owner_id == user.id).order_by(Job.created_at.desc()))
    return [JobResponse.model_validate(job) for job in jobs]


@router.get("/{job_id}")
def get_job(job: OwnJob) -> JobResponse:
    return JobResponse.model_validate(job)


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(job: OwnJob, db: Db) -> None:
    delete_kept_files(job.owner_id, job.id)  # First. If it fails, the job is still there to try again.
    db.delete(job)
    db.commit()
    pipeline.stop(job.id)
    delete_files(job)


@router.get("/{job_id}/preview")
def preview(job: OwnJob) -> PreviewResponse:
    rows = read_preview(load_upload(job), job.encoding, job.delimiter, PREVIEW_ROWS)
    return PreviewResponse(columns=job.columns, rows=rows)


@router.put("/{job_id}/intake")
def save_intake(body: Intake, job: OwnJob, db: Db) -> JobResponse:
    if job.status != JobStatus.CREATED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This dataset has already been started.")
    job.intake = check_intake(body, job.columns).model_dump()
    db.commit()
    return JobResponse.model_validate(job)


@router.post("/{job_id}/start")
def start(job: OwnJob, db: Db) -> JobResponse:
    if job.status != JobStatus.CREATED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This dataset has already been started.")
    if job.intake is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Answer the questions first.")
    return hand_over(job, db, JobStatus.CREATED)


def hand_over(job: Job, db: Session, status_now: JobStatus, answer: dict | None = None) -> JobResponse:
    """Gives the job to the pipeline. Of two requests at the same moment, only one gets through."""
    claimed = db.execute(
        update(Job)
        .where(Job.id == job.id, Job.status == status_now)
        .values(status=JobStatus.SUBMITTED, message=None)
    )
    db.commit()
    if claimed.rowcount == 0:
        raise HTTPException(status.HTTP_409_CONFLICT, "This was already answered.")
    if answer is not None:
        try:
            pipeline.write_file(work_dir(job) / "answer.json", answer)
            keep_answer(job)
        except Exception:  # Not saved, so the question is still open.
            db.execute(update(Job).where(Job.id == job.id).values(status=status_now))
            db.commit()
            raise
    pipeline.queue_job(job.id)
    db.refresh(job)
    return JobResponse.model_validate(job)


@router.get("/{job_id}/question")
def get_question(job: OwnJob) -> QuestionResponse:
    load_progress(job)
    question = pipeline.read_file(work_dir(job) / "question.json")
    if job.status != JobStatus.AWAITING_INPUT or question is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "There is no open question.")
    return QuestionResponse.model_validate(question)


@router.post("/{job_id}/answer")
def answer_question(body: AnswerRequest, job: OwnJob, db: Db) -> JobResponse:
    question = get_question(job)
    if question.id != body.question_id:  # answered in another tab
        raise HTTPException(status.HTTP_409_CONFLICT, "This was already answered.")
    adapter = ANSWERS[question.kind]
    try:
        answer = adapter.dump_python(adapter.validate_python(body.answer))
    except ValidationError:
        raise invalid("answer", "Something in your answer is missing or not possible.") from None
    return hand_over(
        job, db, JobStatus.AWAITING_INPUT, {"question_id": question.id, "answer": answer}
    )


@router.post("/{job_id}/retry")
def retry(job: OwnJob, db: Db) -> JobResponse:
    """Runs the step that failed once more, with the same answers."""
    return hand_over(job, db, JobStatus.FAILED)


@router.get("/{job_id}/results")
def get_results(job: OwnJob) -> dict:
    load_progress(job)
    results = pipeline.read_file(work_dir(job) / "results.json")
    if job.status != JobStatus.DONE or results is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "The results are not ready yet.")
    return results


@router.get("/{job_id}/logs")
def get_logs(job: OwnJob, after: Annotated[int, Query(ge=0)] = 0) -> list[dict]:
    """The live log. With `after`, only the lines that come after that many lines."""
    load_progress(job)
    return pipeline.read_lines(work_dir(job) / "log.jsonl", after)


@router.get("/{job_id}/files/{name}")
def download(name: str, job: OwnJob) -> FileResponse:
    load_progress(job)
    folder = output_dir(job)
    # Only names that are really in the folder, so a name can't lead anywhere else.
    if job.status != JobStatus.DONE or name not in {path.name for path in folder.iterdir()}:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This file doesn't exist.")
    return FileResponse(folder / name, filename=name)


def check_intake(intake: Intake, columns: list[str]) -> Intake:
    """Checks the answers against the file, and clears answers that don't apply."""
    intake = intake.model_copy()
    if intake.learning != "supervised":
        intake.target = None
        intake.problem_type = None
    if intake.learning == "unsupervised" or intake.problem_type == "regression":
        intake.worse_mistake = "none"
    if intake.split_strategy != "time":
        intake.time_column = None
    if intake.split_strategy != "group":
        intake.group_column = None

    if intake.target is not None and intake.target not in columns:
        raise invalid("target", "Choose a column from your file.")
    if not set(intake.remove_columns) <= set(columns):
        raise invalid("remove_columns", "Choose columns from your file.")
    if intake.target in intake.remove_columns:
        raise invalid("remove_columns", "You can't leave out the column you want to predict.")
    if len(set(intake.remove_columns) | ({intake.target} - {None})) >= len(columns):
        raise invalid("remove_columns", "Keep at least one column to learn from.")
    if intake.split_strategy == "time" and intake.time_column not in columns:
        raise invalid("time_column", "Choose the column that holds the date or time.")
    if intake.split_strategy == "group" and intake.group_column not in columns:
        raise invalid("group_column", "Choose the column that holds the group.")
    if intake.split_strategy == "stratified" and (
        intake.learning == "unsupervised" or intake.problem_type == "regression"
    ):
        raise invalid("split_strategy", "Balanced splitting only works for categories.")
    return intake
