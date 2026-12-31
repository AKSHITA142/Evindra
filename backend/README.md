# Evindra backend

FastAPI and SQLAlchemy. Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8001
.venv/bin/pytest
```

API docs: http://localhost:8001/docs

## Database

Without `DATABASE_URL` in `.env`, data is kept in the local file `evindra.db`. With a PostgreSQL link, such as
one from Neon, it is kept there. The tables are created and updated when the server starts.

After changing `app/models.py`, make a new version, read it, and commit it with the change:

```bash
.venv/bin/alembic revision --autogenerate -m "what changed"
```

It can't see changes to `ix_users_username_lower`, so write those by hand.

The tests use a database in memory. To run them on PostgreSQL, in a temporary schema that is removed after:

```bash
TEST_DATABASE_URL=postgresql://... .venv/bin/pytest
```

## Uploads

A CSV sent to `POST /api/jobs` is checked, then kept unchanged in `storage/{user_id}/{job_id}/raw.csv`.
The user's answers are saved with `PUT /api/jobs/{id}/intake`, and `POST /api/jobs/{id}/start` hands the job over.

## Connecting the pipeline

The data pipeline is built separately. It needs one function:

```python
from app.pipeline import PipelineJob, Update

def run(job: PipelineJob, update: Update) -> None:
    update("cleaning", progress=30, message="Removing repeated rows")
    # read job.csv_path with job.encoding and job.delimiter
    # use the answers in job.intake
    # write train.csv, test.csv and the rest into job.output_dir
```

Install the pipeline in this virtual environment, then name its function in `.env` and restart:

```bash
PIPELINE=evindra_pipeline.main:run
```

- Returning marks the job `done`. Raising an exception marks it `failed`.
- Allowed statuses are in `JobStatus` (`app/models.py`). The answers are in `Intake` (`app/schemas.py`).
- Jobs run one at a time. Jobs submitted before the pipeline was connected start at the next restart.
- Not built yet: pausing for the user's approval (`awaiting_input`), downloading results, and
  restarting a job that was running when the server stopped.
