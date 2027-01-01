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
With `BUCKET_NAME` set, a bucket keeps the lasting copy.
The user's answers are saved with `PUT /api/jobs/{id}/intake`, and `POST /api/jobs/{id}/start` hands the job over.

## The data pipeline

The pipeline is in `pipeline/`. It also runs without the website: `.venv/bin/python -m pipeline.main`.

The website runs it in short steps (`app/pipeline.py`). Each step is a process of its own that works up to the
next question for the user, saves everything in `storage/{user_id}/{job_id}/work/` and ends (`pipeline/web.py`).

- `GET /api/jobs/{id}/question` returns the open question, and `POST /api/jobs/{id}/answer` starts the next step.
- After the user confirms the results, `GET /api/jobs/{id}/results` and `/api/jobs/{id}/files/{name}` are open.
- Jobs run one at a time. A job that was interrupted continues from its last question when the server starts.
- `POST /api/jobs/{id}/retry` runs a failed step again.
- `PIPELINE_ENABLED=false` in `.env` lets new jobs wait.

AI needs `OPENAI_API_KEY` in `.env`. Without it, the pipeline uses its own rules.

On a Mac, XGBoost needs `brew install libomp`. Without it, one model fewer is compared.

## Online

- **Vercel** serves the website and passes `/api` on to the backend (`frontend/vercel.json`), so the login cookie
  works as it does locally.
- **Modal** runs the backend and the pipeline (`modal_app.py`, `Dockerfile`). It sleeps when nobody visits. The
  next visit starts it again, which takes some seconds. While a dataset is being worked on, it stays awake.
- **A private S3 bucket**, such as Neon's, keeps uploads, progress and results, because Modal's disk is emptied
  whenever it sleeps (`app/storage.py`).

The backend:

1. Make a PostgreSQL database. The tables are created at the first start.
2. Make a **private** bucket named `evindra-files`, and a credential that can read and write.
3. On Modal's Secrets page, make a custom secret named `evindra` with `DATABASE_URL`, `OPENAI_API_KEY`,
   `OPENAI_MODEL`, `OPENAI_EFFORT`, `AWS_ENDPOINT_URL_S3`, `AWS_REGION`, `AWS_ACCESS_KEY_ID` and
   `AWS_SECRET_ACCESS_KEY`.
4. From the folder that holds `modal_app.py`:

```bash
python3.12 -m venv ~/modal-cli
~/modal-cli/bin/pip install modal==1.7.1
~/modal-cli/bin/modal setup
~/modal-cli/bin/modal deploy --strategy recreate modal_app.py
```

Run the last command again after every change. `--strategy recreate` stops the old server first, so two never work
on the same dataset.

The website: import the repository on Vercel with `frontend` as the root directory. In `frontend/vercel.json`,
`destination` must be the address that Modal shows.
