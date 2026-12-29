from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app import pipeline
from app.config import settings
from app.main import app

CSV = "loan_id,age,city,repaid\nL-101,34,Pune,Yes\nL-102,,pune,No\nL-103,41,Surat,Yes\n"
ANSWERS = {"learning": "supervised", "target": "repaid", "problem_type": "classification"}


@pytest.fixture(autouse=True)
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline", "")
    return tmp_path


def sign_up(client: TestClient, name: str) -> TestClient:
    body = {"username": name, "email": f"{name}@example.com", "password": "long-enough-1"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    return client


@pytest.fixture
def user(client: TestClient) -> TestClient:
    return sign_up(client, "asha")


def upload(client: TestClient, content: str | bytes = CSV, name: str = "loans.csv"):
    return client.post("/api/jobs", files={"file": (name, content)})


def files_in(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()]


def test_upload_saves_the_file_unchanged(user: TestClient, storage: Path):
    response = upload(user)
    assert response.status_code == 201
    job = response.json()
    assert (job["row_count"], job["status"]) == (3, "created")
    assert job["columns"] == ["loan_id", "age", "city", "repaid"]
    assert [path.read_text() for path in files_in(storage)] == [CSV]
    assert [listed["id"] for listed in user.get("/api/jobs").json()] == [job["id"]]


def test_preview_returns_the_first_rows(user: TestClient):
    job = upload(user).json()
    preview = user.get(f"/api/jobs/{job['id']}/preview").json()
    assert preview["rows"][1] == ["L-102", "", "pune", "No"]


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (CSV, "loans.xlsx", "ends in .csv"),
        (b"PK\x03\x04\x00\x00", "loans.csv", "isn't a CSV"),
        ("", "loans.csv", "empty"),
        ("a,b\n", "loans.csv", "no rows"),
        ("a,b\n1,2\n1,2,3\n", "loans.csv", "Data row 2 has 3 values"),
        ("a\n" + "1\n" * 6, "loans.csv", "more than 5 rows"),
    ],
)
def test_bad_files_are_refused_and_not_kept(
    user: TestClient, storage: Path, monkeypatch: pytest.MonkeyPatch, content, name, message
):
    monkeypatch.setattr(settings, "max_rows", 5)
    response = upload(user, content, name)
    assert response.status_code == 422
    assert message in response.json()["detail"]["message"]
    assert files_in(storage) == []
    assert user.get("/api/jobs").json() == []


def test_too_large_a_file_is_refused(user: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert upload(user, "a\n" + "1\n" * 10_000).status_code == 413


@pytest.mark.parametrize(
    ("content", "columns"),
    [
        ("name;city\nZoë;Pune\n".encode("cp1252"), ["name", "city"]),
        ("name\tcity\nZoë\tPune\n".encode("utf-16"), ["name", "city"]),
        ("\ufeffname|city\nZoë|Pune\n".encode(), ["name", "city"]),
        (b",a,a\n0,1,2\n", ["Unnamed: 0", "a", "a.1"]),
    ],
)
def test_other_encodings_and_separators(user: TestClient, content: bytes, columns: list[str]):
    job = upload(user, content).json()
    assert job["columns"] == columns
    rows = user.get(f"/api/jobs/{job['id']}/preview").json()["rows"]
    assert rows[0][0] in ("Zoë", "0")


def test_every_route_needs_a_login(client: TestClient):
    assert upload(client).status_code == 401
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs/x").status_code == 401


def test_other_users_jobs_look_missing(user: TestClient):
    url = f"/api/jobs/{upload(user).json()['id']}"
    other = sign_up(TestClient(app), "ravi")
    assert other.get("/api/jobs").json() == []
    assert other.get(url).status_code == 404
    assert other.get(f"{url}/preview").status_code == 404
    assert other.put(f"{url}/intake", json=ANSWERS).status_code == 404
    assert other.post(f"{url}/start").status_code == 404
    assert other.delete(url).status_code == 404
    assert user.get(url).status_code == 200


def test_delete_removes_the_files(user: TestClient, storage: Path):
    url = f"/api/jobs/{upload(user).json()['id']}"
    assert user.delete(url).status_code == 204
    assert user.get(url).status_code == 404
    assert files_in(storage) == []


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"target": "missing"}, "target"),
        ({"remove_columns": ["missing"]}, "remove_columns"),
        ({"remove_columns": ["repaid"]}, "remove_columns"),
        ({"remove_columns": ["loan_id", "age", "city"]}, "remove_columns"),
        ({"split_strategy": "time"}, "time_column"),
        ({"split_strategy": "group", "group_column": "missing"}, "group_column"),
        ({"split_strategy": "stratified", "problem_type": "regression"}, "split_strategy"),
    ],
)
def test_answers_must_fit_the_file(user: TestClient, change: dict, field: str):
    url = f"/api/jobs/{upload(user).json()['id']}/intake"
    response = user.put(url, json=ANSWERS | change)
    assert response.status_code == 422
    assert response.json()["detail"]["field"] == field


def test_answers_that_do_not_apply_are_cleared(user: TestClient):
    url = f"/api/jobs/{upload(user).json()['id']}/intake"
    body = ANSWERS | {"learning": "unsupervised", "worse_mistake": "false_alarm", "time_column": "age"}
    intake = user.put(url, json=body).json()["intake"]
    assert (intake["target"], intake["problem_type"], intake["time_column"]) == (None, None, None)
    assert intake["worse_mistake"] == "none"


def test_job_waits_until_a_pipeline_is_connected(user: TestClient):
    url = f"/api/jobs/{upload(user).json()['id']}"
    assert user.post(f"{url}/start").status_code == 409  # no answers yet
    user.put(f"{url}/intake", json=ANSWERS)
    assert user.post(f"{url}/start").json()["status"] == "submitted"
    assert user.post(f"{url}/start").status_code == 409
    assert user.put(f"{url}/intake", json=ANSWERS).status_code == 409
    assert user.get("/api/config").json()["pipeline_connected"] is False


# Stand-ins for the real pipeline, loaded by name as the real one will be.
def fake_pipeline(job: pipeline.PipelineJob, update: pipeline.Update) -> None:
    assert job.intake.target == "repaid"
    update("cleaning", progress=30, message="Cleaning")
    (job.output_dir / "train.csv").write_text(job.csv_path.read_text(encoding=job.encoding))


def broken_pipeline(job: pipeline.PipelineJob, update: pipeline.Update) -> None:
    raise ValueError("private detail")


@pytest.mark.parametrize(("name", "end"), [("fake_pipeline", "done"), ("broken_pipeline", "failed")])
def test_connected_pipeline_runs_the_job(
    user: TestClient, db: Session, storage: Path, monkeypatch: pytest.MonkeyPatch, name: str, end: str
):
    monkeypatch.setattr(settings, "pipeline", f"{__name__}:{name}")
    monkeypatch.setattr(pipeline, "SessionLocal", sessionmaker(db.get_bind()))
    monkeypatch.setattr(pipeline.worker, "submit", lambda run, job_id: run(job_id))

    url = f"/api/jobs/{upload(user).json()['id']}"
    user.put(f"{url}/intake", json=ANSWERS)
    user.post(f"{url}/start")
    db.expire_all()
    job = user.get(url).json()
    assert job["status"] == end
    assert "private detail" not in (job["message"] or "")
    assert len(files_in(storage)) == (2 if end == "done" else 1)
