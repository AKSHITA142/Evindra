"""The website together with the real pipeline, on a small file and without AI."""

import io
import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app import pipeline
from app.config import settings
from app.main import app
from app.models import Job, JobStatus

CITIES = ["Pune", "Surat", "Delhi"]
ROWS = [
    f"L-{i},{20 + i * 7 % 45},{CITIES[i % 3]},{i * 37 % 100},{'Yes' if i * 37 % 100 + i % 9 > 52 else 'No'}"
    for i in range(120)
]
CSV = "loan_id,age,city,income,repaid\n" + "\n".join(ROWS)
ANSWERS = {
    "learning": "supervised",
    "target": "repaid",
    "description": "Will the loan be repaid?",
    "time_limit_minutes": 1,
    "use_ai": False,
}


@pytest.fixture(autouse=True)
def connected(tmp_path: Path, db: Session, monkeypatch: pytest.MonkeyPatch) -> list[Callable]:
    """Jobs wait in this list until a test runs them."""
    waiting: list[Callable] = []
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "pipeline_enabled", True)
    monkeypatch.setattr(pipeline, "SessionLocal", sessionmaker(db.get_bind(), expire_on_commit=False))
    monkeypatch.setattr(pipeline.worker, "submit", lambda run, *a: waiting.append(lambda: run(*a)))
    return waiting


def sign_up(client: TestClient, name: str) -> TestClient:
    body = {"username": name, "email": f"{name}@example.com", "password": "long-enough-1"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    return client


class Dataset:
    def __init__(self, client: TestClient, db: Session, waiting: list[Callable]):
        self.client, self.db, self.waiting = sign_up(client, "asha"), db, waiting
        job = client.post("/api/jobs", files={"file": ("loans.csv", CSV)}).json()
        self.id, self.url = job["id"], f"/api/jobs/{job['id']}"

    def start(self, **answers) -> None:
        assert self.client.put(f"{self.url}/intake", json=ANSWERS | answers).status_code == 200
        assert self.client.post(f"{self.url}/start").json()["status"] == "submitted"

    def work(self) -> dict:
        while self.waiting:
            self.waiting.pop(0)()
        self.db.expire_all()
        return self.client.get(self.url).json()

    def question(self) -> dict:
        return self.client.get(f"{self.url}/question").json()

    def answer(self, answer: dict, question_id: str | None = None):
        body = {"question_id": question_id or self.question()["id"], "answer": answer}
        return self.client.post(f"{self.url}/answer", json=body)


@pytest.fixture
def dataset(client: TestClient, db: Session, connected: list[Callable]) -> Dataset:
    return Dataset(client, db, connected)


def test_from_the_first_question_to_the_files(dataset: Dataset, tmp_path: Path):
    dataset.start()
    assert dataset.client.get(f"{dataset.url}/question").status_code == 409
    assert dataset.work()["status"] == "awaiting_input"

    goal = dataset.question()
    assert (goal["kind"], goal["data"]["suggested"]["target"]) == ("goal", "repaid")
    assert dataset.answer({"task": "classification"}).status_code == 422
    assert dataset.answer(goal["data"]["suggested"]).json()["status"] == "submitted"
    assert dataset.answer(goal["data"]["suggested"], goal["id"]).status_code == 409
    dataset.work()

    plan = dataset.question()
    assert plan["data"]["labels"] and plan["data"]["suggested"]["strategy"] == "stratified"
    everything = [column["name"] for column in plan["data"]["columns"]]
    dataset.answer(plan["data"]["suggested"] | {"exclude": everything})
    dataset.work()
    again = dataset.question()
    assert again["kind"] == "plan" and "at least one feature" in again["error"]
    assert dataset.answer(plan["data"]["suggested"], plan["id"]).status_code == 409
    dataset.answer(plan["data"]["suggested"])
    dataset.work()

    review = dataset.question()
    results = review["data"]["results"]
    assert review["kind"] == "review" and results["ranking"]["models"]
    assert results["train_rows"] + results["test_rows"] == 120
    assert results["best_kind"] in ("tree", "linear")
    assert dataset.client.get(f"{dataset.url}/results").status_code == 409
    assert dataset.client.get(f"{dataset.url}/files/final_test.csv").status_code == 404

    dataset.answer({"action": "run", "choices": {"columns|city": "leave_out"}})
    dataset.work()
    changed = dataset.question()["data"]
    assert changed["can_undo"] and changed["rounds"][0]["changes"][0]["column"] == "city"
    dataset.answer({"action": "undo"})
    dataset.work()
    assert dataset.question()["data"]["rounds"] == []

    dataset.answer({"action": "confirm"})
    assert dataset.work()["status"] == "done"
    done = dataset.client.get(f"{dataset.url}/results").json()["results"]
    for file in done["files"]:
        assert dataset.client.get(f"{dataset.url}/files/{file['name']}").status_code == 200
    archive = dataset.client.get(f"{dataset.url}/files/evindra-results.zip")
    names = zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    top = {name for name in names if not name.startswith("other files/")}
    assert top == {"final_train.csv", "final_test.csv", "model.joblib", "test_predictions.csv", "report.html"}
    other = "tree" if done["best_kind"] == "linear" else "linear"
    assert f"other files/train_{other}.csv" in names and f"other files/train_{done['best_kind']}.csv" not in names

    # The model must work with its final files as they are, without any further preparation.
    folder = next(tmp_path.rglob("final_test.csv")).parent
    final, said = pd.read_csv(folder / "final_test.csv"), pd.read_csv(folder / "test_predictions.csv")
    codes = json.loads((folder / "schema.json").read_text())["target_codes"]
    answers = joblib.load(folder / "model.joblib").learner.predict(final.drop(columns="repaid").to_numpy(dtype=float))
    assert [codes[value] for value in said["predicted"]] == [int(value) for value in answers]
    assert [codes[value] for value in said["actual"]] == final["repaid"].tolist()
    report = dataset.client.get(f"{dataset.url}/files/report.html").text
    assert "Want to improve it further?" in report
    explained = {name for row in re.findall(r"<tr><td>([\w., ]+)</td>", report) for name in row.split(", ")}
    assert {name.removeprefix("other files/") for name in names} <= explained  # no file is left without a word about it
    assert "<strong>final_train.csv</strong>" in report and "<strong>final_test.csv</strong>" in report

    logs = dataset.client.get(f"{dataset.url}/logs").json()
    titles = [line["title"] for line in logs]
    story = ["Reading your file", "You approved the goal", "You approved the plan", "loan_id: Leave this column out",
             "Final check finished", "You changed city", "You undid the last changes", "You confirmed the results", "Your files are ready"]
    places = [titles.index(title) for title in story]
    assert places == sorted(places)
    assert titles.count("loan_id: Leave this column out") == 1
    assert "ai" not in {line["by"] for line in logs}
    assert dataset.client.get(f"{dataset.url}/logs?after={len(logs) - 2}").json() == logs[-2:]

    improve = done["improve"]
    assert improve["model"] == done["ranking"]["models"][0]["name"]
    assert improve["settings"] and all(setting["next"] for setting in improve["settings"])
    assert dataset.client.get(f"{dataset.url}/files/..%2Fraw.csv").status_code == 404
    assert dataset.client.get(f"{dataset.url}/files/raw.csv").status_code == 404

    other = sign_up(TestClient(app), "ravi")
    for path in ("results", "question", "logs", "files/train.csv"):
        assert other.get(f"{dataset.url}/{path}").status_code == 404
    assert other.post(f"{dataset.url}/retry").status_code == 404
    body = {"question_id": "x", "answer": {}}
    assert other.post(f"{dataset.url}/answer", json=body).status_code == 404

    assert dataset.client.delete(dataset.url).status_code == 204
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize(
    ("split", "rows", "note"),
    [
        ({}, 120, "3 repeated rows were removed."),
        ({"strategy": "group", "key": "loan_id"}, 123, "No repeated rows were removed, because"),
    ],
)
def test_the_results_say_how_many_repeats_were_removed(dataset: Dataset, split: dict, rows: int, note: str):
    repeats = "".join(f"\nM-{row[2:]}" for row in ROWS[:3])
    job = dataset.client.post("/api/jobs", files={"file": ("loans.csv", CSV + repeats)}).json()
    dataset.id, dataset.url = job["id"], f"/api/jobs/{job['id']}"
    dataset.start()
    dataset.work()
    dataset.answer(dataset.question()["data"]["suggested"])
    dataset.work()

    plan = dataset.question()["data"]
    assert plan["repeated_rows"] == 3
    dataset.answer(plan["suggested"] | split | {"drop_repeats": True})
    dataset.work()
    results = dataset.question()["data"]["results"]
    assert results["train_rows"] + results["test_rows"] == rows
    assert any(warning.startswith(note) for warning in results["warnings"])


def test_the_plan_warns_when_a_useful_column_is_left_out(dataset: Dataset):
    """Income mostly decides about the loans. The ID and the city tell nothing."""
    many = "\n".join(f"L-{i},{20 + i * 7 % 45},{CITIES[i * 11 % 3]},{i * 37 % 101},{'Yes' if i * 37 % 101 + i * 13 % 47 > 73 else 'No'}" for i in range(400))
    job = dataset.client.post("/api/jobs", files={"file": ("loans.csv", f"{CSV.splitlines()[0]}\n{many}")}).json()
    dataset.id, dataset.url = job["id"], f"/api/jobs/{job['id']}"
    dataset.start(remove_columns=["loan_id", "city", "income"])
    dataset.work()
    dataset.answer(dataset.question()["data"]["suggested"])
    dataset.work()

    plan = dataset.question()["data"]
    assert {column["name"] for column in plan["columns"] if column.get("missed")} == {"income"}
    assert "income" in plan["suggested"]["exclude"]  # The user decides.
    titles = [line["title"] for line in dataset.client.get(f"{dataset.url}/logs").json()]
    assert "You left out income, but it looks useful" in titles


def test_the_results_show_the_exact_values(dataset: Dataset):
    """Two ages and one city are blank. The rest shows what the blanks must become."""
    rows = [row.split(",") for row in ROWS]
    rows[3][1] = rows[8][1] = rows[5][2] = ""
    for row in rows[:60]:
        row[2] = row[2].replace("Surat", "Pune")  # Pune is now the most common.
    csv = "\n".join([CSV.splitlines()[0], *(",".join(row) for row in rows)])
    job = dataset.client.post("/api/jobs", files={"file": ("loans.csv", csv)}).json()
    dataset.id, dataset.url = job["id"], f"/api/jobs/{job['id']}"
    dataset.start()
    for _ in range(2):
        dataset.work()
        dataset.answer(dataset.question()["data"]["suggested"])
    dataset.work()

    results = dataset.question()["data"]["results"]
    values = {decision["id"]: decision.get("value", "") for decision in results["decisions"]}
    assert values["blanks|city"] == "1 blank becomes Pune."
    assert values["blanks|age"].startswith("2 blanks become ")
    assert values["encoding|city"] == "Columns for Pune, Delhi, Surat."


def test_a_crash_is_shown_without_details_and_can_be_retried(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
):
    dataset.start()
    real = pipeline.sys.executable
    monkeypatch.setattr(pipeline.sys, "executable", "/bin/false")
    failed = dataset.work()
    assert (failed["status"], failed["message"]) == ("failed", pipeline.WENT_WRONG)
    monkeypatch.setattr(pipeline.sys, "executable", real)
    assert dataset.client.post(f"{dataset.url}/retry").json()["status"] == "submitted"
    assert dataset.client.post(f"{dataset.url}/retry").status_code == 409
    assert dataset.work()["status"] == "awaiting_input"


def test_interrupted_jobs_continue_at_the_next_start(dataset: Dataset):
    dataset.start()
    dataset.waiting.clear()
    dataset.db.get(Job, dataset.id).status = JobStatus.RANKING
    dataset.db.commit()
    pipeline.queue_waiting_jobs()
    assert dataset.work()["status"] == "awaiting_input"
    pipeline.queue_waiting_jobs()
    assert dataset.waiting == []  # it waits for the user now


@pytest.mark.parametrize("whole_account", [False, True])
def test_deleting_stops_the_run(
    dataset: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, whole_account: bool
):
    dataset.start()
    change = pipeline.change

    def delete_first(job_id: str, **values) -> bool:
        monkeypatch.setattr(pipeline, "change", change)
        assert job_id in pipeline.running
        if whole_account:
            body = {"password": "long-enough-1"}
            assert dataset.client.post("/api/auth/delete-account", json=body).status_code == 204
        else:
            assert dataset.client.delete(dataset.url).status_code == 204
        return change(job_id, **values)

    monkeypatch.setattr(pipeline, "change", delete_first)
    dataset.waiting.pop(0)()
    assert pipeline.running == {}
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]
