"""Online, the disk is emptied at every restart, and everything must come back from the bucket."""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import bucket, pipeline
from app.config import settings
from test_pipeline import Dataset, connected  # noqa: F401  (connected is a fixture)


class Files(dict):
    """A bucket in memory."""

    broken = False

    def put(self, key: str, path: Path) -> None:
        if self.broken:
            raise ConnectionError("The bucket can't be reached")
        self[key] = path.read_bytes()

    def get(self, key: str, path: Path) -> bool:
        if key in self:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self[key])
        return key in self

    def delete(self, folder: str) -> None:
        if self.broken:
            raise ConnectionError("The bucket can't be reached")
        for key in [key for key in self if key.startswith(folder)]:
            del self[key]


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> Files:
    files = Files()
    monkeypatch.setattr(settings, "bucket_name", "files")
    for name in ("put", "get", "delete"):
        monkeypatch.setattr(bucket, name, getattr(files, name))
    monkeypatch.setattr(bucket, "exists", files.__contains__)
    return files


@pytest.fixture
def dataset(files: Files, client: TestClient, db: Session, connected: list[Callable]) -> Dataset:  # noqa: F811
    client = TestClient(client.app, raise_server_exceptions=False)
    return Dataset(client, db, connected)


def empty_the_disk(folder: Path) -> None:
    for path in folder.iterdir():
        shutil.rmtree(path)


def test_everything_comes_back_after_restarts(dataset: Dataset, files: Files, tmp_path: Path):
    empty_the_disk(tmp_path)
    assert len(dataset.client.get(f"{dataset.url}/preview").json()["rows"]) == 6
    dataset.start()
    empty_the_disk(tmp_path)
    dataset.work()

    for kind in ("goal", "plan"):
        empty_the_disk(tmp_path)
        question = dataset.question()
        assert question["kind"] == kind
        assert dataset.answer(question["data"]["suggested"]).json()["status"] == "submitted"
        empty_the_disk(tmp_path)  # The answer is safe as well.
        dataset.work()

    empty_the_disk(tmp_path)
    assert dataset.question()["kind"] == "review"
    dataset.answer({"action": "confirm"})
    assert dataset.work()["status"] == "done"

    empty_the_disk(tmp_path)
    results = dataset.client.get(f"{dataset.url}/results").json()["results"]
    for file in results["files"]:
        assert dataset.client.get(f"{dataset.url}/files/{file['name']}").status_code == 200
    titles = [line["title"] for line in dataset.client.get(f"{dataset.url}/logs").json()]
    assert titles[0] == "Reading your file" and titles[-1] == "Your files are ready"

    assert {key.split("/")[-1] for key in files} == {"raw.csv", "progress.tar.gz", "answer.json"}
    assert dataset.client.delete(dataset.url).status_code == 204
    assert not files


def test_nothing_is_lost_while_the_bucket_is_away(dataset: Dataset, files: Files):
    dataset.start()
    dataset.work()
    goal = dataset.question()

    files.broken = True
    assert dataset.answer(goal["data"]["suggested"]).status_code == 500
    assert dataset.client.get(dataset.url).json()["status"] == "awaiting_input"
    assert dataset.client.delete(dataset.url).status_code == 500
    assert dataset.client.get(dataset.url).status_code == 200

    files.broken = False
    dataset.answer(goal["data"]["suggested"])
    files.broken = True
    assert dataset.work()["status"] == "failed"
    files.broken = False
    assert dataset.client.post(f"{dataset.url}/retry").status_code == 200
    assert dataset.work()["status"] == "awaiting_input"
    assert dataset.question()["kind"] == "plan"


def test_deleting_the_account_empties_the_bucket(dataset: Dataset, files: Files):
    files["999/someone-else/raw.csv"] = b""
    body = {"password": "long-enough-1"}
    assert dataset.client.post("/api/auth/delete-account", json=body).status_code == 204
    assert list(files) == ["999/someone-else/raw.csv"]


def test_a_bad_file_is_not_kept(dataset: Dataset, files: Files):
    before = dict(files)
    response = dataset.client.post("/api/jobs", files={"file": ("empty.csv", b"")})
    assert response.status_code == 422 and files == before


def test_missing_settings_are_named(monkeypatch: pytest.MonkeyPatch):
    bucket.client.cache_clear()
    monkeypatch.setattr(settings, "bucket_name", "files")
    monkeypatch.setattr(settings, "aws_region", "us-east-2")
    monkeypatch.setattr(settings, "aws_endpoint_url_s3", "")
    with pytest.raises(RuntimeError, match="AWS_ENDPOINT_URL_S3") as error:
        bucket.check()
    assert "AWS_REGION" not in str(error.value)


def test_the_server_rests_only_when_all_work_is_done(dataset: Dataset, monkeypatch: pytest.MonkeyPatch):
    told: list[bool] = []
    monkeypatch.setattr(pipeline, "stay_awake", told.append)
    monkeypatch.setattr(pipeline, "run_job", lambda _: None)
    pipeline.queue_job("first")
    pipeline.queue_job("second")
    dataset.waiting.pop(0)()
    assert told == [True]
    dataset.waiting.pop(0)()
    assert told == [True, True, False]

    def no_answer(_: bool) -> None:
        raise ConnectionError

    monkeypatch.setattr(pipeline, "stay_awake", no_answer)
    pipeline.queue_job("third")
    dataset.waiting.pop(0)()  # The work goes on.
    assert not pipeline.unfinished
