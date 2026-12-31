from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.config import settings
from app.main import app
from app.models import Job, LoginSession, PasswordAttempts, User
from app.security import SESSION_COOKIE

ASHA = {"username": "asha", "email": "asha@example.com", "password": "correct-horse"}


def register(client, **changes):
    return client.post("/api/auth/register", json=ASHA | changes)


def log_in(client, email=ASHA["email"], password=ASHA["password"]):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_register_signs_the_user_in(client):
    response = register(client)
    assert response.status_code == 201
    assert "password" not in response.text
    assert client.get("/api/auth/me").json()["username"] == "asha"


def test_secrets_are_never_stored_in_plain_text(client, db):
    register(client)
    assert db.scalar(select(User)).password_hash.startswith("$argon2id$")
    assert db.scalar(select(LoginSession)).token_hash != client.cookies[SESSION_COOKIE]


def test_session_cookie_is_hidden_from_scripts(client):
    cookie = register(client).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"username": "other", "email": "ASHA@example.com"}, "email"),
        ({"username": "Asha", "email": "other@example.com"}, "username"),
    ],
)
def test_duplicates_are_refused_whatever_the_case(client, changes, field):
    register(client)
    response = register(client, **changes)
    assert response.status_code == 409
    assert response.json()["detail"]["field"] == field


@pytest.mark.parametrize(
    "changes",
    [{"password": "short"}, {"email": "not-an-email"}, {"username": "a"}, {"username": "a b c"}],
)
def test_invalid_details_are_refused(client, changes):
    assert register(client, **changes).status_code == 422


def test_login_and_logout(client):
    register(client)
    old_token = client.cookies[SESSION_COOKIE]
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401

    # The old token is dead even if someone kept a copy of it.
    client.cookies.set(SESSION_COOKIE, old_token)
    assert client.get("/api/auth/me").status_code == 401
    client.cookies.clear()

    assert log_in(client, email="Asha@Example.com").status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_wrong_password_and_unknown_email_look_the_same(client):
    register(client)
    wrong = log_in(client, password="wrong-password")
    unknown = log_in(client, email="nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_expired_session_is_refused(client, db):
    register(client)
    db.execute(update(LoginSession).values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
    db.commit()
    db.expire_all()
    assert client.get("/api/auth/me").status_code == 401


def test_login_stops_after_too_many_wrong_passwords(client):
    register(client)
    for _ in range(5):
        assert log_in(client, password="wrong-password").status_code == 401
    # Even the right password is refused now, in any letter case of the email.
    blocked = log_in(client, email="ASHA@example.com")
    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "Too many attempts. Try again in 15 minutes."
    # Nobody else is affected, and an unknown email behaves the same.
    register(client, username="ravi", email="ravi@example.com")
    assert log_in(client, email="ravi@example.com").status_code == 200
    unknown = [log_in(client, email="nobody@example.com").status_code for _ in range(6)]
    assert unknown == [401] * 5 + [429]


def test_login_works_again_after_the_wait(client, db):
    register(client)
    for _ in range(6):
        log_in(client, password="wrong-password")
    db.execute(update(PasswordAttempts).values(last_at=datetime.now(UTC) - timedelta(minutes=16)))
    db.commit()
    assert log_in(client).status_code == 200


def test_a_correct_password_clears_the_count(client):
    register(client)
    for _ in range(2):
        for _ in range(4):
            assert log_in(client, password="wrong-password").status_code == 401
        assert log_in(client).status_code == 200


def delete_account(client, password):
    return client.post("/api/auth/delete-account", json={"password": password})


def test_blocked_login_does_not_block_the_account_page(client):
    register(client)
    for _ in range(6):
        log_in(TestClient(app), password="wrong-password")
    # The account page has its own limit.
    tries = [delete_account(client, "wrong-password").status_code for _ in range(6)]
    assert tries == [403] * 5 + [429]


def test_delete_account_removes_only_that_user(client, db, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    csv = {"file": ("data.csv", b"a,b\n1,2\n3,4\n")}
    ravi = TestClient(app)
    register(ravi, username="ravi", email="ravi@example.com")
    register(client)
    assert ravi.post("/api/jobs", files=csv).status_code == 201
    assert client.post("/api/jobs", files=csv).status_code == 201

    assert delete_account(client, "wrong-password").status_code == 403
    assert db.scalar(select(User).where(User.username == "asha"))

    assert delete_account(client, ASHA["password"]).status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    assert log_in(client).status_code == 401
    assert [user.username for user in db.scalars(select(User))] == ["ravi"]
    assert len(db.scalars(select(Job)).all()) == 1
    assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1
    assert len(ravi.get("/api/jobs").json()) == 1
    assert register(client).status_code == 201  # the email and username are free again


def test_deleting_an_account_needs_a_login(client):
    assert delete_account(client, "x").status_code == 401
