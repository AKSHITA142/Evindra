from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, update

from app.models import LoginSession, User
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
