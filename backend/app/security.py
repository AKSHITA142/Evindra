"""Password hashing and login sessions."""

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Cookie, Depends, HTTPException, Response, status
from sqlalchemy import delete
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import LoginSession, User

SESSION_COOKIE = "evindra_session"

hasher = PasswordHasher()
# Checked when the email is unknown, so both failures take the same time.
UNKNOWN_USER_HASH = hasher.hash(secrets.token_urlsafe())


def hash_password(password: str) -> str:
    return hasher.hash(password)


def password_matches(password: str, user: User | None) -> bool:
    try:
        hasher.verify(user.password_hash if user else UNKNOWN_USER_HASH, password)
    except (VerifyMismatchError, InvalidHashError):
        return False
    return user is not None


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(db: Session, user: User, response: Response) -> None:
    now = datetime.now(UTC)
    lifetime = timedelta(days=settings.session_days)
    token = secrets.token_urlsafe(32)

    db.execute(delete(LoginSession).where(LoginSession.expires_at <= now))
    db.add(LoginSession(token_hash=hash_token(token), user_id=user.id, expires_at=now + lifetime))
    db.commit()

    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(lifetime.total_seconds()),
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
    )


def end_session(db: Session, token: str | None, response: Response) -> None:
    if token:
        db.execute(delete(LoginSession).where(LoginSession.token_hash == hash_token(token)))
        db.commit()
    response.delete_cookie(
        SESSION_COOKIE, httponly=True, secure=settings.cookie_secure, samesite="lax"
    )


SessionToken = Annotated[str | None, Cookie(alias=SESSION_COOKIE)]


def get_current_user(db: Annotated[Session, Depends(get_db)], token: SessionToken = None) -> User:
    """Dependency for every route that needs a signed-in user."""
    session = db.get(LoginSession, hash_token(token)) if token else None
    if session:
        expires_at = session.expires_at
        if expires_at.tzinfo is None:  # SQLite drops the time zone
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at > datetime.now(UTC):
            return session.user
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Please log in.")


CurrentUser = Annotated[User, Depends(get_current_user)]
