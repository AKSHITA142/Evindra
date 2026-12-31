"""Password hashing and login sessions."""

import hashlib
import math
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Cookie, Depends, HTTPException, Response, status
from sqlalchemy import delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import LoginSession, PasswordAttempts, User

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


def check_password(db: Session, key: str, password: str, user: User | None) -> bool:
    """Like password_matches, but refuses to check after too many wrong passwords for the same key.

    An unknown email is counted too, so the limit doesn't reveal which emails have an account.
    """
    key_hash = hash_token(key)
    count_attempt(db, key_hash)  # before the check, so many requests at once can't get past the limit
    if not password_matches(password, user):
        return False
    db.execute(delete(PasswordAttempts).where(PasswordAttempts.key_hash == key_hash))
    db.commit()
    return True


def count_attempt(db: Session, key_hash: str) -> None:
    now = datetime.now(UTC)
    lock = timedelta(minutes=settings.password_lock_minutes)
    db.execute(delete(PasswordAttempts).where(PasswordAttempts.last_at <= now - lock))
    db.commit()

    # One statement counts and checks the limit, so two requests can't both take the last attempt.
    add_one = (
        update(PasswordAttempts)
        .where(
            PasswordAttempts.key_hash == key_hash,
            PasswordAttempts.count < settings.password_attempts,
        )
        .values(count=PasswordAttempts.count + 1, last_at=now)
        .execution_options(synchronize_session=False)
    )
    counted = db.execute(add_one).rowcount == 1
    db.commit()
    if counted:
        return
    try:
        db.add(PasswordAttempts(key_hash=key_hash, count=1, last_at=now))
        db.commit()
        return
    except IntegrityError:  # the row exists: the limit is reached, or another request just made it
        db.rollback()
    if db.execute(add_one).rowcount == 1:
        db.commit()
        return

    attempts = db.get(PasswordAttempts, key_hash, populate_existing=True)
    left = with_time_zone(attempts.last_at) + lock - now if attempts else lock
    minutes = max(1, math.ceil(left.total_seconds() / 60))
    raise HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS,
        f"Too many attempts. Try again in {minutes} minute{'' if minutes == 1 else 's'}.",
        headers={"Retry-After": str(minutes * 60)},
    )


def with_time_zone(time: datetime) -> datetime:
    return time if time.tzinfo else time.replace(tzinfo=UTC)  # SQLite drops the time zone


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
    if session and with_time_zone(session.expires_at) > datetime.now(UTC):
        return session.user
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Please log in.")


CurrentUser = Annotated[User, Depends(get_current_user)]
