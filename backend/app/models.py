import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def new_id() -> str:
    return str(uuid.uuid4())


def utc_now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(30))
    email: Mapped[str] = mapped_column(String(320), unique=True)  # stored in lower case
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


# "Asha" and "asha" count as the same username.
Index("ix_users_username_lower", func.lower(User.username), unique=True)


class LoginSession(Base):
    """One signed-in browser. Only a hash of its token is stored."""

    __tablename__ = "login_sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    user: Mapped[User] = relationship(lazy="joined")  # always needed, so fetched together


class PasswordAttempts(Base):
    """Recent password checks that did not succeed. A correct password removes the row."""

    __tablename__ = "password_attempts"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)  # whose password was tried
    count: Mapped[int]
    last_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class JobStatus(StrEnum):
    CREATED = "created"  # file uploaded, questions not answered yet
    SUBMITTED = "submitted"  # answered, waiting for the pipeline to pick it up
    # Set by the pipeline:
    INGESTING = "ingesting"
    PROFILING = "profiling"
    AWAITING_INPUT = "awaiting_input"
    CLEANING = "cleaning"
    SPLITTING = "splitting"
    INSPECTING = "inspecting"
    DECIDING = "deciding"
    FITTING = "fitting"
    RANKING = "ranking"
    REPORTING = "reporting"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Job(Base):
    """One uploaded dataset, the user's answers about it, and how far it has got."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    file_name: Mapped[str] = mapped_column(String(255))
    file_size: Mapped[int]
    file_hash: Mapped[str] = mapped_column(String(64))
    encoding: Mapped[str] = mapped_column(String(20))
    delimiter: Mapped[str] = mapped_column(String(1))
    row_count: Mapped[int]
    columns: Mapped[list[str]] = mapped_column(JSON)

    intake: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default=JobStatus.CREATED)
    progress: Mapped[int] = mapped_column(default=0)
    message: Mapped[str | None] = mapped_column(Text)
