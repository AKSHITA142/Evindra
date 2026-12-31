import time
from collections.abc import Iterator
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi import Request
from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.exc import DisconnectionError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import BACKEND_DIR, settings

IDLE_SECONDS = 30


def connect(url: str) -> Engine:
    if url.startswith("sqlite"):
        # SQLite connections refuse to cross threads by default, and FastAPI uses a thread pool.
        return create_engine(url, connect_args={"check_same_thread": False})
    options: dict[str, Any] = {
        "pool_recycle": 240,
        # Prepared statements can fail behind a connection pooler such as Neon's.
        "connect_args": {"prepare_threshold": None, "connect_timeout": 30},
    }
    engine = create_engine(url, **options)
    check_idle_connections(engine)
    return engine


def check_idle_connections(engine: Engine) -> None:
    """Replaces connections that were closed while nobody used them, as a sleeping free database does.

    Like pool_pre_ping, but without an extra trip to the database on every request.
    """

    @event.listens_for(engine, "checkin")
    def remember(_: Any, record: Any) -> None:
        record.info["used_at"] = time.monotonic()

    @event.listens_for(engine, "checkout")
    def check(connection: Any, record: Any, _: Any) -> None:
        used_at = record.info.get("used_at")
        if used_at is None or time.monotonic() - used_at < IDLE_SECONDS:
            return
        try:
            engine.dialect.do_ping(connection)
        except engine.dialect.loaded_dbapi.Error as error:
            raise DisconnectionError from error  # the pool opens a new one and tries again


engine = connect(settings.database_url)
reading_engine = engine.execution_options(isolation_level="AUTOCOMMIT")
SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db(request: Request) -> Iterator[Session]:
    # Pages that only read don't need a transaction, which costs two extra trips to the database.
    bind = reading_engine if request.method == "GET" else engine
    with SessionLocal(bind=bind) as db:
        yield db


def update_tables(engine: Engine = engine) -> None:
    """Brings the tables up to date without losing data. See migrations/versions."""
    from . import models  # noqa: F401  (fills Base.metadata; it imports this file, so not at the top)

    config = Config()
    config.set_main_option("script_location", str(BACKEND_DIR / "migrations").replace("%", "%%"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        tables = inspect(connection).get_table_names()
        if "users" in tables and "alembic_version" not in tables:
            # Made before versions existed. Only this table can be missing from the first version.
            Base.metadata.tables["password_attempts"].create(connection, checkfirst=True)
            command.stamp(config, "0001")
        command.upgrade(config, "head")
