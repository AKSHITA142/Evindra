from collections.abc import Iterator
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import BACKEND_DIR, settings


def connect(url: str) -> Engine:
    if url.startswith("sqlite"):
        # SQLite connections refuse to cross threads by default, and FastAPI uses a thread pool.
        return create_engine(url, connect_args={"check_same_thread": False})
    options: dict[str, Any] = {
        # A free database sleeps when nobody uses it, which closes its connections.
        "pool_pre_ping": True,
        "pool_recycle": 240,
        # Prepared statements can fail behind a connection pooler such as Neon's.
        "connect_args": {"prepare_threshold": None, "connect_timeout": 30},
    }
    return create_engine(url, **options)


engine = connect(settings.database_url)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Iterator[Session]:
    with SessionLocal() as db:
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
