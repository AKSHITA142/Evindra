from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app import models  # noqa: F401
from app.config import Settings
from app.database import Base, check_idle_connections, connect, update_tables

ADD_USER = text(
    "INSERT INTO users (username, email, password_hash, created_at)"
    " VALUES (:name, :email, 'x', '2026-01-01')"
)


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return connect(f"sqlite:///{tmp_path / 'test.db'}")


def add_user(engine: Engine, name: str) -> None:
    with engine.begin() as connection:
        connection.execute(ADD_USER, {"name": name, "email": f"{name}@example.com"})


@pytest.mark.filterwarnings("ignore:autogenerate skipping")
def test_versions_make_the_same_tables_as_the_models(engine: Engine):
    update_tables(engine)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
    indexes = {i.name for table in Base.metadata.sorted_tables for i in table.indexes}
    with engine.connect() as connection:
        made = set(connection.scalars(text("SELECT name FROM sqlite_master WHERE type = 'index'")))
    assert indexes <= made


def test_usernames_are_unique_in_any_letter_case(engine: Engine):
    update_tables(engine)
    add_user(engine, "asha")
    with pytest.raises(IntegrityError):
        add_user(engine, "Asha")


def test_updating_again_keeps_the_data(engine: Engine):
    update_tables(engine)
    add_user(engine, "asha")
    update_tables(engine)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM users")) == 1


def test_a_database_from_before_versions_keeps_its_data(engine: Engine):
    Base.metadata.create_all(engine)
    Base.metadata.tables["password_attempts"].drop(engine)
    add_user(engine, "asha")
    update_tables(engine)
    assert {"password_attempts", "alembic_version"} <= set(inspect(engine).get_table_names())
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM users")) == 1


@pytest.mark.parametrize("start", ["postgresql://", "postgres://", "postgresql+psycopg://"])
def test_a_link_from_the_host_can_be_pasted_as_it_is(start: str):
    settings = Settings(database_url=f"{start}user:pw@host/db?sslmode=require")
    assert settings.database_url == "postgresql+psycopg://user:pw@host/db?sslmode=require"


def test_a_connection_that_closed_while_idle_is_replaced(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
):
    check_idle_connections(engine)
    with engine.connect() as connection:
        raw = connection.connection.driver_connection
    raw.close()  # as a sleeping database does
    monkeypatch.setattr("app.database.IDLE_SECONDS", -1)

    with engine.connect() as connection:
        assert connection.scalar(text("SELECT 1")) == 1
