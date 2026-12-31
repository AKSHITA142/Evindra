"""Used by Alembic. The connection comes from update_tables, or from .env on the command line."""

from alembic import context

from app import models  # noqa: F401  (fills Base.metadata)
from app.database import Base, engine


def migrate(connection) -> None:
    # Batch mode lets SQLite change existing tables too.
    context.configure(
        connection=connection, target_metadata=Base.metadata, render_as_batch=True, compare_type=True
    )
    with context.begin_transaction():
        context.run_migrations()


if connection := context.config.attributes.get("connection"):
    migrate(connection)
else:
    with engine.connect() as connection:
        migrate(connection)
