from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    database_url: str = f"sqlite:///{BACKEND_DIR / 'evindra.db'}"
    cookie_secure: bool = False
    session_days: int = 14

    # Uploaded files and results: storage_dir/{user_id}/{job_id}/
    storage_dir: Path = BACKEND_DIR / "storage"
    max_upload_mb: int = 200
    max_rows: int = 200_000

    # Where the data pipeline is, as "package.module:function". See app/pipeline.py.
    pipeline: str = ""


settings = Settings()
