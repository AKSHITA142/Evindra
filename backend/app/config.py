from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    database_url: str = f"sqlite:///{BACKEND_DIR / 'evindra.db'}"
    cookie_secure: bool = False
    session_days: int = 14

    # After this many wrong passwords, checking stops for this long.
    password_attempts: int = 5
    password_lock_minutes: int = 15

    # Uploaded files and results: storage_dir/{user_id}/{job_id}/
    storage_dir: Path = BACKEND_DIR / "storage"
    # Online, a private S3 bucket keeps them, because the server's disk doesn't last. Empty locally.
    bucket_name: str = ""
    aws_endpoint_url_s3: str = ""
    aws_region: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    max_upload_mb: int = 200
    max_rows: int = 200_000

    # False lets new datasets wait instead of preparing them. See app/pipeline.py.
    pipeline_enabled: bool = True

    # The local test login made by seed.py. Empty means there is none.
    test_username: str = ""
    test_email: str = ""
    test_password: str = ""

    @field_validator("database_url")
    @classmethod
    def name_the_driver(cls, url: str) -> str:
        """Hosts give links that start with postgresql://. SQLAlchemy also needs the driver's name."""
        for start in ("postgresql://", "postgres://"):
            if url.startswith(start):
                return "postgresql+psycopg://" + url.removeprefix(start)
        return url


settings = Settings()
